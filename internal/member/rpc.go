package member

import (
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/netip"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"sync"
	"time"

	"github.com/ACooperDev/caravan/internal/protocol"
)

// rpcRunner runs ggml-rpc-server for the paired leader.
//
// ggml-rpc-server has no access control of its own, so it listens only on
// localhost, and a relay on the LAN port passes through connections from
// the leader's address and drops everyone else's.
type rpcRunner struct {
	mu       sync.Mutex
	cmd      *exec.Cmd
	relay    net.Listener
	leader   netip.Addr
	lastSeen time.Time
	done     chan struct{} // closed when the server exits
	conns    int           // the leader's open connections
	closed   string        // how the last one ended ("" if none has)
	flows    map[*flow]bool
	stuck    bool // the waiting is logged once per freeze
}

// flow follows one relayed connection: since when the leader has been
// waiting for an answer (zero: it isn't).
type flow struct {
	mu    sync.Mutex
	since time.Time
}

// fromLeader notes data from the leader: it waits until the RPC server
// answers.
func (f *flow) fromLeader() {
	f.mu.Lock()
	if f.since.IsZero() {
		f.since = time.Now()
	}
	f.mu.Unlock()
}

// toLeader notes an answer.
func (f *flow) toLeader() {
	f.mu.Lock()
	f.since = time.Time{}
	f.mu.Unlock()
}

func (f *flow) waiting() time.Duration {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.since.IsZero() {
		return 0
	}
	return time.Since(f.since)
}

// noting calls note before each write.
type noting struct {
	io.Writer
	note func()
}

func (n noting) Write(p []byte) (int, error) {
	n.note()
	return n.Writer.Write(p)
}

// rpcInternalPort is where ggml-rpc-server listens, on localhost only.
var rpcInternalPort = 50053

var (
	// KeepaliveTimeout stops the RPC server when the leader goes quiet.
	KeepaliveTimeout = 60 * time.Second
	// watchEvery is how often the keepalive is checked.
	watchEvery = 5 * time.Second
)

func (s *Server) rpcStart(w http.ResponseWriter, r *http.Request) {
	if _, err := s.authorize(r); err != nil {
		writeJSON(w, http.StatusUnauthorized, protocol.Error{Error: err.Error()})
		return
	}
	if s.Llama == nil {
		writeJSON(w, http.StatusServiceUnavailable, protocol.Error{Error: "llama.cpp isn't installed on this member"})
		return
	}
	ap, err := netip.ParseAddrPort(r.RemoteAddr)
	if err != nil {
		writeJSON(w, http.StatusBadRequest, protocol.Error{Error: "bad remote address"})
		return
	}
	leader := ap.Addr().Unmap()
	if err := s.rpc.start(s, leader); err != nil {
		writeJSON(w, http.StatusInternalServerError, protocol.Error{Error: err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, protocol.RPCReply{Port: s.RPCPort})
}

func (s *Server) rpcStop(w http.ResponseWriter, r *http.Request) {
	if _, err := s.authorize(r); err != nil {
		writeJSON(w, http.StatusUnauthorized, protocol.Error{Error: err.Error()})
		return
	}
	s.rpc.stop(s, "the leader asked")
	writeJSON(w, http.StatusOK, protocol.RPCReply{})
}

func (s *Server) rpcKeepalive(w http.ResponseWriter, r *http.Request) {
	if _, err := s.authorize(r); err != nil {
		writeJSON(w, http.StatusUnauthorized, protocol.Error{Error: err.Error()})
		return
	}
	running, conns, closed := s.rpc.touch()
	if !running {
		writeJSON(w, http.StatusGone, protocol.Error{Error: "the RPC server isn't running"})
		return
	}
	waiting := int(s.rpc.waiting() / time.Second)
	writeJSON(w, http.StatusOK, protocol.RPCReply{Port: s.RPCPort, Conns: &conns, Closed: closed, Waiting: waiting})
}

// start launches the server and relay, or keeps them if already running
// for this leader.
func (rr *rpcRunner) start(s *Server, leader netip.Addr) error {
	rr.mu.Lock()
	defer rr.mu.Unlock()
	if rr.cmd != nil {
		select {
		case <-rr.done:
			rr.cleanupLocked()
		default:
			rr.leader, rr.lastSeen, rr.closed = leader, time.Now(), ""
			return nil // already running; the relay follows the leader's address
		}
	}

	logPath, logFile, err := openLog("ggml-rpc-server.log")
	if err != nil {
		return err
	}
	cmd := exec.Command(s.Llama.Exe("ggml-rpc-server"),
		"-H", "127.0.0.1", "-p", strconv.Itoa(rpcInternalPort), "-c")
	cmd.Env = s.Llama.Env()
	cmd.Stdout, cmd.Stderr = logFile, logFile
	dieWithParent(cmd)
	if err := cmd.Start(); err != nil {
		logFile.Close()
		return fmt.Errorf("starting ggml-rpc-server: %w", err)
	}
	done := make(chan struct{})
	go func() {
		cmd.Wait()
		logFile.Close()
		close(done)
	}()
	// Wait for it to listen.
	if err := waitListening(fmt.Sprintf("127.0.0.1:%d", rpcInternalPort), done, 30*time.Second); err != nil {
		cmd.Process.Kill()
		<-done
		return fmt.Errorf("ggml-rpc-server didn't start (log: %s): %w", logPath, err)
	}

	ln, err := net.Listen("tcp4", fmt.Sprintf(":%d", s.RPCPort))
	if err != nil {
		cmd.Process.Kill()
		<-done
		return fmt.Errorf("RPC port %d: %w", s.RPCPort, err)
	}
	rr.cmd, rr.relay, rr.leader, rr.lastSeen, rr.done, rr.closed = cmd, ln, leader, time.Now(), done, ""
	go rr.serveRelay(ln, s)
	go rr.watch(s, done)
	s.logger.Printf("Started ggml-rpc-server for leader %s (port %d; log %s).", leader, s.RPCPort, logPath)
	return nil
}

// serveRelay passes connections from the leader through to ggml-rpc-server.
func (rr *rpcRunner) serveRelay(ln net.Listener, s *Server) {
	for {
		c, err := ln.Accept()
		if err != nil {
			return // closed
		}
		ap, err := netip.ParseAddrPort(c.RemoteAddr().String())
		rr.mu.Lock()
		allowed := err == nil && ap.Addr().Unmap() == rr.leader
		if allowed {
			rr.conns++
		}
		rr.mu.Unlock()
		if !allowed {
			s.logger.Printf("Refused an RPC connection from %s (only the leader may connect).", c.RemoteAddr())
			c.Close()
			continue
		}
		go func() {
			start := time.Now()
			f := &flow{}
			rr.mu.Lock()
			if rr.flows == nil {
				rr.flows = map[*flow]bool{}
			}
			rr.flows[f] = true
			rr.mu.Unlock()
			why := relay(c, fmt.Sprintf("127.0.0.1:%d", rpcInternalPort), f)
			rr.mu.Lock()
			rr.conns--
			rr.closed = why
			delete(rr.flows, f)
			rr.mu.Unlock()
			// Short ones are llama-server looking at the devices.
			if d := time.Since(start); d > 10*time.Second {
				s.logger.Printf("The model's connection ended after %s: %s.", d.Round(time.Second), why)
			}
		}()
	}
}

// relay passes a connection through to target until either side ends, then
// closes both: with half of it gone nothing more can work, and the leader's
// llama-server only notices when its own connection closes. It returns how
// it ended. f follows whether the leader is waiting for an answer.
func relay(client net.Conn, target string, f *flow) string {
	defer client.Close()
	up, err := net.DialTimeout("tcp", target, 5*time.Second)
	if err != nil {
		return "the RPC server didn't accept it: " + err.Error()
	}
	defer up.Close()
	ended := make(chan string, 2)
	pass := func(dst io.Writer, src net.Conn, clean, what string) {
		if _, err := io.Copy(dst, src); err != nil {
			ended <- what + ": " + err.Error()
			return
		}
		ended <- clean
	}
	go pass(noting{up, f.fromLeader}, client, "the leader closed it", "passing data from the leader failed")
	go pass(noting{client, f.toLeader}, up, "the RPC server closed it", "passing data to the leader failed")
	return <-ended
}

// watch stops the server if the leader stops sending keepalives, and
// reports if it exits on its own.
func (rr *rpcRunner) watch(s *Server, done chan struct{}) {
	t := time.NewTicker(watchEvery)
	defer t.Stop()
	for {
		select {
		case <-done:
			rr.mu.Lock()
			if rr.done == done {
				rr.cleanupLocked()
				s.logger.Printf("ggml-rpc-server stopped.")
			}
			rr.mu.Unlock()
			return
		case <-t.C:
			rr.mu.Lock()
			quiet := rr.done == done && time.Since(rr.lastSeen) > KeepaliveTimeout
			rr.mu.Unlock()
			if quiet {
				rr.stop(s, "the leader stopped responding")
				return
			}
			w := rr.waiting()
			rr.mu.Lock()
			first := w >= protocol.RPCStuckAfter && !rr.stuck
			rr.stuck = w >= protocol.RPCStuckAfter
			rr.mu.Unlock()
			if first {
				s.logger.Printf("ggml-rpc-server hasn't answered the leader for %s: it looks frozen.", w.Round(time.Second))
			}
		}
	}
}

// touch notes a keepalive, and returns whether the server runs, the
// leader's open connections and how the last one ended.
func (rr *rpcRunner) touch() (running bool, conns int, closed string) {
	rr.mu.Lock()
	defer rr.mu.Unlock()
	if rr.cmd == nil {
		return false, 0, ""
	}
	rr.lastSeen = time.Now()
	return true, rr.conns, rr.closed
}

// waiting is the longest the leader has been waiting for an answer, on
// any of its connections.
func (rr *rpcRunner) waiting() time.Duration {
	rr.mu.Lock()
	defer rr.mu.Unlock()
	var most time.Duration
	for f := range rr.flows {
		most = max(most, f.waiting())
	}
	return most
}

func (rr *rpcRunner) running() bool {
	rr.mu.Lock()
	defer rr.mu.Unlock()
	return rr.cmd != nil
}

func (rr *rpcRunner) stop(s *Server, why string) {
	rr.mu.Lock()
	cmd, done := rr.cmd, rr.done
	rr.mu.Unlock()
	if cmd == nil {
		return
	}
	cmd.Process.Kill()
	<-done
	rr.mu.Lock()
	if rr.done == done {
		rr.cleanupLocked()
	}
	rr.mu.Unlock()
	s.logger.Printf("Stopped ggml-rpc-server: %s.", why)
}

func (rr *rpcRunner) cleanupLocked() {
	if rr.relay != nil {
		rr.relay.Close()
	}
	rr.cmd, rr.relay, rr.done = nil, nil, nil
}

func waitListening(addr string, exited chan struct{}, timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		select {
		case <-exited:
			return errors.New("it exited")
		default:
		}
		if c, err := net.DialTimeout("tcp", addr, 500*time.Millisecond); err == nil {
			c.Close()
			return nil
		}
		time.Sleep(200 * time.Millisecond)
	}
	return errors.New("timed out")
}

// openLog opens a log file in Caravan's cache folder.
func openLog(name string) (string, *os.File, error) {
	base, err := os.UserCacheDir()
	if err != nil {
		return "", nil, err
	}
	dir := filepath.Join(base, "caravan", "logs")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", nil, err
	}
	p := filepath.Join(dir, name)
	f, err := os.Create(p)
	return p, f, err
}

// Close stops anything the member started.
func (s *Server) Close() {
	s.rpc.stop(s, "Caravan is exiting")
}
