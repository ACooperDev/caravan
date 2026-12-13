package launch

import (
	"bufio"
	"context"
	"errors"
	"log"

	"fmt"
	"io"
	"net"
	"net/http"
	"net/netip"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ACooperDev/caravan/internal/leader"
	"github.com/ACooperDev/caravan/internal/llamacpp"
	"github.com/ACooperDev/caravan/internal/protocol"
)

// Member is a member taking part in a launch.
type Member struct {
	Name string
	Addr netip.Addr
	ID   string
}

// Runner runs a launched model until its context is cancelled.
type Runner struct {
	// OnReady, if set, runs once the model has loaded and the API is up
	// (e.g. to register the model with clients).
	OnReady func()
	// OnReply, if set, runs after each reply with its speeds.
	OnReply   func(Reply)
	Llama     llamacpp.Install
	Config    Config
	Proxy     Proxy
	ProxyAddr string // e.g. 127.0.0.1:8080
	Client    *leader.Client
	Members   []Member // members whose RPC servers are running
	Out       io.Writer
	// LoadTimeout allows for members receiving their share the first time.
	LoadTimeout time.Duration
}

// LogPath is where llama-server's output goes.
func LogPath() (string, error) {
	base, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	dir := filepath.Join(base, "caravan", "logs")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	return filepath.Join(dir, "llama-server.log"), nil
}

// PIDPath is where the running llama-server's process number is kept.
func PIDPath() (string, error) {
	base, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	dir := filepath.Join(base, "caravan")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	return filepath.Join(dir, "llama-server.pid"), nil
}

// Run starts llama-server and the proxy, and stops everything when ctx ends
// or llama-server exits.
func (r *Runner) Run(ctx context.Context) error {
	defer r.stopMembers()
	args, err := r.Config.Args()
	if err != nil {
		return err
	}
	logPath, err := LogPath()
	if err != nil {
		return err
	}
	logFile, err := os.Create(logPath)
	if err != nil {
		return err
	}
	defer logFile.Close()
	fmt.Fprintf(logFile, "%s %s\n\n", r.Llama.Exe("llama-server"), strings.Join(args, " "))

	cmd := exec.Command(r.Llama.Exe("llama-server"), args...)
	cmd.Env = r.Llama.Env()
	cmd.Stdout, cmd.Stderr = logFile, logFile
	detach(cmd)
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("starting llama-server: %w", err)
	}
	// Recorded so the next Caravan can stop it if this one dies without
	// cleaning up.
	if path, err := PIDPath(); err == nil {
		os.WriteFile(path, []byte(strconv.Itoa(cmd.Process.Pid)), 0o644)
		defer os.Remove(path) // runs after the cleanup below has stopped it
	}
	// exited is closed when llama-server ends (waitErr says how). A closed
	// channel can be waited on any number of times, so the cleanup below
	// can't hang after the loop has already seen the exit.
	exited := make(chan struct{})
	var waitErr error
	go func() { waitErr = cmd.Wait(); close(exited) }()
	defer func() {
		select {
		case <-exited:
		default:
			interrupt(cmd.Process)
			select {
			case <-exited:
			case <-time.After(10 * time.Second):
				cmd.Process.Kill()
				<-exited
			}
		}
	}()

	// Keep members alive from the start: loading can take minutes.
	kctx, stopKeepalive := context.WithCancel(ctx)
	defer stopKeepalive()
	lost := make(chan error, 1)
	var loaded atomic.Bool
	go r.keepalive(kctx, &loaded, lost)

	fmt.Fprintf(r.Out, "Loading the model (log: %s)…\n", logPath)
	if err := r.waitHealthy(ctx, exited, &waitErr, logPath); err != nil {
		return err
	}
	loaded.Store(true)

	h, err := r.Proxy.Handler()
	if err != nil {
		return err
	}
	ln, err := net.Listen("tcp", r.ProxyAddr)
	if err != nil {
		return fmt.Errorf("API port %s: %w (another program took it; pick another with --port)", r.ProxyAddr, err)
	}
	srv := &http.Server{Handler: h, ReadHeaderTimeout: 10 * time.Second, ErrorLog: log.New(io.Discard, "", 0)}
	go srv.Serve(ln)
	defer srv.Close()

	fmt.Fprintf(r.Out, "\nReady: %s\n", r.Config.Alias)
	fmt.Fprintf(r.Out, "  API: http://%s/v1 (any API key); web chat: http://%s\n", r.ProxyAddr, r.ProxyAddr)
	if r.OnReady != nil {
		r.OnReady()
	}
	fmt.Fprintf(r.Out, "  Press Ctrl-C or run \"caravan stop\" to stop.\n\n")

	replies := make(chan Reply, 16)
	go followSpeeds(ctx, logPath, replies)
	for {
		select {
		case <-ctx.Done():
			fmt.Fprintln(r.Out, "\nStopping…")
			return nil
		case <-exited:
			return r.explainExit(waitErr, logPath)
		case err := <-lost:
			// llama-server doesn't always notice: it can wait forever for
			// an answer on a connection the member no longer has.
			return err
		case rep := <-replies:
			fmt.Fprintln(r.Out, "  "+rep.String())
			if r.OnReply != nil {
				r.OnReply(rep)
			}
		}
	}
}

// ErrLoadOutOfMemory: llama-server ran out of GPU memory while loading. The
// plan fitted the memory free when it was made, so something else took
// some since: often Ollama, which loads a model whenever an app asks it
// (e.g. an editor's autocomplete), even for a moment.
var ErrLoadOutOfMemory = errors.New("llama-server ran out of GPU memory while loading")

// outOfMemory reports whether llama-server's log says a GPU allocation
// failed.
func outOfMemory(logPath string) bool {
	b, _ := os.ReadFile(logPath)
	return strings.Contains(string(b), "out of memory") || strings.Contains(string(b), "failed to allocate")
}

// explainExit says why llama-server stopped while running.
func (r *Runner) explainExit(waitErr error, logPath string) error {
	if e := r.memberTrouble(logPath, true); e != nil {
		return e
	}
	return fmt.Errorf("llama-server stopped unexpectedly (%v); last lines of %s:\n%s", waitErr, logPath, tail(logPath, 15))
}

// memberTrouble checks whether llama-server stopped because a member
// dropped out, and if so which one. loaded says whether the model had
// finished loading.
func (r *Runner) memberTrouble(logPath string, loaded bool) error {
	b, _ := os.ReadFile(logPath)
	if !strings.Contains(string(b), "Remote RPC server crashed") && !strings.Contains(string(b), "failed to connect to") {
		return nil
	}
	var gone, ids []string
	for _, m := range r.Members {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		_, err := r.Client.Keepalive(ctx, m.Addr, m.ID)
		cancel()
		switch {
		case err == nil:
		case strings.Contains(err.Error(), "isn't running"):
			gone, ids = append(gone, m.Name+" (its RPC server stopped)"), append(ids, m.ID)
		default:
			gone, ids = append(gone, m.Name+" (not reachable: asleep, off, or disconnected?)"), append(ids, m.ID)
		}
	}
	who := "a member"
	if len(gone) > 0 {
		who = strings.Join(gone, ", ")
	}
	return &DroppedError{Who: who, IDs: ids, Context: r.Config.Context, Loaded: loaded}
}

// DroppedError: the model stopped because a member left.
type DroppedError struct {
	Who     string   // the members, each with why
	IDs     []string // the members that left (none if it isn't known which)
	Context uint64   // the launch's context
	Loaded  bool     // the model had finished loading
}

func (e *DroppedError) Error() string {
	return fmt.Sprintf("the model stopped because %s dropped out.\n"+
		"Replies in progress were cut off. Check that \"caravan join\" is running there, then run \"caravan launch\" again,\n"+
		"or launch without it (unselect it in \"caravan\")", e.Who)
}

// waitHealthy waits for llama-server's /health to answer OK.
func (r *Runner) waitHealthy(ctx context.Context, exited chan struct{}, waitErr *error, logPath string) error {
	timeout := r.LoadTimeout
	if timeout == 0 {
		timeout = 30 * time.Minute
	}
	start := time.Now()
	lastNote := start
	url := fmt.Sprintf("http://127.0.0.1:%d/health", r.Config.Port)
	client := &http.Client{Timeout: 2 * time.Second}
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-exited:
			if e := r.memberTrouble(logPath, false); e != nil {
				return e
			}
			if outOfMemory(logPath) {
				return fmt.Errorf("%w (%v); last lines of %s:\n%s", ErrLoadOutOfMemory, *waitErr, logPath, tail(logPath, 20))
			}
			return fmt.Errorf("llama-server stopped while loading (%v); last lines of %s:\n%s", *waitErr, logPath, tail(logPath, 20))
		case <-time.After(time.Second):
		}
		if resp, err := client.Get(url); err == nil {
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				fmt.Fprintf(r.Out, "Loaded in %s.\n", time.Since(start).Round(time.Second))
				return nil
			}
		}
		if time.Since(lastNote) > 15*time.Second {
			lastNote = time.Now()
			note := ""
			if len(r.Members) > 0 && time.Since(start) > 30*time.Second {
				note = " (the first load sends each member its share; later loads use their cache)"
			}
			fmt.Fprintf(r.Out, "  still loading, %s%s\n", time.Since(start).Round(time.Second), note)
		}
		if time.Since(start) > timeout {
			return fmt.Errorf("llama-server didn't finish loading in %s; see %s", timeout, logPath)
		}
	}
}

// keepaliveEvery is how often members are told the leader still needs them.
var keepaliveEvery = 15 * time.Second

// keepalive tells members that the leader still needs them, and watches
// that they still serve the model. Once it has loaded, a member that's gone
// is sent to lost, once.
func (r *Runner) keepalive(ctx context.Context, loaded *atomic.Bool, lost chan<- error) {
	t := time.NewTicker(keepaliveEvery)
	defer t.Stop()
	health := map[string]*memberHealth{}
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
		for _, m := range r.Members {
			ready := loaded.Load() // before asking: it may finish meanwhile
			kctx, cancel := context.WithTimeout(ctx, 5*time.Second)
			reply, err := r.Client.Keepalive(kctx, m.Addr, m.ID)
			cancel()
			if ctx.Err() != nil {
				return
			}
			if health[m.ID] == nil {
				health[m.ID] = &memberHealth{}
			}
			note, gone := health[m.ID].check(reply, err, ready)
			if gone != "" {
				select {
				case lost <- &DroppedError{Who: m.Name + " (" + gone + ")", IDs: []string{m.ID}, Context: r.Config.Context, Loaded: true}:
				default:
				}
				return
			}
			if note != "" {
				fmt.Fprintf(r.Out, "  %s\n", strings.ReplaceAll(note, "MEMBER", m.Name))
			}
		}
	}
}

// memberHealth follows one member's keepalives in a row.
type memberHealth struct {
	failures, noConn, stopped int
}

// check takes a keepalive's outcome. note is something to tell the user
// (MEMBER stands for the member's name); gone, once the model is loaded, is
// why the member can't serve it any more.
func (h *memberHealth) check(reply protocol.RPCReply, err error, loaded bool) (note, gone string) {
	if !loaded {
		h.noConn, h.stopped = 0, 0
	}
	if err != nil {
		h.failures++
		h.noConn = 0
		if strings.Contains(err.Error(), "isn't running") {
			h.stopped++
		} else {
			h.stopped = 0
		}
		switch {
		case loaded && h.stopped >= 2:
			return "", "its RPC server stopped"
		// The member stops its RPC server after a minute without a
		// keepalive, so by now the model is gone there.
		case loaded && h.failures >= 5:
			return "", "not reachable: asleep, off, or disconnected?"
		case h.failures == 2:
			return fmt.Sprintf("Warning: MEMBER isn't answering (%v). If it stays away, the model stops.", err), ""
		}
		return "", ""
	}
	if h.failures >= 2 {
		note = "MEMBER is back."
	}
	h.failures, h.stopped = 0, 0
	// llama.cpp answers within a second, so this long without one, the RPC
	// server froze (and llama-server waits for it forever).
	if loaded && time.Duration(reply.Waiting)*time.Second >= protocol.RPCStuckAfter {
		return "", fmt.Sprintf("its RPC server stopped answering, %d s ago: frozen?", reply.Waiting)
	}
	// llama-server keeps its connection to a member open as long as it
	// runs, so none means it broke, whatever this side's looks like.
	if !loaded || reply.Conns == nil || *reply.Conns > 0 {
		h.noConn = 0
		return note, ""
	}
	h.noConn++
	if h.noConn < 2 {
		return note, ""
	}
	gone = "its connection to the model broke"
	if reply.Closed != "" {
		gone += ": " + reply.Closed
	}
	return "", gone
}

func (r *Runner) stopMembers() {
	var wg sync.WaitGroup
	for _, m := range r.Members {
		wg.Add(1)
		go func() {
			defer wg.Done()
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			if err := r.Client.StopRPC(ctx, m.Addr, m.ID); err != nil {
				fmt.Fprintf(r.Out, "  Couldn't stop %s's RPC server (%v); it stops by itself within a minute.\n", m.Name, err)
			}
		}()
	}
	wg.Wait()
}

// Reply is one finished reply, from llama-server's log.
type Reply struct {
	Tokens       int     // generated
	TokS         float64 // generation speed
	PromptTokens int     // prompt tokens processed for this reply (new ones only)
	PromptTokS   float64
	Context      int // tokens in the conversation afterwards
}

func (r Reply) String() string {
	s := fmt.Sprintf("%s  reply: %d tokens at %.1f tok/s", time.Now().Format("15:04:05"), r.Tokens, r.TokS)
	if r.PromptTokens > 0 {
		s += fmt.Sprintf(" (prompt %d tokens at %.1f tok/s)", r.PromptTokens, r.PromptTokS)
	}
	return s
}

// llama-server logs, after each reply:
//
//	... prompt eval time =  3963.17 ms /  2853 tokens ( ... 719.88 tokens per second)
//	...        eval time =  6977.40 ms /   256 tokens ( ...  36.55 tokens per second)
//	... release: ... stop processing: n_tokens = 3108, truncated = 0
var (
	evalRe    = regexp.MustCompile(`\s+eval time =\s*[\d.]+ ms /\s*(\d+) tokens .*?([\d.]+) tokens per second`)
	promptRe  = regexp.MustCompile(`prompt eval time =\s*[\d.]+ ms /\s*(\d+) tokens .*?([\d.]+) tokens per second`)
	releaseRe = regexp.MustCompile(`stop processing: n_tokens = (\d+)`)
)

// followSpeeds reads new lines of the log and reports each finished reply.
func followSpeeds(ctx context.Context, path string, out chan<- Reply) {
	f, err := os.Open(path)
	if err != nil {
		return
	}
	defer f.Close()
	f.Seek(0, io.SeekEnd)
	rd := bufio.NewReader(f)
	var cur Reply
	for {
		line, err := rd.ReadString('\n')
		if err != nil {
			select {
			case <-ctx.Done():
				return
			case <-time.After(500 * time.Millisecond):
				continue
			}
		}
		if m := promptRe.FindStringSubmatch(line); m != nil {
			cur.PromptTokens, _ = strconv.Atoi(m[1])
			cur.PromptTokS, _ = strconv.ParseFloat(m[2], 64)
			continue
		}
		if m := evalRe.FindStringSubmatch(line); m != nil {
			cur.Tokens, _ = strconv.Atoi(m[1])
			cur.TokS, _ = strconv.ParseFloat(m[2], 64)
			continue
		}
		if m := releaseRe.FindStringSubmatch(line); m != nil && cur.Tokens > 0 {
			cur.Context, _ = strconv.Atoi(m[1])
			select {
			case out <- cur:
			default:
			}
			cur = Reply{}
		}
	}
}

func round(s string) string {
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return s
	}
	return strconv.FormatFloat(v, 'f', 1, 64)
}

// tail returns the last n lines of a file.
func tail(path string, n int) string {
	b, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	lines := strings.Split(strings.TrimRight(string(b), "\n"), "\n")
	if len(lines) > n {
		lines = lines[len(lines)-n:]
	}
	return "  " + strings.Join(lines, "\n  ")
}
