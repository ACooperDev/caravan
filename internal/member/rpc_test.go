package member

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/ACooperDev/caravan/internal/config"
	"github.com/ACooperDev/caravan/internal/llamacpp"
	"github.com/ACooperDev/caravan/internal/pairing"
	"github.com/ACooperDev/caravan/internal/protocol"
)

// When run with CARAVAN_FAKE_RPC set, the test binary pretends to be
// ggml-rpc-server: it listens where told and echoes lines back.
func TestMain(m *testing.M) {
	if os.Getenv("CARAVAN_FAKE_RPC") != "" {
		fs := flag.NewFlagSet("fake", flag.ExitOnError)
		host := fs.String("H", "", "")
		port := fs.Int("p", 0, "")
		fs.Bool("c", false, "")
		fs.Parse(os.Args[1:])
		ln, err := net.Listen("tcp", fmt.Sprintf("%s:%d", *host, *port))
		if err != nil {
			os.Exit(1)
		}
		for {
			c, err := ln.Accept()
			if err != nil {
				os.Exit(0)
			}
			go func() { io.Copy(c, c); c.Close() }()
		}
	}
	os.Exit(m.Run())
}

func freePort(t *testing.T) int {
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	return ln.Addr().(*net.TCPAddr).Port
}

func fakeLlama(t *testing.T) *llamacpp.Install {
	if runtime.GOOS == "windows" {
		t.Skip("uses symlinks")
	}
	dir := t.TempDir()
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range []string{"ggml-rpc-server", "llama-server"} {
		if err := os.Symlink(self, filepath.Join(dir, n)); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("CARAVAN_FAKE_RPC", "1")
	t.Setenv("XDG_CACHE_HOME", t.TempDir()) // logs
	return &llamacpp.Install{Dir: dir}
}

var key = []byte("0123456789abcdef0123456789abcdef")

func signed(t *testing.T, url, path string) *http.Request {
	req, _ := http.NewRequest("POST", url+path, nil)
	req.Header.Set(pairing.Header, pairing.Sign(key, "L1", "POST", path, time.Now()))
	return req
}

func TestRPCStartRelayStop(t *testing.T) {
	rpcInternalPort = freePort(t)
	srv := &Server{
		Version: "test",
		State:   &config.Member{ID: "m1", Leader: &config.PairedLeader{ID: "L1", Name: "leader", Key: key}},
		Save:    func(*config.Member) error { return nil },
		Llama:   fakeLlama(t),
		RPCPort: freePort(t),
	}
	h := srv.Handler()
	srv.SetLogger(log.New(io.Discard, "", 0))
	ts := httptest.NewServer(h)
	defer ts.Close()
	defer srv.Close()

	// Unsigned requests are refused.
	resp, _ := http.Post(ts.URL+"/rpc/start", "", nil)
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("unsigned start: %s", resp.Status)
	}

	req := signed(t, ts.URL, "/rpc/start")
	resp, err := http.DefaultClient.Do(req)
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("start: %v %v", resp.Status, err)
	}

	// The same signed request again is a replay.
	again, _ := http.NewRequest("POST", ts.URL+"/rpc/start", nil)
	again.Header = req.Header
	if resp, _ := http.DefaultClient.Do(again); resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("replay: %s", resp.Status)
	}

	// The leader (127.0.0.1 here) reaches the server through the relay.
	c, err := net.Dial("tcp4", fmt.Sprintf("127.0.0.1:%d", srv.RPCPort))
	if err != nil {
		t.Fatal(err)
	}
	fmt.Fprintln(c, "hello")
	c.SetReadDeadline(time.Now().Add(5 * time.Second))
	line, err := bufio.NewReader(c).ReadString('\n')
	if err != nil || line != "hello\n" {
		t.Fatalf("relay echo: %q %v", line, err)
	}
	// A keepalive says whether the leader's connection is open.
	keepalive := func() (conns int, closed string) {
		t.Helper()
		resp, err := http.DefaultClient.Do(signed(t, ts.URL, "/rpc/keepalive"))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		var r protocol.RPCReply
		if err := json.NewDecoder(resp.Body).Decode(&r); err != nil || r.Conns == nil {
			t.Fatalf("keepalive reply %+v: %v", r, err)
		}
		return *r.Conns, r.Closed
	}
	if n, _ := keepalive(); n != 1 {
		t.Errorf("connections = %d, want 1", n)
	}
	c.Close()
	deadline := time.Now().Add(5 * time.Second)
	n, why := keepalive()
	for n != 0 && time.Now().Before(deadline) {
		time.Sleep(20 * time.Millisecond)
		n, why = keepalive()
	}
	if n != 0 || why != "the leader closed it" {
		t.Errorf("after closing: %d connections, %q", n, why)
	}

	if resp, _ := http.DefaultClient.Do(signed(t, ts.URL, "/rpc/keepalive")); resp.StatusCode != http.StatusOK {
		t.Fatalf("keepalive: %s", resp.Status)
	}
	if resp, _ := http.DefaultClient.Do(signed(t, ts.URL, "/rpc/stop")); resp.StatusCode != http.StatusOK {
		t.Fatalf("stop: %s", resp.Status)
	}
	if resp, _ := http.DefaultClient.Do(signed(t, ts.URL, "/rpc/keepalive")); resp.StatusCode != http.StatusGone {
		t.Fatalf("keepalive after stop: %s", resp.Status)
	}
}

func TestRelayRefusesOthersAndKeepaliveTimeout(t *testing.T) {
	rpcInternalPort = freePort(t)
	KeepaliveTimeout, watchEvery = 500*time.Millisecond, 50*time.Millisecond
	defer func() { KeepaliveTimeout, watchEvery = 60*time.Second, 5*time.Second }()
	logs := &strings.Builder{}
	srv := &Server{Version: "test", State: &config.Member{ID: "m1"}, Llama: fakeLlama(t), RPCPort: freePort(t)}
	srv.Handler()
	srv.SetLogger(log.New(syncWriter{logs}, "", 0))
	defer srv.Close()

	// The leader is somewhere else, so a connection from here is refused.
	if err := srv.rpc.start(srv, netipMust("10.9.9.9")); err != nil {
		t.Fatal(err)
	}
	c, err := net.Dial("tcp4", fmt.Sprintf("127.0.0.1:%d", srv.RPCPort))
	if err != nil {
		t.Fatal(err)
	}
	c.SetReadDeadline(time.Now().Add(5 * time.Second))
	if _, err := c.Read(make([]byte, 1)); err == nil {
		t.Error("a connection from a non-leader address was let through")
	}
	c.Close()

	// No keepalives: it stops on its own.
	deadline := time.Now().Add(5 * time.Second)
	for srv.rpc.running() && time.Now().Before(deadline) {
		time.Sleep(50 * time.Millisecond)
	}
	if srv.rpc.running() {
		t.Fatal("still running without keepalives")
	}
}

type syncWriter struct{ b *strings.Builder }

func (w syncWriter) Write(p []byte) (int, error) { return w.b.Write(p) }

func netipMust(s string) netip.Addr { return netip.MustParseAddr(s) }

// The relay knows when the leader is waiting for the RPC server to answer,
// so a frozen server can be told apart from an idle one.
func TestRelayWaiting(t *testing.T) {
	up, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer up.Close()
	answer := make(chan bool)
	go func() {
		c, err := up.Accept()
		if err != nil {
			return
		}
		defer c.Close()
		buf := make([]byte, 64)
		for range answer {
			n, _ := c.Read(buf)
			c.Write(buf[:n])
		}
	}()
	leaderSide, memberSide := net.Pipe()
	f := &flow{}
	go relay(memberSide, up.Addr().String(), f)
	defer leaderSide.Close()

	time.Sleep(50 * time.Millisecond)
	if w := f.waiting(); w != 0 {
		t.Fatalf("idle: waiting %s", w)
	}
	leaderSide.Write([]byte("graph_compute"))
	time.Sleep(100 * time.Millisecond)
	if w := f.waiting(); w < 50*time.Millisecond {
		t.Fatalf("no answer yet: waiting %s", w)
	}
	answer <- true
	leaderSide.SetReadDeadline(time.Now().Add(5 * time.Second))
	if _, err := leaderSide.Read(make([]byte, 64)); err != nil {
		t.Fatal(err)
	}
	if w := f.waiting(); w != 0 {
		t.Errorf("answered: waiting %s", w)
	}
	close(answer)
}
