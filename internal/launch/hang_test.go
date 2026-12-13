package launch

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ACooperDev/caravan/internal/config"
	"github.com/ACooperDev/caravan/internal/leader"
	"github.com/ACooperDev/caravan/internal/llamacpp"
	"github.com/ACooperDev/caravan/internal/planner"
)

// With CARAVAN_FAKE_LLAMA set, the test binary pretends to be a
// llama-server that's healthy, and stays that way.
func TestMain(m *testing.M) {
	if os.Getenv("CARAVAN_FAKE_LLAMA") != "" {
		for i, a := range os.Args {
			if a == "--port" {
				http.ListenAndServe("127.0.0.1:"+os.Args[i+1], http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, "{}") }))
			}
		}
		os.Exit(1)
	}
	os.Exit(m.Run())
}

// 2026-12-09: the Dell lost its connection in the middle of a reply, but
// here it still looked open, so llama-server waited (and stayed healthy)
// and Caravan noticed nothing. Now the member says so and the model stops.
func TestStopsWhenAMemberLosesItsConnection(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses symlinks")
	}
	old := keepaliveEvery
	keepaliveEvery = 50 * time.Millisecond
	defer func() { keepaliveEvery = old }()
	t.Setenv("XDG_CACHE_HOME", t.TempDir())
	t.Setenv("HOME", t.TempDir())
	t.Setenv("CARAVAN_FAKE_LLAMA", "1")

	var conns atomic.Int32
	conns.Store(1)
	member := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintf(w, `{"port":50052,"conns":%d,"closed":"passing data to the leader failed: reset"}`, conns.Load())
	}))
	defer member.Close()
	u, _ := url.Parse(member.URL)
	port, _ := strconv.Atoi(u.Port())

	dir := t.TempDir()
	self, _ := os.Executable()
	if err := os.Symlink(self, filepath.Join(dir, "llama-server")); err != nil {
		t.Fatal(err)
	}
	ln, _ := net.Listen("tcp", "127.0.0.1:0")
	llamaPort := ln.Addr().(*net.TCPAddr).Port
	ln.Close()

	r := &Runner{
		Llama: llamacpp.Install{Dir: dir},
		Config: Config{Weights: "/w.gguf", Context: 8192, CacheBits: 16, Port: llamaPort, Alias: "m",
			Plan:    planner.Plan{Machines: 1, Parts: []planner.Part{{Machine: "leader", Layers: 4}}},
			Devices: [][]Device{{{"CUDA0", 1000}}}},
		Proxy:     Proxy{Target: fmt.Sprintf("http://127.0.0.1:%d", llamaPort)},
		ProxyAddr: "127.0.0.1:0",
		Client: &leader.Client{Port: port, HTTP: &http.Client{Timeout: time.Second},
			State: &config.Leader{ID: "L1", Members: map[string]config.PairedMember{"m1": {Name: "dell", Key: []byte("0123456789abcdef0123456789abcdef")}}}},
		Members: []Member{{Name: "dell", Addr: netip.MustParseAddr("127.0.0.1"), ID: "m1"}},
		Out:     io.Discard,
	}
	r.OnReady = func() {
		// Loaded and fine for a while; then the connection breaks.
		time.AfterFunc(400*time.Millisecond, func() { conns.Store(0) })
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	err := r.Run(ctx)
	if err == nil || !strings.Contains(err.Error(), "dell (its connection to the model broke: passing data to the leader failed: reset) dropped out") {
		t.Fatalf("Run = %v", err)
	}
	if conns.Load() != 0 {
		t.Error("stopped before the connection broke")
	}
	// It says which member, so the model can run again without it.
	var d *DroppedError
	if !errors.As(err, &d) || !d.Loaded || len(d.IDs) != 1 || d.IDs[0] != "m1" || d.Context != 8192 {
		t.Errorf("dropped: %+v", d)
	}
}
