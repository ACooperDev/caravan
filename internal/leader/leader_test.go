package leader

import (
	"bytes"
	"context"
	"errors"
	"log"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"regexp"
	"sync"
	"testing"
	"time"

	"github.com/ACooperDev/caravan/internal/config"
	"github.com/ACooperDev/caravan/internal/discovery"
	"github.com/ACooperDev/caravan/internal/member"
	"github.com/ACooperDev/caravan/internal/protocol"
)

// syncBuffer collects the member's log, where it prints the code.
type syncBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (s *syncBuffer) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.Write(p)
}

func (s *syncBuffer) code(t *testing.T) string {
	s.mu.Lock()
	defer s.mu.Unlock()
	m := regexp.MustCompile(`code on the leader:\s+(\d{4})`).FindAllStringSubmatch(s.b.String(), -1)
	if len(m) == 0 {
		t.Fatalf("member didn't show a code; log:\n%s", s.b.String())
	}
	return m[len(m)-1][1]
}

// testMember starts a member's API on localhost.
func testMember(t *testing.T) (*member.Server, *syncBuffer, netip.Addr, int) {
	t.Helper()
	logBuf := &syncBuffer{}
	srv := &member.Server{
		Version: "test",
		State:   &config.Member{ID: "member-1"},
		Save:    func(*config.Member) error { return nil },
	}
	h := srv.Handler()
	srv.SetLogger(log.New(logBuf, "", 0))
	ts := httptest.NewServer(h)
	t.Cleanup(ts.Close)
	ap := netip.MustParseAddrPort(ts.Listener.Addr().String())
	return srv, logBuf, ap.Addr(), int(ap.Port())
}

func testLeader(id string, port int) *Client {
	return &Client{
		Name:  "leader-" + id,
		State: &config.Leader{ID: id, Members: map[string]config.PairedMember{}},
		Port:  port,
		HTTP:  &http.Client{Timeout: 5 * time.Second},
		Save:  func(*config.Leader) error { return nil },
	}
}

func TestPairing(t *testing.T) {
	ctx := context.Background()
	srv, logBuf, addr, port := testMember(t)
	c := testLeader("L1", port)

	if got := c.PairState(ctx, addr, "member-1", false); got != Unpaired {
		t.Fatalf("before pairing: %v", got)
	}

	p, err := c.StartPairing(ctx, addr, "mac")
	if err != nil {
		t.Fatal(err)
	}
	code := logBuf.code(t)
	wrong := "0000"
	if code == wrong {
		wrong = "1111"
	}
	var wc ErrWrongCode
	if err := p.Finish(ctx, wrong); !errors.As(err, &wc) || wc.TriesLeft != 2 {
		t.Fatalf("wrong code: got %v", err)
	}
	if err := p.Finish(ctx, code); err != nil {
		t.Fatalf("right code: %v", err)
	}
	if _, ok := c.State.Members["member-1"]; !ok {
		t.Fatal("leader didn't save the member")
	}
	if srv.State.Leader == nil || srv.State.Leader.ID != "L1" {
		t.Fatal("member didn't save the leader")
	}
	if got := c.PairState(ctx, addr, "member-1", true); got != Paired {
		t.Fatalf("after pairing: %v", got)
	}

	// A member that doesn't answer the check (e.g. the network is full of
	// model weights) isn't reported as paired elsewhere.
	gone := testLeader("L1", 1) // nothing listens on port 1
	gone.State = c.State
	if got := gone.PairState(ctx, addr, "member-1", true); got != NoAnswer {
		t.Fatalf("no answer: %v", got)
	}

	// Another leader can't pair, and isn't recognised.
	other := testLeader("L2", port)
	if _, err := other.StartPairing(ctx, addr, "mac"); err == nil {
		t.Fatal("a second leader was allowed to pair")
	}
	if got := other.PairState(ctx, addr, "member-1", true); got != PairedOther {
		t.Fatalf("second leader sees %v", got)
	}
	// It can't fake the first leader's identity without its key.
	other.State.ID = "L1"
	other.State.Members["member-1"] = config.PairedMember{Key: []byte("not the key, but 32 bytes long..")}
	if got := other.PairState(ctx, addr, "member-1", true); got != PairedOther {
		t.Fatalf("forged leader sees %v", got)
	}
}

func TestPairingCancelledAfterThreeWrongCodes(t *testing.T) {
	ctx := context.Background()
	_, logBuf, addr, port := testMember(t)
	c := testLeader("L1", port)
	p, err := c.StartPairing(ctx, addr, "mac")
	if err != nil {
		t.Fatal(err)
	}
	code := logBuf.code(t)
	wrong := "0000"
	if code == wrong {
		wrong = "1111"
	}
	for i := 0; i < 3; i++ {
		p.Finish(ctx, wrong)
	}
	// Even the right code is refused now: the attempt was cancelled.
	if err := p.Finish(ctx, code); err == nil {
		t.Fatal("pairing should be cancelled after three wrong codes")
	}
}

// A leader that forgot a member ("caravan forget") can pair it again: the
// member still holds the old key but accepts the same leader.
func TestPairAgainAfterForget(t *testing.T) {
	ctx := context.Background()
	srv, logBuf, addr, port := testMember(t)
	c := testLeader("L1", port)
	p, err := c.StartPairing(ctx, addr, "mac")
	if err != nil {
		t.Fatal(err)
	}
	if err := p.Finish(ctx, logBuf.code(t)); err != nil {
		t.Fatal(err)
	}
	oldKey := srv.State.Leader.Key

	c.State.Forget("member-1")
	if got := c.PairState(ctx, addr, "member-1", true); got != PairedOther {
		t.Fatalf("after forgetting: %v", got)
	}
	p, err = c.StartPairing(ctx, addr, "mac")
	if err != nil {
		t.Fatalf("pairing again: %v", err)
	}
	if err := p.Finish(ctx, logBuf.code(t)); err != nil {
		t.Fatal(err)
	}
	if bytes.Equal(srv.State.Leader.Key, oldKey) {
		t.Error("member kept the old key")
	}
	if got := c.PairState(ctx, addr, "member-1", true); got != Paired {
		t.Fatalf("after pairing again: %v", got)
	}
}

// /status: anyone gets the basics; the paired leader's scan gets the
// details; another leader's signature gets nothing more.
func TestStatusDetailsOnlyForPairedLeader(t *testing.T) {
	ctx := context.Background()
	srv, logBuf, addr, port := testMember(t)
	srv.LlamaVersion = "version: 1.1.1-dev (build 13017, commit f5e106b4e)"
	c := testLeader("L1", port)
	scan := func(sign func(id, path string) string) protocol.Status {
		t.Helper()
		found, err := discovery.Scan(ctx, discovery.Options{Port: port, Timeout: 300 * time.Millisecond, Extra: []netip.Addr{addr}, Sign: sign})
		if err != nil || len(found) != 1 {
			t.Fatalf("scan: %v, %d found", err, len(found))
		}
		return found[0].Status
	}

	st := scan(c.Sign) // not paired yet: nothing to sign with
	if st.Details || st.Llama != "" || len(st.Machine.GPUs) != 0 || st.Machine.RAMTotal != 0 || st.Machine.Hostname == "" || st.ID != "member-1" {
		t.Errorf("unpaired member gave more than the basics: %+v", st)
	}

	p, err := c.StartPairing(ctx, addr, "mac")
	if err != nil {
		t.Fatal(err)
	}
	if err := p.Finish(ctx, logBuf.code(t)); err != nil {
		t.Fatal(err)
	}
	if st := scan(nil); st.Details || !st.Paired || st.Llama != "" {
		t.Errorf("unsigned request got the details: %+v", st)
	}
	if st := scan(c.Sign); !st.Details || st.Llama == "" || st.Machine.RAMTotal == 0 {
		t.Errorf("paired leader didn't get the details: %+v", st)
	}
	other := testLeader("L2", port)
	other.State.Members["member-1"] = config.PairedMember{Key: []byte("not the key, but 32 bytes long..")}
	if st := scan(other.Sign); st.Details {
		t.Errorf("another leader got the details: %+v", st)
	}
}
