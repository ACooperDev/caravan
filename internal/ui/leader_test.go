package ui

import (
	"bytes"
	"context"
	"fmt"
	"log"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"

	tea "charm.land/bubbletea/v2"
	"github.com/charmbracelet/x/ansi"

	"github.com/ACooperDev/caravan/internal/config"
	"github.com/ACooperDev/caravan/internal/discovery"
	"github.com/ACooperDev/caravan/internal/hw"
	"github.com/ACooperDev/caravan/internal/leader"
	"github.com/ACooperDev/caravan/internal/llamacpp"
	"github.com/ACooperDev/caravan/internal/member"
	"github.com/ACooperDev/caravan/internal/ollama"
	"github.com/ACooperDev/caravan/internal/planner"
	"github.com/ACooperDev/caravan/internal/profile"
	"github.com/ACooperDev/caravan/internal/protocol"
)

// testModels offers a small model that fits anywhere and one that's too big.
func testModels() ([]Candidate, error) {
	small := &profile.Profile{Supported: true, MaxContext: 32768}
	huge := &profile.Profile{Supported: true, MaxContext: 32768}
	for i := 0; i < 8; i++ {
		small.Layers = append(small.Layers, profile.Layer{Weights: 100 << 20, KVPerToken: 4096})
		huge.Layers = append(huge.Layers, profile.Layer{Weights: 100 << 30, KVPerToken: 4096})
	}
	return []Candidate{
		{Name: "huge:1t", Model: planner.Model{Profile: huge}},
		{Name: "small:1b", Model: planner.Model{Profile: small}},
	}, nil
}

var bigLeader = hw.Info{Hostname: "workstation", RAMFree: 16 << 30,
	GPUs: []hw.GPU{{Name: "RTX 4090", Backend: "cuda", MemTotal: 24 << 30, MemFree: 23 << 30}}}

type syncBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (s *syncBuffer) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.Write(p)
}

func (s *syncBuffer) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.String()
}

func key(s string) tea.KeyPressMsg {
	switch s {
	case "space":
		return tea.KeyPressMsg{Code: tea.KeySpace, Text: " "}
	case "enter":
		return tea.KeyPressMsg{Code: tea.KeyEnter}
	}
	return tea.KeyPressMsg{Code: rune(s[0]), Text: s}
}

// step feeds a message to the model and runs the command it returns (if
// any) once, feeding the result back in, like the Bubble Tea runtime.
func step(t *testing.T, m tea.Model, msg tea.Msg) tea.Model {
	t.Helper()
	m, cmd := m.Update(msg)
	for cmd != nil {
		out := cmd()
		if out == nil {
			break
		}
		if _, quit := out.(tea.QuitMsg); quit {
			break
		}
		m, cmd = m.Update(out)
	}
	return m
}

func TestLeaderScreenPairsAndSelects(t *testing.T) {
	// A real member API on localhost.
	logBuf := &syncBuffer{}
	srv := &member.Server{
		Version: "test",
		State:   &config.Member{ID: "member-1"},
		Save:    func(*config.Member) error { return nil },
	}
	h := srv.Handler()
	srv.SetLogger(log.New(logBuf, "", 0))
	ts := httptest.NewServer(h)
	defer ts.Close()
	ap := netip.MustParseAddrPort(ts.Listener.Addr().String())

	saved := 0
	client := &leader.Client{
		Name:  "leader",
		State: &config.Leader{ID: "L1", Members: map[string]config.PairedMember{}},
		Port:  int(ap.Port()),
		HTTP:  &http.Client{Timeout: 5 * time.Second},
		Save:  func(*config.Leader) error { saved++; return nil },
	}
	scans := 0
	scan := func(ctx context.Context) ([]discovery.Member, error) {
		// Like a real member: once paired, it says so and shows this
		// leader its details.
		scans++
		paired := srv.State.Leader != nil
		st := protocol.Status{Protocol: protocol.Version, ID: "member-1", Paired: paired, Machine: hw.Info{Hostname: "macbook"}}
		if paired {
			st.Details = true
			st.Machine.GPUs = []hw.GPU{{Name: "Apple M5", MemFree: 10 << 30, MemTotal: 16 << 30}}
			st.Link = protocol.Link{Kind: "ethernet", SpeedMbps: 1000}
		}
		return []discovery.Member{{Addr: ap.Addr(), Status: st, Ping: 500 * time.Microsecond}}, nil
	}

	var m tea.Model = New(client, scan, bigLeader, testModels, "small:1b")
	m = step(t, m, m.Init()())
	if v := m.View().Content; !strings.Contains(v, "macbook") || !strings.Contains(v, "new") || strings.Contains(v, "Apple M5") {
		t.Fatalf("member not listed as new, without details:\n%s", v)
	}

	// Space on a new member starts pairing; the member shows a code.
	m = step(t, m, key("space"))
	if !strings.Contains(m.View().Content, "Type the code") {
		t.Fatalf("no code prompt:\n%s", m.View().Content)
	}
	code := regexp.MustCompile(`code on the leader:\s+(\d{4})`).FindStringSubmatch(logBuf.String())
	if code == nil {
		t.Fatalf("member showed no code:\n%s", logBuf.String())
	}
	for _, d := range code[1] {
		m = step(t, m, key(string(d)))
	}
	if v := m.View().Content; !strings.Contains(v, "[x]   macbook") || !strings.Contains(v, "Apple M5") || scans != 2 {
		t.Fatalf("not paired, selected and rescanned for its details (%d scans):\n%s", scans, v)
	}
	if saved == 0 {
		t.Error("leader didn't save the pairing")
	}

	// Enter moves on to the model list, with the last model highlighted.
	m = step(t, m, key("enter"))
	v := m.View().Content
	if !strings.Contains(v, "Models for workstation + macbook") || !strings.Contains(v, "won't fit") || !strings.Contains(v, "leader ") {
		t.Fatalf("model list:\n%s", v)
	}
	// The model that doesn't fit can't be chosen.
	m = step(t, m, key("k")) // up, to huge:1t
	m = step(t, m, key("enter"))
	if m.(Model).Result().Confirmed || !strings.Contains(m.View().Content, "won't fit") {
		t.Fatalf("a model that doesn't fit was accepted:\n%s", m.View().Content)
	}
	m = step(t, m, key("j")) // down, to small:1b
	m = step(t, m, key("enter"))
	res := m.(Model).Result()
	if !res.Confirmed || len(res.Selected) != 1 || res.Selected[0].Member.Status.ID != "member-1" || res.Model.Name != "small:1b" {
		t.Fatalf("result = %+v", res)
	}
}

func TestLeaderScreenRemembersSelection(t *testing.T) {
	// A member already paired with this leader, selected last time.
	srv := &member.Server{
		Version: "test",
		State: &config.Member{ID: "member-1", Leader: &config.PairedLeader{
			ID: "L1", Name: "leader", Key: []byte("0123456789abcdef0123456789abcdef"),
		}},
		Save: func(*config.Member) error { return nil },
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()
	ap := netip.MustParseAddrPort(ts.Listener.Addr().String())
	client := &leader.Client{
		Name: "leader",
		State: &config.Leader{
			ID:       "L1",
			Members:  map[string]config.PairedMember{"member-1": {Name: "macbook", Key: []byte("0123456789abcdef0123456789abcdef")}},
			Selected: []string{"member-1"},
		},
		Port: int(ap.Port()),
		HTTP: &http.Client{Timeout: 5 * time.Second},
		Save: func(*config.Leader) error { return nil },
	}
	scan := func(ctx context.Context) ([]discovery.Member, error) {
		return []discovery.Member{{Addr: ap.Addr(), Status: protocol.Status{
			Protocol: protocol.Version, ID: "member-1", Paired: true, Machine: hw.Info{Hostname: "macbook"},
		}}}, nil
	}
	var m tea.Model = New(client, scan, bigLeader, testModels, "")
	m = step(t, m, m.Init()())
	if v := m.View().Content; !strings.Contains(v, "[x]   macbook") || !strings.Contains(v, "paired") {
		t.Fatalf("paired member not preselected:\n%s", v)
	}
	// Space now just toggles it off.
	m = step(t, m, key("space"))
	if strings.Contains(m.View().Content, "[x]   macbook") {
		t.Fatal("space should deselect a paired member")
	}
}

func TestContextLabels(t *testing.T) {
	small, _ := testModels()
	r := ModelRow{Candidate: small[1]}
	r.Model.Profile.MaxContext = 262144
	r.Fit = planner.Fit{Bits: 16, MaxContext: 32768, MaxContextQ8: 65536, Suggested: 32768}
	for set, want := range map[uint64]string{
		0:      "Ollama default",
		16384:  "16k",
		65536:  "64k (needs 8-bit)",
		131072: "128k (too big here)",
	} {
		r.SetContext, r.Ollama = set, true
		if got := setLabel(r); got != want {
			t.Errorf("set %d: got %q, want %q", set, got, want)
		}
	}
	r.SetContext, r.Ollama = 0, false
	if got := setLabel(r); got != "—" {
		t.Errorf("plain file: got %q", got)
	}
	if l := modelLine(r); l[4] != "256k" {
		t.Errorf("supported column: %v", l)
	}
}

// TestModelColumnsAlign checks every row's columns start where the header's
// do, whatever the width of the values.
func TestModelColumnsAlign(t *testing.T) {
	cands, _ := testModels()
	small := cands[1]
	rows := []ModelRow{}
	for i, set := range []uint64{0, 32768, 131072, 65536} {
		c := small
		c.Name = fmt.Sprintf("model-%d", i)
		c.SetContext, c.Ollama = set, true
		rows = append(rows, ModelRow{Candidate: c, Fit: planner.FitContext(c.Model, []planner.Machine{planner.FromInfo(bigLeader, true)}, 1, 16)})
	}
	m := New(nil, nil, bigLeader, nil, "")
	m.mode, m.modelRows = modeModels, rows
	m.modelCursor = 0
	var b strings.Builder
	m.viewModels(&b)
	lines := strings.Split(b.String(), "\n")
	var header string
	for _, l := range lines {
		if s := strings.TrimSpace(ansi.Strip(l)); strings.HasPrefix(s, "Model ") && strings.Contains(s, "Suggested context") {
			header = ansi.Strip(l)
		}
	}
	// Compare screen columns, not bytes ("—" is one column, three bytes).
	hr := []rune(header)
	col := len([]rune(header[:max(strings.Index(header, "Suggested context"), 0)]))
	if !strings.Contains(header, "Suggested context") {
		t.Fatalf("no header in:\n%s", b.String())
	}
	n := 0
	for _, l := range lines {
		l = ansi.Strip(l)
		if !strings.HasPrefix(strings.TrimSpace(l), "model-") {
			continue
		}
		n++
		r := []rune(l)
		if len(r) <= col || r[col-1] != ' ' || r[col] == ' ' {
			t.Errorf("Suggested column misaligned:\n%s\n%s", string(hr), l)
		}
	}
	if n != len(rows) {
		t.Fatalf("found %d rows, want %d:\n%s", n, len(rows), b.String())
	}
}

func TestRunsOn(t *testing.T) {
	for _, c := range []struct {
		plan planner.Plan
		want string
	}{
		{planner.Plan{Machines: 1}, "leader"},
		{planner.Plan{Machines: 1, ExpertsInRAM: 12}, "leader + RAM"},
		{planner.Plan{Machines: 2}, "leader + 1 member"},
		{planner.Plan{Machines: 3, CPULayers: 4}, "leader + 2 members + RAM"},
		{planner.Plan{Machines: 2, Parts: []planner.Part{{Machine: "workstation (leader)"}, {Machine: "dell", Layers: 40}}}, "on dell"},
		{planner.Plan{Machines: 3, Parts: []planner.Part{{}, {Layers: 20}, {Layers: 20}}}, "2 members"},
	} {
		if got := runsOn(c.plan); got != c.want {
			t.Errorf("runsOn(%+v) = %q, want %q", c.plan, got, c.want)
		}
	}
}

func TestCacheKeyTogglesAndRemembers(t *testing.T) {
	saved := 0
	client := &leader.Client{
		State: &config.Leader{ID: "L1", Members: map[string]config.PairedMember{}},
		Save:  func(*config.Leader) error { saved++; return nil },
	}
	m := New(client, nil, bigLeader, testModels, "small:1b")
	m.mode = modeModels
	var tm tea.Model = step(t, m, m.loadModelsCmd()())
	row := func() string {
		for _, l := range strings.Split(ansi.Strip(tm.View().Content), "\n") {
			if strings.Contains(l, "small:1b") {
				return l
			}
		}
		return ""
	}
	if !strings.Contains(row(), "16-bit") {
		t.Fatalf("default should be 16-bit: %q", row())
	}
	tm = step(t, tm, key("c")) // on small:1b, the last model
	if client.State.CacheBits("small:1b") != 8 || saved != 1 {
		t.Fatalf("not remembered: %v, saved %d", client.State.Cache8, saved)
	}
	if !strings.Contains(row(), " 8-bit") || !strings.Contains(tm.View().Content, "now uses the 8-bit context cache") {
		t.Errorf("row %q, view:\n%s", row(), tm.View().Content)
	}
	tm = step(t, tm, key("c"))
	if client.State.CacheBits("small:1b") != 16 || len(client.State.Cache8) != 0 {
		t.Errorf("back to 16-bit: %v", client.State.Cache8)
	}
}

func TestRowUsesTheLaunchContext(t *testing.T) {
	cands, _ := testModels()
	machines := []planner.Machine{planner.FromInfo(bigLeader, true)}
	r := ModelRow{Candidate: cands[1]}
	r.SetContext = 16384
	planRow(&r, machines, 16)
	if r.Context != 16384 || r.Note != "set in the Modelfile" || r.Fit.Suggested != 32768 {
		t.Errorf("set context: %+v", r)
	}
	r.SetContext = 0
	planRow(&r, machines, 16)
	if r.Context != 32768 || r.Note != "suggested for these machines" {
		t.Errorf("no set context: %+v", r)
	}
}

func TestOutdatedMemberCantBeSelected(t *testing.T) {
	client := &leader.Client{State: &config.Leader{ID: "L1", Members: map[string]config.PairedMember{}}}
	scan := func(ctx context.Context) ([]discovery.Member, error) {
		return []discovery.Member{{Addr: netip.MustParseAddr("192.168.1.20"), Status: protocol.Status{
			Protocol: protocol.Version - 1, ID: "old", Machine: hw.Info{Hostname: "oldmac"},
		}}}, nil
	}
	var m tea.Model = New(client, scan, bigLeader, testModels, "")
	m = step(t, m, m.Init()())
	if !strings.Contains(m.View().Content, "update Caravan") {
		t.Fatalf("not marked:\n%s", m.View().Content)
	}
	m = step(t, m, key("space"))
	if m.(Model).rows[0].Selected || !strings.Contains(m.View().Content, "Update Caravan there") {
		t.Errorf("an outdated member was selectable:\n%s", m.View().Content)
	}
}

// A member on an older Caravan with the same protocol but an older
// llama.cpp: marked, its release shown, not selectable.
func TestOldLlamaMemberCantBeSelected(t *testing.T) {
	client := &leader.Client{State: &config.Leader{ID: "L1", Members: map[string]config.PairedMember{}}}
	scan := func(ctx context.Context) ([]discovery.Member, error) {
		return []discovery.Member{{Addr: netip.MustParseAddr("192.168.1.21"), Status: protocol.Status{
			Protocol: protocol.Version, ID: "dell", Machine: hw.Info{Hostname: "dell"},
			Llama: "version: 1.1.0-dev (build 12774, commit 171527522)", LlamaMatch: true, LlamaBuild: "cuda13", Details: true,
		}}}, nil
	}
	var m tea.Model = New(client, scan, bigLeader, testModels, "")
	m = step(t, m, m.Init()())
	view := m.View().Content
	if !strings.Contains(view, "update Caravan") || !strings.Contains(view, "cuda13 b12774") {
		t.Fatalf("not marked:\n%s", view)
	}
	m = step(t, m, key("space"))
	if m.(Model).rows[0].Selected || !strings.Contains(m.View().Content, "llama.cpp b12774, this leader "+llamacpp.Version) {
		t.Errorf("selectable, or no reason given:\n%s", m.View().Content)
	}
}

func TestOnKeyRunsTheModelOnAMember(t *testing.T) {
	client := &leader.Client{State: &config.Leader{ID: "L1", Members: map[string]config.PairedMember{}}}
	m := New(client, nil, bigLeader, testModels, "small:1b")
	m.mode = modeModels
	m.result.Selected = []Row{{Member: discovery.Member{Status: protocol.Status{ID: "d", Details: true,
		Machine: hw.Info{Hostname: "dell", GPUs: []hw.GPU{{Name: "Quadro", MemTotal: 16 << 30, MemFree: 15 << 30}}}}}}}
	var tm tea.Model = step(t, m, m.loadModelsCmd()())
	row := func() string {
		for _, l := range strings.Split(ansi.Strip(tm.View().Content), "\n") {
			if strings.Contains(l, "small:1b") {
				return l
			}
		}
		return ""
	}
	if !strings.Contains(row(), "leader") {
		t.Fatalf("small model should start on the leader: %q", row())
	}
	tm = step(t, tm, key("o"))
	if !strings.Contains(row(), "on dell") || !strings.Contains(tm.View().Content, "This PC serves the API") {
		t.Fatalf("not on dell: %q\n%s", row(), tm.View().Content)
	}
	if r := tm.(Model).modelRows[tm.(Model).modelCursor]; r.On != "dell" || !r.Plan.OnMember() {
		t.Errorf("row: %+v", r)
	}
	tm = step(t, tm, key("o")) // back to automatic
	if r := tm.(Model).modelRows[tm.(Model).modelCursor]; r.On != "" || r.Plan.OnMember() {
		t.Errorf("not back to automatic: %+v", r.Plan)
	}
	tm = step(t, tm, key("o"))
	tm = step(t, tm, key("enter"))
	if res := tm.(Model).result; !res.Confirmed || res.Model.On != "dell" {
		t.Errorf("launch doesn't carry the member: %+v", res.Model.On)
	}
}

// A paired member whose "caravan join" couldn't download llama.cpp: shown as
// missing, not preselected even if it was last time, and not selectable.
func TestMemberWithoutLlamaCantBeSelected(t *testing.T) {
	srv := &member.Server{
		Version: "test",
		State: &config.Member{ID: "member-1", Leader: &config.PairedLeader{
			ID: "L1", Name: "leader", Key: []byte("0123456789abcdef0123456789abcdef"),
		}},
		Save: func(*config.Member) error { return nil },
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()
	ap := netip.MustParseAddrPort(ts.Listener.Addr().String())
	client := &leader.Client{
		Name: "leader",
		State: &config.Leader{
			ID:       "L1",
			Members:  map[string]config.PairedMember{"member-1": {Name: "macbook", Key: []byte("0123456789abcdef0123456789abcdef")}},
			Selected: []string{"member-1"},
		},
		Port: int(ap.Port()),
		HTTP: &http.Client{Timeout: 5 * time.Second},
		Save: func(*config.Leader) error { return nil },
	}
	scan := func(ctx context.Context) ([]discovery.Member, error) {
		return []discovery.Member{{Addr: ap.Addr(), Status: protocol.Status{
			Protocol: protocol.Version, ID: "member-1", Paired: true, Details: true, Machine: hw.Info{Hostname: "macbook"},
		}}}, nil
	}
	var m tea.Model = New(client, scan, bigLeader, testModels, "")
	m = step(t, m, m.Init()())
	v := m.View().Content
	if strings.Contains(v, "[x]   macbook") || !strings.Contains(v, "missing") {
		t.Fatalf("member without llama.cpp preselected or not marked:\n%s", v)
	}
	m = step(t, m, key("space"))
	if m.(Model).rows[0].Selected || !strings.Contains(m.View().Content, "couldn't download it") {
		t.Errorf("selectable, or no reason given:\n%s", m.View().Content)
	}
}

// GPUs that other programs are using are pointed out, on the leader and
// on members.
func TestGPUInUseNote(t *testing.T) {
	busy := bigLeader
	busy.GPUs = []hw.GPU{{Name: "RTX", MemTotal: 16 << 30, MemFree: 1 << 29}}
	client := &leader.Client{State: &config.Leader{ID: "L1", Members: map[string]config.PairedMember{}}}
	scan := func(ctx context.Context) ([]discovery.Member, error) {
		return []discovery.Member{{Addr: netip.MustParseAddrPort("192.168.1.22:1").Addr(), Status: protocol.Status{
			Protocol: protocol.Version, ID: "dell", Details: true, Llama: "version: 1.1.1-dev (build " + strings.TrimPrefix(llamacpp.Version, "b") + ", commit " + llamacpp.Commit + ")",
			Machine: hw.Info{Hostname: "dell", GPUs: []hw.GPU{{Name: "RTX", MemTotal: 16 << 30, MemFree: 4 << 30}}},
		}}}, nil
	}
	var m tea.Model = New(client, scan, busy, testModels, "")
	m = step(t, m, m.Init()())
	v := m.View().Content
	if !strings.Contains(v, "This PC's GPU is in use by another program: 0.5 GB of 16.0 GB free") {
		t.Errorf("no note for the leader:\n%s", v)
	}
	if !strings.Contains(v, "dell's GPU is in use by another program: 4.0 GB of 16.0 GB free") {
		t.Errorf("no note for the member:\n%s", v)
	}
}

// The MTP column shows the model's own draft count; s turns tuning on
// (and off), and once tuned the column shows the count Caravan found for
// where the model would run.
func TestMTPKeyAndColumn(t *testing.T) {
	models := func() ([]Candidate, error) {
		p := &profile.Profile{Supported: true, MaxContext: 32768, HasMTP: true}
		for i := 0; i < 8; i++ {
			p.Layers = append(p.Layers, profile.Layer{Weights: 100 << 20, KVPerToken: 4096})
		}
		return []Candidate{
			{Name: "mtp:1b", WeightsID: "sha256-w", Model: planner.Model{Profile: p}, Drafts: 4},
			{Name: "other-128k", WeightsID: "sha256-w", Model: planner.Model{Profile: p}, Drafts: 4},
		}, nil
	}
	state := &config.Leader{ID: "L1", Members: map[string]config.PairedMember{}}
	client := &leader.Client{State: state, Save: func(*config.Leader) error { return nil }}
	m := New(client, nil, bigLeader, models, "mtp:1b")
	m.mode = modeModels
	var tm tea.Model = step(t, m, m.loadModelsCmd()())
	rowOf := func(name string) string {
		for _, l := range strings.Split(ansi.Strip(tm.View().Content), "\n") {
			if strings.Contains(l, name) && !strings.Contains(l, "MTP for") {
				return strings.TrimSpace(l)
			}
		}
		return ""
	}
	row := func() string { return rowOf("mtp:1b") }
	if !strings.HasSuffix(row(), " 4") {
		t.Fatalf("the model's own count: %q", row())
	}
	tm = step(t, tm, key("s"))
	if !state.IsMTPAuto("sha256-w") || !strings.HasSuffix(row(), "auto") {
		t.Fatalf("tuning on: %q", row())
	}
	// Measured on this PC: 2 beat off, 4 was slower than 2.
	speeds := state.MTPSpeedsFor("sha256-w", false)
	speeds[2] = &config.Speed{Replies: 5, Tokens: 2000, Seconds: 2000 / 38.0}
	speeds[0] = &config.Speed{Replies: 5, Tokens: 2000, Seconds: 2000 / 31.0}
	speeds[4] = &config.Speed{Replies: 5, Tokens: 2000, Seconds: 2000 / 30.0}
	if !strings.HasSuffix(row(), "auto: 2") {
		t.Errorf("tuned: %q", row())
	}
	// A variant shares the weights, so the tuning too.
	if v := rowOf("other-128k"); !strings.HasSuffix(v, "auto: 2") {
		t.Errorf("variant: %q", v)
	}
	tm = step(t, tm, key("s"))
	if state.IsMTPAuto("sha256-w") || !strings.HasSuffix(row(), " 4") {
		t.Errorf("tuning off: %q", row())
	}
}

// A model Ollama has in another format (MLX on a Mac) is listed as "Ollama
// only", and choosing it says why.
func TestOllamaOnlyModel(t *testing.T) {
	models := func() ([]Candidate, error) {
		return []Candidate{{Name: "nemotron:mlx", Err: fmt.Errorf("%w (safetensors, nvfp4)", ollama.ErrNotGGUF)}}, nil
	}
	m := New(nil, nil, bigLeader, models, "")
	m.mode = modeModels
	var tm tea.Model = step(t, m, m.loadModelsCmd()())
	if v := ansi.Strip(tm.View().Content); !strings.Contains(v, "Ollama only") {
		t.Fatalf("not marked:\n%s", v)
	}
	tm = step(t, tm, key("enter"))
	if v := ansi.Strip(tm.View().Content); !strings.Contains(v, "can't run with Caravan") || !strings.Contains(v, "nvfp4") {
		t.Errorf("no reason given:\n%s", v)
	}
}
