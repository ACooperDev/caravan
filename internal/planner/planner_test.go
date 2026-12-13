package planner

import (
	"strings"
	"testing"

	"github.com/ACooperDev/caravan/internal/profile"
)

const gb = uint64(1 << 30)

// moe makes a 40-layer MoE profile of about total bytes, 90% experts, with
// attention on every 4th layer and linear attention elsewhere.
func moe(total uint64) *profile.Profile {
	p := &profile.Profile{ExpertsUsed: 8, ExpertsTotal: 256, MaxContext: 262144, HasMTP: true}
	per := total / 40
	for i := 0; i < 40; i++ {
		l := profile.Layer{Weights: per / 10, Experts: per * 9 / 10}
		if i%4 == 3 {
			l.KVPerToken = 2 * 512 * 2
		} else {
			l.State = 2 << 20
		}
		p.Layers = append(p.Layers, l)
	}
	return p
}

// dense makes a 60-layer dense profile of about total bytes.
func dense(total uint64) *profile.Profile {
	p := &profile.Profile{MaxContext: 131072}
	for i := 0; i < 60; i++ {
		p.Layers = append(p.Layers, profile.Layer{Weights: total / 60, KVPerToken: 8 * 256 * 2})
	}
	return p
}

var (
	leader  = Machine{Name: "leader", GPUFree: 16 * gb, RAMFree: 24 * gb}
	member  = Machine{Name: "member", GPUFree: 16 * gb}
	mac     = Machine{Name: "mac", GPUFree: 12 * gb}
	busyMac = Machine{Name: "mac", GPUFree: 8 * gb}
	opt8k   = Options{Context: 8192, CacheBits: 16}
)

func TestSmallModelStaysOnTheLeader(t *testing.T) {
	plan, err := Best(Model{Profile: moe(8 * gb)}, []Machine{leader, member}, Options{Context: 32768, CacheBits: 16})
	if err != nil {
		t.Fatal(err)
	}
	if plan.Machines != 1 || plan.UsesRAM() {
		t.Errorf("want the leader's GPU alone, got %+v", plan)
	}
}

// The three phase 1 cases.
func TestRuleMatchesPhase1(t *testing.T) {
	cases := []struct {
		name         string
		model        *profile.Profile
		machines     []Machine
		wantMachines int
		wantRAM      bool
	}{
		// 35B MoE, 21 GB: fits on GPUs only split → split (measured 80 vs 69 tok/s).
		{"35B MoE", moe(21 * gb), []Machine{leader, mac}, 2, false},
		// Same, but the Mac is busy: no all-GPU plan → leader + RAM.
		{"35B MoE, busy Mac", moe(21 * gb), []Machine{leader, busyMac}, 1, true},
		// 27B dense, 17 GB: just too big for one GPU → split (27 vs 14 tok/s).
		{"27B dense", dense(17 * gb), []Machine{leader, mac}, 2, false},
		// 35B MoE 8-bit, ~36 GB: no all-GPU plan → fewest machines, leader +
		// RAM (36 vs 33 tok/s).
		{"35B MoE 8-bit", moe(36 * gb), []Machine{leader, mac}, 1, true},
	}
	for _, c := range cases {
		plan, err := Best(Model{Profile: c.model}, c.machines, opt8k)
		if err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		if plan.Machines != c.wantMachines || plan.UsesRAM() != c.wantRAM {
			t.Errorf("%s: got %d machines, RAM %v; want %d, RAM %v", c.name, plan.Machines, plan.UsesRAM(), c.wantMachines, c.wantRAM)
		}
	}
}

func TestExpertsGoToTheLeadersRAMOnly(t *testing.T) {
	plan, err := Best(Model{Profile: moe(30 * gb)}, []Machine{leader}, opt8k)
	if err != nil {
		t.Fatal(err)
	}
	if plan.ExpertsInRAM == 0 || plan.Parts[0].RAM == 0 {
		t.Errorf("experts should overflow to the leader's RAM: %+v", plan)
	}
}

func TestTooBig(t *testing.T) {
	_, err := Best(Model{Profile: dense(80 * gb)}, []Machine{leader, mac}, opt8k)
	if err == nil || !strings.Contains(err.Error(), "needs about") {
		t.Errorf("want a 'needs about' error, got %v", err)
	}
}

func TestEveryMachineGetsLayers(t *testing.T) {
	plan, err := Best(Model{Profile: moe(36 * gb)}, []Machine{leader, member, mac}, opt8k)
	if err != nil {
		t.Fatal(err)
	}
	if plan.Machines != 3 || plan.UsesRAM() {
		t.Fatalf("want all three GPUs, got %+v", plan)
	}
	for _, p := range plan.Parts {
		if p.Layers == 0 {
			t.Errorf("%s has no layers in %+v", p.Machine, plan)
		}
	}
}

func TestSortMembersByFreeGPU(t *testing.T) {
	ms := []Machine{leader, busyMac, member, mac}
	SortMembers(ms)
	if ms[0].Name != "leader" || ms[1].Name != "member" || ms[3].GPUFree != busyMac.GPUFree {
		t.Errorf("got %v", ms)
	}
}

func TestFitContext(t *testing.T) {
	// Cheap context (hybrid MoE): 128k fits easily with 16-bit.
	f := FitContext(Model{Profile: moe(20 * gb)}, []Machine{leader, member}, 1, 16)
	if f.Err != nil || f.Suggested != 131072 || f.Bits != 16 {
		t.Errorf("hybrid MoE: %+v", f)
	}
	if f.MaxContextQ8 < f.MaxContext {
		t.Errorf("an 8-bit cache should fit at least as much: %d < %d", f.MaxContextQ8, f.MaxContext)
	}

	// Expensive context (dense) on one GPU with little RAM: 16-bit never
	// switches to 8-bit by itself; it suggests what fits with 16-bit.
	solo := []Machine{{Name: "solo", GPUFree: 16 * gb, RAMFree: 2 * gb}}
	f16 := FitContext(Model{Profile: dense(10 * gb)}, solo, 1, 16)
	f8 := FitContext(Model{Profile: dense(10 * gb)}, solo, 1, 8)
	if f16.Err != nil || f8.Err != nil {
		t.Fatal(f16.Err, f8.Err)
	}
	if f16.Suggested > f16.MaxContext || f16.Suggested%1024 != 0 || f16.Max() != f16.MaxContext {
		t.Errorf("16-bit: %+v", f16)
	}
	if f8.Suggested < f16.Suggested || f8.Max() != f8.MaxContextQ8 {
		t.Errorf("8-bit should allow at least as much: 8-bit %+v, 16-bit %+v", f8, f16)
	}
}

func TestFitContextSaysWhen8BitWouldFit(t *testing.T) {
	// A model that fits only with the 8-bit cache: 16-bit says so.
	p := dense(10 * gb)
	p.MaxContext = 4096
	for i := range p.Layers {
		p.Layers[i].KVPerToken = 52 << 10 // 3 MB per token: 1k tokens = 3 GB at 16-bit, 1.6 GB at 8-bit
	}
	tiny := []Machine{{Name: "solo", GPUFree: 14 * gb}}
	f := FitContext(Model{Profile: p}, tiny, 1, 16)
	if f.Err == nil || !strings.Contains(f.Err.Error(), "8-bit cache would fit") {
		t.Errorf("want an 8-bit hint, got %v (%+v)", f.Err, f)
	}
	if f8 := FitContext(Model{Profile: p}, tiny, 1, 8); f8.Err != nil || f8.Suggested == 0 {
		t.Errorf("8-bit should fit: %+v", f8)
	}
}

func TestUseAll(t *testing.T) {
	// A model that fits on the leader alone still uses both with UseAll.
	plan, err := Best(Model{Profile: moe(8 * gb)}, []Machine{leader, mac}, Options{Context: 8192, CacheBits: 16, UseAll: true})
	if err != nil {
		t.Fatal(err)
	}
	if plan.Machines != 2 {
		t.Errorf("want 2 machines, got %+v", plan)
	}
}

func TestSuggestDoesNotAddMachinesForContext(t *testing.T) {
	// A dense model with costly context: 128k would need a third machine
	// (or RAM); 64k fits on two GPUs. Suggest 64k.
	p := dense(18 * gb)
	for i := range p.Layers {
		p.Layers[i].KVPerToken = 3 << 10 // 180 KB/token: 128k = 22 GB, 64k = 11 GB
	}
	p.MaxContext = 262144
	f := FitContext(Model{Profile: p}, []Machine{leader, member, mac}, 1, 16)
	if f.Err != nil || f.Suggested != 65536 {
		t.Errorf("want 64k, got %dk (plan %d machines)", f.Suggested/1024, f.Plan.Machines)
	}
	// Cheap context: 128k costs nothing extra, so suggest it.
	f = FitContext(Model{Profile: moe(20 * gb)}, []Machine{leader, member}, 1, 16)
	if f.Suggested != 131072 {
		t.Errorf("cheap context: want 128k, got %dk", f.Suggested/1024)
	}
}

func TestLoopedModelStaysOnOneMachine(t *testing.T) {
	p := moe(18 * gb)
	p.LoopPasses, p.LoopStart, p.LoopEnd = 3, 10, 30
	for _, opt := range []Options{{Context: 8192, CacheBits: 16}, {Context: 8192, CacheBits: 16, UseAll: true}} {
		plan, err := Best(Model{Profile: p}, []Machine{leader, member, mac}, opt)
		if err != nil {
			t.Fatal(err)
		}
		if plan.Machines != 1 {
			t.Errorf("looped model split over %d machines (UseAll %v)", plan.Machines, opt.UseAll)
		}
	}
}

func TestWholeOnMember(t *testing.T) {
	m := Model{Profile: moe(10 * gb), Vision: gb / 2}
	machines := []Machine{leader, mac, member}
	p, err := Best(m, machines, Options{Context: 32768, CacheBits: 16, On: "member"})
	if err != nil {
		t.Fatal(err)
	}
	if !p.OnMember() || p.Parts[0].Layers != 0 || p.Parts[1].Machine != "member" || p.Parts[1].Layers != 40 || p.UsesRAM() || p.Machines != 2 {
		t.Errorf("want all 40 layers on member, got %+v", p)
	}
	// The vision model stays on the leader's GPU, which has room.
	if p.SideOnCPU || p.Parts[0].GPU < gb/2 {
		t.Errorf("vision not on the leader's GPU: %+v", p)
	}

	// Too big for that member's GPU: an error, not RAM.
	if _, err := Best(Model{Profile: moe(20 * gb)}, machines, Options{Context: 32768, CacheBits: 16, On: "member"}); err == nil || !strings.Contains(err.Error(), "doesn't fit on member") {
		t.Errorf("too big: %v", err)
	}
	if _, err := Best(m, machines, Options{Context: 32768, CacheBits: 16, On: "nobody"}); err == nil {
		t.Error("unknown member accepted")
	}
	// The context fit uses the member's GPU.
	f := FitContextOn(m, machines, 1, 16, "member")
	if f.Err != nil || !f.Plan.OnMember() {
		t.Errorf("fit on member: %+v", f)
	}
}

func TestLeaderWithoutGPU(t *testing.T) {
	noGPU := Machine{Name: "laptop", RAMFree: 24 * gb}
	m := Model{Profile: moe(10 * gb), Vision: gb / 2}
	p, err := Best(m, []Machine{noGPU, member}, Options{Context: 32768, CacheBits: 16})
	if err != nil {
		t.Fatal(err)
	}
	if !p.OnMember() || p.Parts[1].Layers != 40 || p.UsesRAM() || !p.SideOnCPU {
		t.Errorf("want everything on the member and vision on the leader's CPU, got %+v", p)
	}
	// Too big for one member: split across members, still none on the leader.
	p, err = Best(Model{Profile: moe(20 * gb)}, []Machine{noGPU, member, mac}, Options{Context: 32768, CacheBits: 16})
	if err != nil {
		t.Fatal(err)
	}
	if p.Parts[0].Layers != 0 || p.Parts[1].Layers == 0 || p.Parts[2].Layers == 0 || p.UsesRAM() {
		t.Errorf("want a split over the two members, got %+v", p)
	}
	// A dense model with no member: the leader's CPU, as before.
	p, err = Best(Model{Profile: dense(6 * gb)}, []Machine{noGPU}, Options{Context: 8192, CacheBits: 16})
	if err != nil || p.CPULayers != 60 {
		t.Errorf("CPU only: %+v, %v", p, err)
	}
}

// Qwen 4's sparse attention: an indexer key per token on attention
// layers, and working memory on every GPU that grows with the context.
// The 512k split that ran out of memory on the leader now leaves room.
func TestIndexerNeedsRoomAtLongContexts(t *testing.T) {
	plain := moe(20 * gb)
	plain.MaxContext = 1 << 20
	sparse := moe(20 * gb)
	sparse.MaxContext = 1 << 20
	sparse.Indexer = true
	for i := range sparse.Layers {
		if sparse.Layers[i].KVPerToken > 0 {
			sparse.Layers[i].IndexerPerToken = 256
		}
	}
	if sparse.ContextMemory(1<<19, 1, 16) <= plain.ContextMemory(1<<19, 1, 16) {
		t.Error("the indexer keys aren't counted")
	}
	if c := sparse.LongContextCompute(1<<17, 16); c != 0 {
		t.Errorf("128k, 16-bit: the reserve should cover it, got %d MiB", c>>20)
	}
	if c := sparse.LongContextCompute(1<<19, 16); c < 600<<20 || c > 700<<20 {
		t.Errorf("512k, 16-bit: %d MiB beyond the reserve, want ~640", c>>20)
	}
	if c := sparse.LongContextCompute(1<<20, 8); c < 3500<<20 {
		t.Errorf("1M, 8-bit: %d MiB beyond the reserve, want ~3,600", c>>20)
	}
	noRAM := leader
	noRAM.RAMFree = 0 // GPUs only, so the layer counts show the room taken
	machines := []Machine{noRAM, member, mac}
	opt := Options{Context: 1 << 19, CacheBits: 16}
	p1, err1 := Best(Model{Profile: plain}, machines, opt)
	p2, err2 := Best(Model{Profile: sparse}, machines, opt)
	if err1 != nil || err2 != nil {
		t.Fatal(err1, err2)
	}
	if p2.Parts[0].Layers >= p1.Parts[0].Layers {
		t.Errorf("the leader should take fewer layers with the indexer: %d, without %d", p2.Parts[0].Layers, p1.Parts[0].Layers)
	}
	tight := []Machine{noRAM, member}
	plain.Layers, sparse.Layers = plain.Layers[:30], sparse.Layers[:30] // ~15 GB on 2 GPUs
	if f1, f2 := FitContext(Model{Profile: plain}, tight, 1, 8), FitContext(Model{Profile: sparse}, tight, 1, 8); f2.MaxContextQ8 >= f1.MaxContextQ8 {
		t.Errorf("the indexer should lower the largest context: %d, without %d", f2.MaxContextQ8, f1.MaxContextQ8)
	}
}

// A Mac as the leader: its GPU and RAM are one pool (6.9 GB free of each,
// the same memory). Every model showed "won't fit" when the RAM left for
// the input embeddings was counted as 6.9 − 6.9 = 0.
func TestMacLeaderSharedMemory(t *testing.T) {
	mac := Machine{Name: "mac (leader)", GPUFree: 69 * gb / 10, RAMFree: 69 * gb / 10, Shared: true}
	dell := Machine{Name: "dell", GPUFree: 157 * gb / 10}
	small := dense(gb) // ~1 GB, like qwen2.5-coder:1.5b
	small.Input = gb / 5
	if f := FitContext(Model{Profile: small}, []Machine{mac, dell}, 1, 16); f.Err != nil {
		t.Errorf("1 GB model on mac + dell: %v", f.Err)
	}
	if f := FitContext(Model{Profile: small}, []Machine{mac}, 1, 16); f.Err != nil {
		t.Errorf("1 GB model on the mac alone: %v", f.Err)
	}
	// A 7 GB model with big embedding tables (Gemma 4: ~1.5 GB): the
	// leader's GPU must leave room for them, the rest goes on the dell.
	gemma := dense(7 * gb)
	gemma.Input = 3 * gb / 2
	p, err := Best(Model{Profile: gemma}, []Machine{mac, dell}, Options{Context: 32768, CacheBits: 16})
	if err != nil {
		t.Fatalf("7 GB model with 1.5 GB of embeddings on mac + dell: %v", err)
	}
	if used := p.Parts[0].GPU + p.Parts[0].RAM; used > 59*gb/10 {
		t.Errorf("the mac's pool is overcommitted: %.1f GB", float64(used)/float64(gb))
	}
	// The pool can't be used twice: 5 GB on its GPU plus 1.5 GB of
	// embeddings is more than the 5.9 GB usable.
	big := dense(5 * gb)
	big.Input = 3 * gb / 2
	if _, err := Best(Model{Profile: big}, []Machine{mac}, Options{Context: 1024, CacheBits: 16}); err == nil {
		t.Error("a Mac leader's memory was counted twice")
	}
	// A leader with a separate GPU is unchanged.
	pc := Machine{Name: "pc (leader)", GPUFree: 69 * gb / 10, RAMFree: 69 * gb / 10}
	if _, err := Best(Model{Profile: big}, []Machine{pc}, Options{Context: 1024, CacheBits: 16}); err != nil {
		t.Errorf("separate GPU and RAM: %v", err)
	}
}
