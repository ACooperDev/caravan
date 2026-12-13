// Package planner decides where a model's layers go across the selected
// machines, and the largest context that fits.
//
// The rule, which matched every measurement in phase 1:
//   - use the fewest machines that hold the whole model on GPUs;
//   - if no combination does, use the fewest machines that fit, with MoE
//     experts (or, for dense models, whole layers) in the leader's RAM.
//     Never a member's RAM: over RPC it measured about 4× slower.
//
// Layers fill the GPUs in order, the leader first, then the members with
// the most free GPU memory.
//
// Whole on a member: with Options.On the whole model goes on that one
// member's GPU, and the leader only serves the API (and keeps the vision
// and draft models on its own GPU, if it has room). A leader without a
// usable GPU does the same on its own: members take all the layers.
package planner

import (
	"fmt"
	"sort"

	"github.com/ACooperDev/caravan/internal/profile"
)

// Machine is a computer the model may use. The leader comes first.
type Machine struct {
	Name    string
	GPUFree uint64 // bytes free on its GPU(s) now
	RAMFree uint64 // bytes of RAM free (only the leader's is used)
	// Shared: the GPU uses system RAM (Apple Silicon), so GPUFree and
	// RAMFree are the same memory: what the plan puts on the GPU and in RAM
	// must fit in RAMFree together.
	Shared bool
}

// Model is what's being placed.
type Model struct {
	Profile *profile.Profile
	Vision  uint64 // vision projector, on the leader's GPU
	Draft   uint64 // separate draft model, on the leader's GPU
	// DraftProfile is the draft model's profile, if it could be read: the
	// draft keeps its own context cache, on the leader's GPU too, unless it
	// shares the main model's (DraftSharesContext: Gemma 4 assistants).
	DraftProfile       *profile.Profile
	DraftSharesContext bool
}

// outputBatch is how many tokens llama.cpp scores at once (its ubatch); the
// output buffer holds a score per vocabulary entry for each of them.
const outputBatch = 512

// leaderExtra is GPU memory the leader needs beyond its layers: the vision
// and draft models, the draft's context cache, and output buffers that grow
// with the vocabulary (Gemma: 262k tokens, about 0.5 GB per model).
func leaderExtra(m Model, opt Options) uint64 {
	extra := m.Vision + m.Draft + m.Profile.VocabSize*outputBatch*4
	if d := m.DraftProfile; d != nil {
		extra += d.VocabSize * outputBatch * 4
		if !m.DraftSharesContext {
			extra += d.ContextMemory(opt.Context, opt.Seqs, opt.CacheBits)
		}
	}
	return extra
}

// Options for a plan.
type Options struct {
	Context   uint64 // tokens
	CacheBits int    // 16 (f16) or 8 (q8_0)
	Seqs      uint64 // parallel sequences (slots); 1 for a single agent
	// UseAll uses every machine, even when fewer would do.
	UseAll bool
	// skipLeader: the leader holds no layers (whole on a member).
	skipLeader bool
	// On is the name of a member to run the whole model on ("" = the
	// normal rule). It must hold everything on its GPU.
	On string
}

// Part is one machine's share of a plan.
type Part struct {
	Machine    string
	FirstLayer int
	Layers     int    // count of layers on its GPU
	GPU        uint64 // bytes used on its GPU
	RAM        uint64 // bytes in its RAM (leader only)
}

// Plan is a placement that fits.
type Plan struct {
	Parts []Part
	// ExpertsInRAM is how many layers keep their MoE experts in the leader's
	// RAM (llama.cpp --n-cpu-moe); CPULayers is how many whole layers run on
	// the leader's CPU (dense models).
	ExpertsInRAM, CPULayers int
	Machines                int // machines used
	// SideOnCPU: the leader has no GPU room for the vision model, so it
	// runs on the leader's CPU, and a separate draft model is left out.
	SideOnCPU bool
}

// OnMember reports whether the leader holds no layers: the model is all on
// members.
func (p Plan) OnMember() bool {
	return len(p.Parts) > 1 && p.Parts[0].Layers == 0 && p.CPULayers == 0
}

// UsesRAM reports whether part of the model is in the leader's RAM.
func (p Plan) UsesRAM() bool { return p.ExpertsInRAM > 0 || p.CPULayers > 0 }

// Memory kept free, so the model fits with room to spare.
var (
	// GPUReserve is per GPU: CUDA or Metal context and compute buffers.
	GPUReserve = uint64(1 << 30)
	// RAMReserve is leader RAM left for the OS and llama-server. Weights
	// are memory-mapped from the file, so little more is needed.
	RAMReserve = uint64(1 << 30)
)

// Best returns the plan the rule picks, or an error saying what's short.
func Best(m Model, machines []Machine, opt Options) (Plan, error) {
	if len(machines) == 0 {
		return Plan{}, fmt.Errorf("no machines")
	}
	if opt.Seqs == 0 {
		opt.Seqs = 1
	}
	// Working memory that grows with the context (Qwen 4's indexer) is
	// needed on every GPU, on top of the fixed reserve.
	if extra := m.Profile.LongContextCompute(opt.Context, opt.CacheBits); extra > 0 {
		machines = append([]Machine(nil), machines...)
		for i := range machines {
			machines[i].GPUFree -= min(machines[i].GPUFree, extra)
		}
	}
	// llama.cpp gives a looped model's repeated passes their own layer
	// slots after all the real layers, so a layer split across machines
	// would leave weights and passes on different machines: one machine only.
	if opt.On != "" {
		return onMember(m, machines, opt)
	}
	if m.Profile.IsLooped() {
		// One machine's GPU: the leader's, or a single member's when the
		// leader has none.
		if usableGPU(machines[0]) > 0 {
			machines = machines[:1]
		} else {
			machines = machines[:min(2, len(machines))]
		}
		opt.UseAll = false
	}
	var first *Plan // fewest machines that fit at all
	start := 1
	if opt.UseAll {
		start = len(machines)
	}
	for n := start; n <= len(machines); n++ {
		p, ok := place(m, machines[:n], opt)
		if !ok {
			continue
		}
		if !p.UsesRAM() {
			return p, nil // fewest machines with everything on GPUs
		}
		if first == nil {
			first = &p
		}
	}
	if first != nil {
		return *first, nil
	}
	need := m.Profile.Weights() + leaderExtra(m, opt) + m.Profile.ContextMemory(opt.Context, opt.Seqs, opt.CacheBits)
	var have uint64
	for i, mc := range machines {
		switch {
		case i == 0 && mc.Shared:
			have += max(usableGPU(mc), usableRAM(mc)) // one pool
		case i == 0:
			have += usableGPU(mc) + usableRAM(mc)
		default:
			have += usableGPU(mc)
		}
	}
	return Plan{}, fmt.Errorf("needs about %.1f GB; the selected machines have about %.1f GB usable", gib(need), gib(have))
}

// onMember places the whole model on the member named opt.On.
func onMember(m Model, machines []Machine, opt Options) (Plan, error) {
	var member *Machine
	for i := 1; i < len(machines); i++ {
		if machines[i].Name == opt.On {
			member = &machines[i]
		}
	}
	if member == nil {
		return Plan{}, fmt.Errorf("%s isn't one of the selected members that answered", opt.On)
	}
	opt.skipLeader = true
	p, ok := fill(m, []Machine{machines[0], *member}, opt, 0, m.Profile.IsMoE())
	if !ok || p.Parts[1].Layers == 0 {
		need := m.Profile.Weights() - m.Profile.Input + m.Profile.ContextMemory(opt.Context, opt.Seqs, opt.CacheBits)
		return Plan{}, fmt.Errorf("doesn't fit on %s's GPU: needs about %.1f GB, it has about %.1f GB usable", opt.On, gib(need), gib(usableGPU(*member)))
	}
	p.Machines = 2
	return p, nil
}

// gpuCaps is how much each GPU may take. Normally that's all its usable
// memory, filled in order. With UseAll, when everything fits on the GPUs,
// each takes a share in proportion to its usable memory, so every machine
// gets layers.
func gpuCaps(m Model, machines []Machine, opt Options) []uint64 {
	caps := make([]uint64, len(machines))
	var total uint64
	for i, mc := range machines {
		caps[i] = usableGPU(mc)
		if i == 0 && mc.Shared {
			// A Mac leader's GPU and RAM are one pool: keep room for the
			// input embeddings, which always go in the leader's RAM.
			room := usableRAM(mc) - min(usableRAM(mc), m.Profile.Input)
			caps[i] = min(caps[i], room)
		}
		total += caps[i]
	}
	if !opt.UseAll || len(machines) < 2 || total == 0 {
		return caps
	}
	need := leaderExtra(m, opt) + m.Profile.Output
	for _, l := range m.Profile.Layers {
		need += l.Weights + l.Experts + profile.LayerContext(l, opt.Context, opt.Seqs, opt.CacheBits)
	}
	if need >= total {
		return caps // it overflows anyway: fill in order, the rest in RAM
	}
	for i := range caps {
		share := uint64(float64(caps[i]) * float64(need) / float64(total)) // bytes × bytes overflows uint64
		caps[i] = min(caps[i], share+share/20+(256<<20))                   // 5% + 256 MB slack for whole layers
	}
	return caps
}

func usableGPU(mc Machine) uint64 {
	if mc.GPUFree <= GPUReserve {
		return 0
	}
	return (mc.GPUFree - GPUReserve) * 95 / 100
}

func usableRAM(mc Machine) uint64 {
	if mc.RAMFree <= RAMReserve {
		return 0
	}
	return mc.RAMFree - RAMReserve
}

// place tries to fit the model on exactly these machines, keeping as little
// as possible in the leader's RAM.
func place(m Model, machines []Machine, opt Options) (Plan, bool) {
	p := m.Profile
	n := len(p.Layers)
	moe := p.IsMoE()
	noLeaderGPU := usableGPU(machines[0]) == 0 && len(machines) > 1
	maxInRAM := n
	if noLeaderGPU {
		// Layers on members with their experts in the leader's RAM would
		// cross the network twice per layer: all on the members' GPUs.
		maxInRAM = 0
	}
	for inRAM := 0; inRAM <= maxInRAM; inRAM++ {
		plan, ok := fill(m, machines, opt, inRAM, moe)
		if ok {
			plan.Machines = len(machines)
			// Every machine must hold at least one layer, or it's
			// pointless; a leader without a GPU needn't.
			for i, part := range plan.Parts {
				if part.Layers == 0 && len(machines) > 1 && !(i == 0 && noLeaderGPU) {
					return Plan{}, false
				}
			}
			return plan, true
		}
	}
	return Plan{}, false
}

// fill puts layers on GPUs in order. The first inRAM layers keep their
// experts (MoE) or the whole layer (dense) in the leader's RAM.
func fill(m Model, machines []Machine, opt Options, inRAM int, moe bool) (Plan, bool) {
	p := m.Profile
	caps := gpuCaps(m, machines, opt)
	plan := Plan{}
	if moe {
		plan.ExpertsInRAM = inRAM
	} else {
		plan.CPULayers = inRAM
	}
	parts := make([]Part, len(machines))
	for i, mc := range machines {
		parts[i].Machine = mc.Name
	}
	// The leader always holds the input embeddings in RAM, and the vision
	// and draft models on its GPU.
	parts[0].RAM = p.Input
	parts[0].GPU = leaderExtra(m, opt)
	var lastExtra uint64 // added to the GPU that holds the last layer
	if opt.skipLeader || usableGPU(machines[0]) == 0 && len(machines) > 1 {
		// No layers on the leader. The output buffers go with the last
		// layer; the vision and draft models stay on the leader's GPU if
		// it has room, else the vision model runs on its CPU and the
		// draft is left out.
		caps[0] = 0
		buffers := p.VocabSize * outputBatch * 4
		lastExtra = buffers
		side := parts[0].GPU - buffers
		if usableGPU(machines[0]) >= side {
			parts[0].GPU = side
		} else {
			parts[0].GPU = 0
			parts[0].RAM += m.Vision
			plan.SideOnCPU = true
		}
	}

	dev := 0
	for i, l := range p.Layers {
		gpuPart := l.Weights + l.Experts + profile.LayerContext(l, opt.Context, opt.Seqs, opt.CacheBits)
		if i < inRAM {
			if moe {
				parts[0].RAM += l.Experts
				gpuPart -= l.Experts
			} else {
				parts[0].RAM += gpuPart
				continue // whole layer on the CPU
			}
		}
		if i == len(p.Layers)-1 {
			gpuPart += p.Output + lastExtra
		}
		for dev < len(machines) && parts[dev].GPU+gpuPart > caps[dev] {
			dev++
		}
		if dev == len(machines) {
			return Plan{}, false
		}
		if parts[dev].Layers == 0 {
			parts[dev].FirstLayer = i
		}
		parts[dev].Layers++
		parts[dev].GPU += gpuPart
	}
	ram := usableRAM(machines[0])
	if machines[0].Shared {
		// One pool: what's on the GPU isn't free for RAM.
		ram -= min(ram, parts[0].GPU)
	}
	if parts[0].RAM > ram {
		return Plan{}, false
	}
	plan.Parts = parts
	return plan, true
}

// Fit is the context report for a model on some machines, for one cache
// type.
type Fit struct {
	Bits int // the context cache: 16 (default) or 8
	// Largest context that fits with each cache type (0 = doesn't fit).
	// Only Bits is used; the other is a hint ("8-bit would fit 512k").
	MaxContext   uint64 // 16-bit
	MaxContextQ8 uint64 // 8-bit
	Suggested    uint64 // for agent work: 128k if it fits, else 64k, else the max
	Plan         Plan   // plan at the suggested context
	Err          error  // why it doesn't fit at all
}

// Max is the largest context with the chosen cache.
func (f Fit) Max() uint64 {
	if f.Bits == 8 {
		return f.MaxContextQ8
	}
	return f.MaxContext
}

// FitContext finds the largest contexts that fit, and a suggested one with
// the given cache type (16 or 8; 0 means 16).
func FitContext(m Model, machines []Machine, seqs uint64, bits int) Fit {
	return FitContextOn(m, machines, seqs, bits, "")
}

// FitContextOn is FitContext with the whole model on the member named on
// ("" = the normal rule).
func FitContextOn(m Model, machines []Machine, seqs uint64, bits int, on string) Fit {
	if bits != 8 {
		bits = 16
	}
	limit := m.Profile.MaxContext
	if limit == 0 {
		limit = 32768
	}
	maxFor := func(bits int) uint64 {
		fits := func(ctx uint64) bool {
			_, err := Best(m, machines, Options{Context: ctx, CacheBits: bits, Seqs: seqs, On: on})
			return err == nil
		}
		// Contexts are multiples of 1024 tokens.
		if !fits(1024) {
			return 0
		}
		lo, hi := uint64(1), limit/1024
		for lo < hi {
			mid := (lo + hi + 1) / 2
			if fits(mid * 1024) {
				lo = mid
			} else {
				hi = mid - 1
			}
		}
		return lo * 1024
	}
	f := Fit{Bits: bits, MaxContext: maxFor(16), MaxContextQ8: maxFor(8)}
	max := f.Max()
	if max == 0 {
		_, f.Err = Best(m, machines, Options{Context: 1024, CacheBits: bits, Seqs: seqs, On: on})
		if f.Err != nil && bits == 16 && f.MaxContextQ8 > 0 {
			f.Err = fmt.Errorf("doesn't fit with the 16-bit cache (the 8-bit cache would fit %dk)", f.MaxContextQ8/1024)
		}
		return f
	}
	// Suggest 128k for agent work, unless it costs more than 64k would: an
	// extra machine, or weights moved to RAM. Context isn't worth that.
	f.Suggested = max
	plan := func(ctx uint64) (Plan, bool) {
		p, err := Best(m, machines, Options{Context: ctx, CacheBits: bits, Seqs: seqs, On: on})
		return p, err == nil
	}
	p128, ok128 := plan(131072)
	p64, ok64 := plan(65536)
	ok128 = ok128 && 131072 <= limit && max >= 131072
	ok64 = ok64 && 65536 <= limit && max >= 65536
	switch {
	case ok128 && ok64 && costsMore(p128, p64):
		f.Suggested = 65536
	case ok128:
		f.Suggested = 131072
	case ok64:
		f.Suggested = 65536
	}
	f.Plan, f.Err = Best(m, machines, Options{Context: f.Suggested, CacheBits: bits, Seqs: seqs, On: on})
	return f
}

// costsMore reports whether plan a (a bigger context) is meaningfully worse
// than b: it puts weights in RAM where b keeps everything on GPUs, or, both
// on GPUs, it needs more machines. When both already use RAM, a little more
// RAM costs little (measured: 128k was ~5% slower than 32k), so it isn't.
func costsMore(a, b Plan) bool {
	if a.UsesRAM() != b.UsesRAM() {
		return a.UsesRAM()
	}
	if !a.UsesRAM() {
		return a.Machines > b.Machines
	}
	return false
}

// ChooseContext picks the context a launch uses, for the fit's cache type:
// want (--context) if given, else the Modelfile's set context if it fits,
// else the suggested one. The note says why; an error says what doesn't fit
// and whether the 8-bit cache would.
func ChooseContext(fit Fit, set, want uint64) (uint64, string, error) {
	k := func(n uint64) string { return fmt.Sprintf("%dk", n/1024) }
	hint := func(ctx uint64) string {
		if fit.Bits == 16 && ctx <= fit.MaxContextQ8 {
			return " (it fits with --cache 8)"
		}
		return ""
	}
	if want > 0 {
		if want <= fit.Max() {
			return want, "--context", nil
		}
		return 0, "", fmt.Errorf("a %s context doesn't fit with the %d-bit cache; the largest is %s%s",
			k(want), fit.Bits, k(fit.Max()), hint(want))
	}
	if set > 0 {
		if set <= fit.Max() {
			return set, "set in the Modelfile", nil
		}
		return fit.Suggested, fmt.Sprintf("the Modelfile's %s doesn't fit with the %d-bit cache%s, so the suggested context",
			k(set), fit.Bits, hint(set)), nil
	}
	return fit.Suggested, "suggested for these machines", nil
}

// SortMembers puts the members with the most free GPU memory first, so
// plans need as few machines as possible. The leader stays first.
func SortMembers(machines []Machine) {
	if len(machines) < 3 {
		return
	}
	rest := machines[1:]
	sort.SliceStable(rest, func(i, j int) bool { return rest[i].GPUFree > rest[j].GPUFree })
}

func gib(b uint64) float64 { return float64(b) / (1 << 30) }
