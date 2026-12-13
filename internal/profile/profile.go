// Package profile works out a model's memory needs from its GGUF header:
// the weights of each layer (experts separately), and how much memory the
// context takes per token.
package profile

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"

	"github.com/ACooperDev/caravan/internal/gguf"
	"github.com/ACooperDev/caravan/internal/llamacpp"
)

// Layer is one repeating block of the model.
type Layer struct {
	Weights uint64 // bytes, excluding MoE experts
	Experts uint64 // bytes of MoE expert weights (0 for dense layers)
	// Context memory: KVPerToken bytes for every token of context (f16), or
	// for at most Window tokens on a sliding-window layer.
	KVPerToken uint64
	// IndexerPerToken is a sparse-attention layer's indexer key per token
	// (Qwen 4), kept at 16 bits even with the 8-bit cache.
	IndexerPerToken uint64
	Window          uint64 // 0 = full attention (grows with the context)
	// State is the fixed memory of a linear-attention (recurrent) layer,
	// per sequence; such layers have no per-token memory.
	State uint64
	MTP   bool // a multi-token-prediction head, used only for drafting
}

// Profile is a model's memory and speed-relevant shape.
type Profile struct {
	Arch string
	// Supported: the pinned llama.cpp can load the file. It can't when it
	// doesn't know the architecture, or when the file is Ollama's own
	// conversion (OllamaFormat). Problem says which.
	Supported    bool
	OllamaFormat bool
	// Params is the number of parameters (counted from the tensor shapes;
	// Ollama's files don't store it). ActiveParams is how many are used per
	// token: for MoE models, only the experts picked.
	Params       uint64
	ActiveParams uint64
	FileType     string
	MaxContext   uint64
	VocabSize    uint64

	Layers []Layer
	// Input is the embedding tables (input, and per-layer or n-gram ones).
	// llama.cpp keeps them in the leader's RAM; only a few rows are read
	// per token.
	Input uint64
	// Output is the final norm and output projection, placed with the last
	// layer.
	Output uint64

	// MoE: experts used per token out of the total.
	ExpertsUsed, ExpertsTotal uint64

	HasMTP bool
	// Indexer: sparse attention whose indexer scores every cached token
	// (Qwen 4), so its working memory grows with the context.
	Indexer bool
	// LoopPasses is how many times a looped model runs its middle layers
	// [LoopStart, LoopEnd) per token (0 = not looped). llama.cpp gives each
	// pass its own context cache ("slots"), and can't split such a model
	// across devices layer by layer.
	LoopPasses, LoopStart, LoopEnd uint64
	// EmbeddedVision means the vision part is inside the weights file
	// (Ollama's own format), which llama.cpp can't use: text only.
	EmbeddedVision bool
	// Missing is a tensor llama.cpp needs that the file lacks.
	Missing string
	// LoadError is llama.cpp's reason, when "caravan models --check" found
	// it can't load the model (set by the caller from the saved results).
	LoadError string
	// Thinking: the built-in chat template takes enable_thinking, so a
	// client can turn thinking on and off (Qwen 3.5+, Gemma 4).
	Thinking bool
	// Efforts: the reasoning_effort levels the chat template accepts,
	// besides off (Qwen 4: xhigh, high, low); none if it takes none.
	Efforts []string
}

// effortRe finds the levels a chat template checks reasoning_effort
// against, as Qwen 4's does: reasoning_effort not in ('xhigh', 'high', …).
var effortRe = regexp.MustCompile(`reasoning_effort not in \(([^)]*)\)`)

// templateEfforts lists the reasoning_effort levels a chat template
// accepts, other than off.
func templateEfforts(tmpl string) []string {
	m := effortRe.FindStringSubmatch(tmpl)
	if m == nil {
		return nil
	}
	var out []string
	for _, v := range strings.Split(m[1], ",") {
		v = strings.Trim(strings.TrimSpace(v), `'"`)
		if v != "" && v != "off" {
			out = append(out, v)
		}
	}
	return out
}

var blkRe = regexp.MustCompile(`^blk\.(\d+)\.`)

// FromGGUF builds a profile from a parsed header.
func FromGGUF(g *gguf.File) (*Profile, error) {
	arch := g.Arch()
	if arch == "" {
		return nil, fmt.Errorf("no general.architecture in the file")
	}
	p := &Profile{Arch: arch, Supported: llamacpp.SupportsArch(arch)}
	if ft, ok := g.Uint("general.file_type"); ok {
		p.FileType = fileTypeName(ft)
	}
	p.MaxContext, _ = g.ArchUint("context_length")
	if n, ok := g.ArchUint("vocab_size"); ok {
		p.VocabSize = n
	} else if n, ok := g.Uint("tokenizer.ggml.tokens.len"); ok {
		p.VocabSize = n
	}
	p.ExpertsTotal, _ = g.ArchUint("expert_count")
	p.Thinking = strings.Contains(g.Str("tokenizer.chat_template"), "enable_thinking")
	if p.Thinking {
		p.Efforts = templateEfforts(g.Str("tokenizer.chat_template"))
	}
	p.ExpertsUsed, _ = g.ArchUint("expert_used_count")

	blocks, _ := g.ArchUint("block_count")
	nextn, _ := g.ArchUint("nextn_predict_layers")
	if blocks == 0 || blocks > 10000 {
		return nil, fmt.Errorf("unexpected block_count %d", blocks)
	}
	p.Layers = make([]Layer, blocks)
	p.HasMTP = nextn > 0
	for i := uint64(0); i < nextn && i < blocks; i++ {
		p.Layers[blocks-1-i].MTP = true
	}

	// Parameters, counted from the tensor shapes. The MTP head is left out:
	// it's a drafting aid, not part of the model's size.
	var expertParams uint64
	for _, t := range g.Tensors {
		n := uint64(1)
		for _, d := range t.Dims {
			n *= d
		}
		if m := blkRe.FindStringSubmatch(t.Name); m != nil {
			if i, _ := strconv.Atoi(m[1]); i < len(p.Layers) && p.Layers[i].MTP {
				n = 0
			}
		}
		p.Params += n
		if strings.Contains(t.Name, "_exps") {
			expertParams += n
		}
		if m := blkRe.FindStringSubmatch(t.Name); m != nil {
			i, _ := strconv.Atoi(m[1])
			if i >= len(p.Layers) {
				continue
			}
			if strings.Contains(t.Name, "_exps") {
				p.Layers[i].Experts += t.Size
			} else {
				p.Layers[i].Weights += t.Size
			}
			continue
		}
		switch {
		case strings.HasPrefix(t.Name, "v.") || strings.HasPrefix(t.Name, "mm."):
			p.EmbeddedVision = true
			p.Output += t.Size // loaded with the model even though unused
		case isLookup(t.Name):
			p.Input += t.Size
		default: // output, output_norm and other global tensors
			p.Output += t.Size
		}
	}

	// Active parameters per token: everything except the experts not
	// picked and the input embedding table (a lookup of one row per token).
	// This is how Qwen counts "A3B"; Google's "A4B" for Gemma 4 26B also
	// counts its 0.74B embedding table.
	p.ActiveParams = p.Params - expertParams - inputParams(g)
	if p.ExpertsTotal > 0 {
		p.ActiveParams += expertParams * p.ExpertsUsed / p.ExpertsTotal
	}
	// Looped models (e.g. Inkling 2) run some layers several times per
	// token: those count once per pass, as their makers count "active".
	if count, ok := g.ArchUint("loop.count"); ok && count > 1 {
		start, _ := g.ArchUint("loop.start")
		end, _ := g.ArchUint("loop.end")
		var looped uint64
		for _, t := range g.Tensors {
			m := blkRe.FindStringSubmatch(t.Name)
			if m == nil {
				continue
			}
			i, _ := strconv.ParseUint(m[1], 10, 64)
			if i < start || i >= end {
				continue
			}
			n := uint64(1)
			for _, d := range t.Dims {
				n *= d
			}
			if strings.Contains(t.Name, "_exps") && p.ExpertsTotal > 0 {
				n = n * p.ExpertsUsed / p.ExpertsTotal
			}
			looped += n
		}
		p.ActiveParams += looped * (count - 1)
		p.LoopPasses, p.LoopStart, p.LoopEnd = count, start, end
	}

	contextMemory(g, p)
	if p.Supported {
		have := map[string]bool{}
		for _, t := range g.Tensors {
			have[t.Name] = true
		}
		for _, name := range llamacpp.RequiredTensors[arch] {
			if !have[name] {
				p.Supported, p.OllamaFormat, p.Missing = false, true, name
				break
			}
		}
	}
	return p, nil
}

// isLookup reports whether a tensor is an embedding table: a lookup that
// reads only a few rows per token, which llama.cpp keeps in RAM. That's the
// input embeddings, and per-layer or n-gram embedding tables (Gemma 3n,
// Qwen3.8-Flash-Next's 35 GB n-gram table).
func isLookup(name string) bool {
	return strings.HasPrefix(name, "token_embd") || strings.HasPrefix(name, "per_layer_token_embd")
}

func inputParams(g *gguf.File) uint64 {
	var n uint64
	for _, t := range g.Tensors {
		if isLookup(t.Name) {
			e := uint64(1)
			for _, d := range t.Dims {
				e *= d
			}
			n += e
		}
	}
	return n
}

// contextMemory fills in each layer's KV cache per token, sliding window
// and recurrent state.
func contextMemory(g *gguf.File, p *Profile) {
	n := len(p.Layers)
	kvHeads, ok := g.Uints(p.Arch+".attention.head_count_kv", n)
	if !ok {
		kvHeads, _ = g.Uints(p.Arch+".attention.head_count", n)
	}
	heads, _ := g.ArchUint("attention.head_count")
	embd, _ := g.ArchUint("embedding_length")
	headDim := uint64(0)
	if heads > 0 {
		headDim = embd / heads
	}
	keyLen, ok1 := g.ArchUint("attention.key_length")
	valLen, ok2 := g.ArchUint("attention.value_length")
	if !ok1 {
		keyLen = headDim
	}
	if !ok2 {
		valLen = headDim
	}
	keySWA, ok := g.ArchUint("attention.key_length_swa")
	if !ok {
		keySWA = keyLen
	}
	valSWA, ok := g.ArchUint("attention.value_length_swa")
	if !ok {
		valSWA = valLen
	}
	// Sparse attention (Qwen 4): an indexer key per token on each
	// attention layer.
	indexerKey, hasIndexer := g.ArchUint("attention.indexer.key_length")
	p.Indexer = hasIndexer && indexerKey > 0
	window, _ := g.ArchUint("attention.sliding_window")
	pattern, hasPattern := g.Bools(p.Arch+".attention.sliding_window_pattern", n)

	// Hybrid models (Qwen3-Next, Qwen3.5) have attention only every
	// full_attention_interval layers; the rest are linear attention.
	interval, hasInterval := g.ArchUint("full_attention_interval")
	state := recurrentState(g)

	for i := range p.Layers {
		l := &p.Layers[i]
		heads := uint64(0)
		if i < len(kvHeads) {
			heads = kvHeads[i]
		}
		recurrent := heads == 0
		if hasInterval && interval > 0 && !l.MTP {
			recurrent = (uint64(i)+1)%interval != 0
		}
		if recurrent && state > 0 {
			l.State = state
			continue
		}
		if heads == 0 {
			continue
		}
		if hasPattern && i < len(pattern) && pattern[i] && window > 0 {
			l.KVPerToken = heads * (keySWA + valSWA) * 2 // f16
			l.Window = window
		} else {
			l.KVPerToken = heads * (keyLen + valLen) * 2
			l.IndexerPerToken = indexerKey * 2
		}
	}
	// Looped layers keep a context cache per pass.
	for i := range p.Layers {
		if n := p.passes(i); n > 1 {
			p.Layers[i].KVPerToken *= n
			p.Layers[i].State *= n
		}
	}
}

// recurrentState is the fixed memory of one linear-attention layer for one
// sequence: the SSM state plus the convolution state, in f32.
func recurrentState(g *gguf.File) uint64 {
	inner, ok := g.ArchUint("ssm.inner_size")
	if !ok {
		return 0
	}
	stateSize, _ := g.ArchUint("ssm.state_size")
	kernel, _ := g.ArchUint("ssm.conv_kernel")
	groups, _ := g.ArchUint("ssm.group_count")
	ssm := inner * stateSize * 4
	conv := uint64(0)
	if kernel > 1 {
		conv = (kernel - 1) * (inner + 2*groups*stateSize) * 4
	}
	return ssm + conv
}

// Weights is the total size of all weights.
func (p *Profile) Weights() uint64 {
	t := p.Input + p.Output
	for _, l := range p.Layers {
		t += l.Weights + l.Experts
	}
	return t
}

// Experts is the total size of MoE expert weights.
func (p *Profile) Experts() uint64 {
	var t uint64
	for _, l := range p.Layers {
		t += l.Experts
	}
	return t
}

// KVPerToken is the context memory per token for full-attention layers
// (bytes, f16 cache).
func (p *Profile) KVPerToken() uint64 {
	var t uint64
	for _, l := range p.Layers {
		if l.Window == 0 {
			t += l.KVPerToken + l.IndexerPerToken
		}
	}
	return t
}

// ContextMemory is the context memory for ctx tokens with nSeq parallel
// sequences sharing the cache. cacheBits is 16 (f16) or 8 (q8_0).
func (p *Profile) ContextMemory(ctx, nSeq uint64, cacheBits int) uint64 {
	var t uint64
	for _, l := range p.Layers {
		t += LayerContext(l, ctx, nSeq, cacheBits)
	}
	return t
}

// IsLooped reports whether the model runs some layers several times per
// token (Inkling 2).
func (p *Profile) IsLooped() bool { return p.LoopPasses > 1 }

// passes is how many times layer i runs per token.
func (p *Profile) passes(i int) uint64 {
	if p.IsLooped() && uint64(i) >= p.LoopStart && uint64(i) < p.LoopEnd {
		return p.LoopPasses
	}
	return 1
}

// LayerContext is one layer's context memory.
func LayerContext(l Layer, ctx, nSeq uint64, cacheBits int) uint64 {
	if l.State > 0 {
		return l.State * nSeq
	}
	tokens := ctx
	if l.Window > 0 {
		tokens = min(ctx, l.Window*nSeq)
	}
	kv := l.KVPerToken * tokens
	if cacheBits == 8 {
		kv = kv * 34 / 64 // q8_0: 34 bytes per 32 values, against 64 for f16
	}
	return kv + l.IndexerPerToken*tokens
}

// LongContextCompute is GPU working memory a model needs on each GPU
// beyond what the planner's fixed reserve covers: for sparse attention
// with an indexer (Qwen 4), which scores every cached token for each
// batch of prompt tokens, so it grows with the context. Measured with
// llama-fit-params (b13017, Qwen 4): 246 MiB + 1,828 bytes per token with
// the 16-bit cache, 186 MiB + 3,944 bytes with the 8-bit cache (1,160 MiB
// at 512k; 4,130 MiB at 1M with 8 bits); the reserve covers ~520 MiB.
func (p *Profile) LongContextCompute(ctx uint64, cacheBits int) uint64 {
	if !p.Indexer {
		return 0
	}
	need := 246<<20 + 1828*ctx
	if cacheBits == 8 {
		need = 186<<20 + 3944*ctx
	}
	const covered = 520 << 20
	if need <= covered {
		return 0
	}
	return need - covered
}

// IsMoE reports whether the model has mixture-of-experts layers.
func (p *Profile) IsMoE() bool { return p.Experts() > 0 && p.ExpertsTotal > 0 }

// fileTypeName names llama.cpp's general.file_type values.
func fileTypeName(ft uint64) string {
	names := map[uint64]string{
		0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
		10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M",
		16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S",
		22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M",
		28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0",
		37: "TQ2_0", 38: "MXFP4",
	}
	if n, ok := names[ft]; ok {
		return n
	}
	return fmt.Sprintf("type %d", ft)
}

// ParamsLabel writes the size in parameters: "35B, 3B active" for MoE,
// "12B" for dense.
func (p *Profile) ParamsLabel() string {
	b := func(n uint64) string {
		if n < 1e9 {
			return strconv.FormatUint((n+500_000)/1_000_000, 10) + "M"
		}
		v := float64(n) / 1e9
		if v < 10 {
			return strconv.FormatFloat(v, 'f', 1, 64) + "B"
		}
		return strconv.FormatFloat(v, 'f', 0, 64) + "B"
	}
	if p.Params == 0 {
		return "—"
	}
	if p.IsMoE() {
		return b(p.Params) + ", " + b(p.ActiveParams) + " active"
	}
	return b(p.Params)
}

// Problem says why the pinned llama.cpp can't load the model ("" if it can).
func (p *Profile) Problem() string {
	switch {
	case p.Supported:
		return ""
	case p.LoadError != "" && TooNew(p.LoadError):
		return fmt.Sprintf("it's newer than llama.cpp %s (%s); a newer Caravan, with a newer llama.cpp, may run it", llamacpp.Version, p.LoadError)
	case p.LoadError != "":
		return "llama.cpp couldn't load it (" + p.LoadError + "). If it came from Ollama, try the model's GGUF from Hugging Face with \"caravan add\""
	case p.OllamaFormat:
		return fmt.Sprintf("this copy is Ollama's own conversion, which llama.cpp can't read (no %s). "+
			"Ollama can still run it on one machine; for Caravan, get the model as a GGUF file (e.g. from Hugging Face) and use \"caravan add\"", p.Missing)
	}
	return fmt.Sprintf("llama.cpp %s doesn't know the %q architecture yet; a newer Caravan, with a newer llama.cpp, may run it", llamacpp.Version, p.Arch)
}

// TooNew reports whether a llama.cpp load error means the model needs a
// newer llama.cpp: something in the file it doesn't know yet, such as a
// tokenizer ("unknown pre-tokenizer type: 'qwen4'") or an architecture.
func TooNew(loadError string) bool {
	e := strings.ToLower(loadError)
	for _, s := range []string{"unknown pre-tokenizer", "unknown model architecture", "unknown architecture", "unknown tokenizer"} {
		if strings.Contains(e, s) {
			return true
		}
	}
	return false
}

// ProblemLabel is Problem in a few words, for tables.
func (p *Profile) ProblemLabel() string {
	switch {
	case p.Supported:
		return ""
	case p.LoadError != "" && TooNew(p.LoadError):
		return "not supported"
	case p.LoadError != "":
		return "won't load"
	case p.OllamaFormat:
		return "Ollama only"
	}
	return "not supported"
}
