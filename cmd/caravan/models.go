package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"sort"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/ACooperDev/caravan/internal/config"
	"github.com/ACooperDev/caravan/internal/gguf"
	"github.com/ACooperDev/caravan/internal/ollama"
	"github.com/ACooperDev/caravan/internal/planner"
	"github.com/ACooperDev/caravan/internal/profile"
)

// loadProfile reads an Ollama model's weights header, and applies a saved
// "caravan models --check" result.
func loadProfile(m ollama.Model) (*profile.Profile, error) {
	if m.Unusable != nil {
		return nil, m.Unusable
	}
	g, err := gguf.Open(m.Weights)
	if err != nil {
		return nil, err
	}
	p, err := profile.FromGGUF(g)
	if err != nil {
		return nil, err
	}
	if p.Supported {
		if r, ok := loadChecks().get(m); ok && !r.OK {
			p.Supported, p.LoadError = false, r.Reason
		}
	}
	return p, nil
}

func runModels(args []string) error {
	fs := flag.NewFlagSet("models", flag.ExitOnError)
	check := fs.Bool("check", false, "ask llama.cpp to load each model (CPU only, a second or two each) and remember which won't")
	fs.Parse(args)
	if *check {
		if err := checkModels(); err != nil {
			return err
		}
	}

	models, err := allModels()
	if err != nil {
		return err
	}
	var notes []string // why models are "Ollama only"
	w := tabwriter.NewWriter(os.Stdout, 0, 0, 3, ' ', 0)
	fmt.Fprintln(w, "Model\tArch\tParams\tType\tWeights\tQuant\tMax context\tSet context\tContext/token\tContext 128k\tVision\tMTP\tRuns?")
	for _, m := range models {
		p, err := loadProfile(m)
		if err != nil {
			if errors.Is(err, ollama.ErrNotGGUF) {
				fmt.Fprintf(w, "%s\t—\t—\t—\t—\t—\t—\t—\t—\t—\t—\t—\t✗ Ollama only\n", m.Name)
				notes = append(notes, m.Name+": "+err.Error())
				continue
			}
			fmt.Fprintf(w, "%s\t—\t—\t—\t%s\t—\t—\t%s\t—\t—\t—\t—\t✗ %v\n", m.Name, gb(uint64(m.Size)), setContext(m), err)
			continue
		}
		kind := "dense"
		if p.IsMoE() {
			kind = fmt.Sprintf("MoE %d/%d", p.ExpertsUsed, p.ExpertsTotal)
		}
		vision := "—"
		switch {
		case m.Vision != "":
			vision = "✓"
		case p.EmbeddedVision:
			vision = "Ollama only"
		}
		mtp := "—"
		if p.HasMTP {
			mtp = "✓"
		}
		runs := "✓"
		if !p.Supported {
			runs = "✗ " + p.ProblemLabel()
		}
		fmt.Fprintf(w, "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n", m.Name, p.Arch, p.ParamsLabel(), kind, gb(p.Weights()), p.FileType,
			tokens(p.MaxContext), setContext(m), kb(p.KVPerToken()), cost128k(p), vision, mtp, runs)
	}
	w.Flush()
	fmt.Println("\nArch: how the model is built (from its file); llama.cpp needs to know it to run the model.\n" +
		"Max context: the most the model can use. Set context: what its Modelfile sets (num_ctx).\n" +
		"Context 128k: memory for 128k of context with the 16-bit cache (about half with 8-bit).\n" +
		"k = 1024 tokens, as Ollama and llama.cpp count: num_ctx 65536 is 64k.")
	for _, n := range notes {
		fmt.Println("\n" + n)
	}
	if dir, err := ollama.Dir(); err == nil {
		fmt.Printf("\nOllama models folder: %s\n", dir)
		shown := map[string]bool{}
		for _, m := range models {
			shown[m.Name] = true
		}
		if _, errs := ollama.List(dir); len(errs) > 0 {
			for _, e := range errs {
				// Models listed above with their reason aren't repeated.
				if name, _, ok := strings.Cut(e.Error(), ": "); ok && shown[name] {
					continue
				}
				fmt.Fprintln(os.Stderr, "skipped:", e)
			}
		}
	}
	return nil
}

func kb(b uint64) string { return fmt.Sprintf("%.0f KB", float64(b)/1024) }

func statFile(path string) (int64, error) {
	st, err := os.Stat(path)
	if err != nil {
		return 0, err
	}
	return st.Size(), nil
}

// allModels lists Ollama's models plus files added with "caravan add".
// Ollama not being installed isn't an error if there are added files.
func allModels() ([]ollama.Model, error) {
	var models []ollama.Model
	dir, dirErr := ollama.Dir()
	if dirErr == nil {
		models, _ = ollama.List(dir)
	}
	state, err := config.LoadLeader()
	if err != nil {
		return nil, err
	}
	for _, f := range state.Files {
		size, _ := statFile(f.Path)
		if f.Vision != "" {
			vs, _ := statFile(f.Vision)
			size += vs
		}
		models = append(models, ollama.Model{Name: f.Name, Weights: f.Path, Vision: f.Vision, Size: size, Added: true})
	}
	// Models Ollama lists that Caravan didn't find or couldn't read (e.g.
	// MLX models on a Mac, which Ollama may keep elsewhere): listed too,
	// with the reason, so none goes missing without a word.
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	listed, _ := ollama.ListAPI(ctx)
	have := map[string]bool{}
	for _, m := range models {
		have[m.Name] = true
	}
	for _, l := range listed {
		if !have[l.Name] && !have[strings.TrimSuffix(l.Name, ":latest")] {
			models = append(models, ollama.Model{Name: l.Name, Unusable: l.Unusable()})
		}
	}
	sort.SliceStable(models, func(i, j int) bool { return models[i].Name < models[j].Name })
	if len(models) == 0 && dirErr != nil {
		return nil, dirErr
	}
	return models, nil
}

// findModel finds a model by name among allModels.
func findModel(name string) (ollama.Model, error) {
	models, err := allModels()
	if err != nil {
		return ollama.Model{}, err
	}
	for _, m := range models {
		if m.Name == name || m.Name == name+":latest" {
			return m, nil
		}
	}
	return ollama.Model{}, fmt.Errorf("model %q not found (see \"caravan models\")", name)
}

// setContext shows the context a model's Modelfile sets.
func setContext(m ollama.Model) string {
	if c := m.SetContext(); c > 0 {
		return tokens(c)
	}
	if m.Added {
		return "—"
	}
	return "Ollama default"
}

// cost128k is the context memory at 128k with the 16-bit cache, for
// models that support it.
func cost128k(p *profile.Profile) string {
	if p.MaxContext < 131072 {
		return "—"
	}
	return gb(p.ContextMemory(131072, 1, 16))
}

// planModel is what the planner needs for a model: its profile, and the
// vision and draft files that go on the leader's GPU. A model with an MTP
// head doesn't load a separate draft.
func planModel(om ollama.Model, p *profile.Profile) planner.Model {
	m := planner.Model{Profile: p, Vision: fileSize(om.Vision)}
	if !p.HasMTP && om.Draft != "" {
		m.Draft = fileSize(om.Draft)
		if g, err := gguf.Open(om.Draft); err == nil {
			m.DraftProfile, _ = profile.FromGGUF(g)
			m.DraftSharesContext = draftSpecType(g.Arch()) == "draft-mtp"
		}
	}
	return m
}

// draftSpecType is the llama.cpp speculation type a separate draft model
// needs, when llama.cpp can't work it out from the file. Gemma 4 assistants
// read the main model's hidden state and share its context cache, which
// llama.cpp runs through its MTP path; with plain drafting it aborts ("this
// graph requires a state embedding").
func draftSpecType(arch string) string {
	if arch == "gemma4-assistant" {
		return "draft-mtp"
	}
	return "" // let llama.cpp decide (it detects DFlash and MTP drafts itself)
}

// freeOllamaGPU unloads models Ollama holds on this machine's GPU, so
// Caravan sees the memory as free, and says what it did. After running a
// model, Ollama keeps it loaded for 5 minutes.
func freeOllamaGPU(ctx context.Context) {
	names, err := ollama.FreeGPU(ctx)
	if len(names) > 0 {
		fmt.Printf("Unloaded %s from Ollama to free the GPU.\n", strings.Join(names, ", "))
	}
	if err != nil {
		fmt.Printf("Warning: %v; the GPU may not be fully free.\n", err)
	}
}

// warnOllamaGPU says when Ollama holds GPU memory, without changing it.
func warnOllamaGPU(ctx context.Context) {
	loaded, _ := ollama.Running(ctx)
	for _, m := range loaded {
		fmt.Printf("Note: Ollama has %s loaded, holding GPU memory; \"caravan launch\" unloads it first.\n", m.Name)
	}
}
