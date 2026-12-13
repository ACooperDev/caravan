package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"time"

	"github.com/ACooperDev/caravan/internal/llamacpp"
	"github.com/ACooperDev/caravan/internal/ollama"
)

// checkResult is what llama.cpp said about loading a model.
type checkResult struct {
	OK     bool   `json:"ok"`
	Reason string `json:"reason,omitempty"`
}

// checks are saved "caravan models --check" results, keyed by the model's
// files (path, size, date) and the llama.cpp version, so a changed file or
// a new llama.cpp is checked again.
type checks map[string]checkResult

func checksPath() (string, error) {
	base, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(base, "caravan", "checks.json"), nil
}

func loadChecks() checks {
	c := checks{}
	if p, err := checksPath(); err == nil {
		if b, err := os.ReadFile(p); err == nil {
			json.Unmarshal(b, &c)
		}
	}
	return c
}

func (c checks) save() error {
	p, err := checksPath()
	if err != nil {
		return err
	}
	os.MkdirAll(filepath.Dir(p), 0o755)
	b, _ := json.MarshalIndent(c, "", "  ")
	return os.WriteFile(p, b, 0o644)
}

func checkKey(m ollama.Model) string {
	key := llamacpp.Commit
	for _, f := range []string{m.Weights, m.Vision} {
		if f == "" {
			continue
		}
		st, err := os.Stat(f)
		if err != nil {
			return ""
		}
		key += fmt.Sprintf("|%s|%d|%d", f, st.Size(), st.ModTime().Unix())
	}
	return key
}

func (c checks) get(m ollama.Model) (checkResult, bool) {
	k := checkKey(m)
	if k == "" {
		return checkResult{}, false
	}
	r, ok := c[k]
	return r, ok
}

// checkModels asks llama.cpp to load every model whose file looks fine,
// and saves the results.
func checkModels() error {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	in, err := llamaInstall(ctx, false)
	if err != nil {
		return fmt.Errorf("%v (run \"caravan llama install\" first)", err)
	}
	models, err := allModels()
	if err != nil {
		return err
	}
	c := loadChecks()
	fmt.Println("Asking llama.cpp to load each model (CPU only, no GPU memory used)…")
	for _, m := range models {
		p, err := loadProfile(m)
		if err != nil || (!p.Supported && p.LoadError == "") {
			continue // can't read it, or already known not to run
		}
		start := time.Now()
		ok, reason, err := llamacpp.CheckLoad(ctx, in, m.Weights, m.Vision)
		if ctx.Err() != nil {
			break
		}
		switch {
		case err != nil:
			fmt.Printf("  %-36s ? %v\n", m.Name, err)
			continue
		case ok:
			fmt.Printf("  %-36s ✓ loads (%.1f s)\n", m.Name, time.Since(start).Seconds())
		default:
			fmt.Printf("  %-36s ✗ %s\n", m.Name, reason)
		}
		c[checkKey(m)] = checkResult{OK: ok, Reason: reason}
	}
	fmt.Println()
	return c.save()
}
