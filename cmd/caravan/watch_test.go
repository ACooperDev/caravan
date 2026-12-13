package main

import (
	"context"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ACooperDev/caravan/internal/ollama"
)

// An app loading a model onto the GPU through Ollama is pointed out once,
// with the command to keep it on the CPU; a CPU-only model isn't.
func TestWatchOllama(t *testing.T) {
	loaded := []ollama.Loaded{{Name: "qwen2.5-coder:1.5b", VRAM: 1 << 30}, {Name: "small-cpu", VRAM: 0}}
	running := func(context.Context) ([]ollama.Loaded, error) { return loaded, nil }
	var mu sync.Mutex
	var said []string
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Millisecond)
	defer cancel()
	watchOllama(ctx, 5*time.Millisecond, running, func(s string) { mu.Lock(); said = append(said, s); mu.Unlock() })
	if len(said) != 1 {
		t.Fatalf("want one note, got %d: %q", len(said), said)
	}
	for _, want := range []string{"qwen2.5-coder:1.5b in Ollama (1.0 GB", "caravan variant qwen2.5-coder:1.5b --cpu", "qwen2.5-coder:1.5b-cpu"} {
		if !strings.Contains(said[0], want) {
			t.Errorf("note lacks %q: %s", want, said[0])
		}
	}
}

func TestVariantName(t *testing.T) {
	for _, c := range []struct {
		ctx  int
		cpu  bool
		want string
	}{{131072, false, "m:1b-128k"}, {0, true, "m:1b-cpu"}, {65536, true, "m:1b-64k-cpu"}} {
		if got := variantName("m:1b", c.ctx, c.cpu); got != c.want {
			t.Errorf("%+v: %q", c, got)
		}
	}
}
