package main

import (
	"context"
	"fmt"
	"time"

	"github.com/ACooperDev/caravan/internal/ollama"
)

// watchOllama says, once per model, when another app loads a model onto
// the GPU through Ollama while Caravan runs one: editor autocomplete or a
// chat app can, whenever it likes, and it competes with Caravan for this
// PC's GPU. Models Ollama runs on the CPU only don't count.
func watchOllama(ctx context.Context, every time.Duration, running func(context.Context) ([]ollama.Loaded, error), print func(string)) {
	told := map[string]bool{}
	t := time.NewTicker(every)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
		loaded, _ := running(ctx)
		for _, m := range loaded {
			if m.VRAM == 0 || told[m.Name] {
				continue
			}
			told[m.Name] = true
			print(ollamaNote(m))
		}
	}
}

func ollamaNote(m ollama.Loaded) string {
	return fmt.Sprintf("An app loaded %s in Ollama (%s on this PC's GPU), probably an editor's autocomplete or a chat app.\n"+
		"  It competes with Caravan for the GPU. To run it on the CPU instead: caravan variant %s --cpu, then point the app at %s.",
		m.Name, gb(m.VRAM), m.Name, variantName(m.Name, 0, true))
}
