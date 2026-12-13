package ollama

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"strings"
	"time"
)

// Loaded is a model Ollama currently has in memory.
type Loaded struct {
	Name string `json:"name"`
	VRAM uint64 `json:"size_vram"` // bytes on the GPU
}

// apiBase is Ollama's API address: $OLLAMA_HOST, or the default.
func apiBase() string {
	h := os.Getenv("OLLAMA_HOST")
	if h == "" {
		return "http://127.0.0.1:11434"
	}
	if !strings.Contains(h, "://") {
		h = "http://" + h
	}
	if strings.HasSuffix(h, ":") || !strings.Contains(strings.TrimPrefix(strings.TrimPrefix(h, "http://"), "https://"), ":") {
		h = strings.TrimSuffix(h, ":") + ":11434"
	}
	return strings.TrimSuffix(h, "/")
}

var apiClient = &http.Client{Timeout: 10 * time.Second}

// Running lists the models Ollama has loaded. If Ollama isn't running, the
// list is empty.
func Running(ctx context.Context) ([]Loaded, error) {
	req, err := http.NewRequestWithContext(ctx, "GET", apiBase()+"/api/ps", nil)
	if err != nil {
		return nil, err
	}
	resp, err := apiClient.Do(req)
	if err != nil {
		return nil, nil // Ollama isn't running: nothing loaded
	}
	defer resp.Body.Close()
	var r struct {
		Models []Loaded `json:"models"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&r); err != nil {
		return nil, err
	}
	return r.Models, nil
}

// Unload asks Ollama to free a loaded model right away (keep_alive 0, as
// "ollama stop" does).
func Unload(ctx context.Context, name string) error {
	body, _ := json.Marshal(map[string]any{"model": name, "keep_alive": 0})
	req, err := http.NewRequestWithContext(ctx, "POST", apiBase()+"/api/generate", bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := apiClient.Do(req)
	if err != nil {
		return err
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("ollama: unloading %s: %s", name, resp.Status)
	}
	return nil
}

// FreeGPU unloads every model Ollama has on the GPU, so Caravan can use it,
// and waits until Ollama reports them gone. It returns the names unloaded.
func FreeGPU(ctx context.Context) ([]string, error) {
	loaded, err := Running(ctx)
	if err != nil || len(loaded) == 0 {
		return nil, err
	}
	var names []string
	for _, m := range loaded {
		if err := Unload(ctx, m.Name); err != nil {
			return names, err
		}
		names = append(names, m.Name)
	}
	deadline := time.Now().Add(30 * time.Second)
	for time.Now().Before(deadline) {
		if still, _ := Running(ctx); len(still) == 0 {
			time.Sleep(time.Second) // let the GPU memory actually be released
			return names, nil
		}
		time.Sleep(500 * time.Millisecond)
	}
	return names, fmt.Errorf("ollama still has models loaded after 30 s")
}
