package ollama

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
)

// ErrNotGGUF: Ollama has the model in a format llama.cpp can't read, e.g.
// Apple's MLX (often what Ollama downloads on Apple Silicon). Such a model
// runs only in Ollama.
var ErrNotGGUF = errors.New("Ollama only: not a GGUF model")

// Listed is a model as Ollama's API lists it.
type Listed struct {
	Name   string
	Format string // e.g. gguf; others (MLX) llama.cpp can't read
	Quant  string // e.g. Q4_K_M, nvfp4
}

// ListAPI asks the running Ollama for its models, with their formats. If
// Ollama isn't running, the list is empty.
func ListAPI(ctx context.Context) ([]Listed, error) {
	req, err := http.NewRequestWithContext(ctx, "GET", apiBase()+"/api/tags", nil)
	if err != nil {
		return nil, err
	}
	resp, err := apiClient.Do(req)
	if err != nil {
		return nil, nil
	}
	defer resp.Body.Close()
	var r struct {
		Models []struct {
			Name    string `json:"name"`
			Details struct {
				Format string `json:"format"`
				Quant  string `json:"quantization_level"`
			} `json:"details"`
		} `json:"models"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&r); err != nil {
		return nil, err
	}
	var out []Listed
	for _, m := range r.Models {
		out = append(out, Listed{Name: m.Name, Format: m.Details.Format, Quant: m.Details.Quant})
	}
	return out, nil
}

// Unusable explains a model Ollama lists but Caravan can't run: one in
// another format (ErrNotGGUF), or one whose files Caravan couldn't read.
func (l Listed) Unusable() error {
	if l.Format != "" && !strings.EqualFold(l.Format, "gguf") {
		what := l.Format
		if l.Quant != "" {
			what += ", " + l.Quant
		}
		return fmt.Errorf("%w (%s). llama.cpp, and so Caravan, reads GGUF models only; on ollama.com, look for a GGUF tag of the same model (usually one ending in -q4_K_M)", ErrNotGGUF, what)
	}
	return fmt.Errorf("Ollama lists it, but Caravan couldn't read its files")
}
