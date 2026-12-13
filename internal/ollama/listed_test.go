package ollama

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// Ollama's list gives each model's format; an MLX model (what Ollama often
// downloads on a Mac) is "Ollama only", with what to do instead.
func TestListAPIAndUnusable(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"models":[
			{"name":"gemma4:12b","details":{"format":"gguf","quantization_level":"Q4_K_M"}},
			{"name":"nemotron-3.5-bolt:ebe-65kContext","details":{"format":"safetensors","quantization_level":"nvfp4"}}]}`))
	}))
	defer srv.Close()
	t.Setenv("OLLAMA_HOST", srv.URL)
	listed, err := ListAPI(context.Background())
	if err != nil || len(listed) != 2 {
		t.Fatalf("%v %+v", err, listed)
	}
	mlx := listed[1].Unusable()
	if !errors.Is(mlx, ErrNotGGUF) || !strings.Contains(mlx.Error(), "nvfp4") || !strings.Contains(mlx.Error(), "-q4_K_M") {
		t.Errorf("MLX model: %v", mlx)
	}
	if errors.Is(listed[0].Unusable(), ErrNotGGUF) {
		t.Error("a GGUF model Caravan couldn't read isn't 'Ollama only'")
	}
	// Ollama not running: no list, no error.
	t.Setenv("OLLAMA_HOST", "127.0.0.1:1")
	if l, err := ListAPI(context.Background()); err != nil || len(l) != 0 {
		t.Errorf("Ollama down: %v %v", l, err)
	}
}
