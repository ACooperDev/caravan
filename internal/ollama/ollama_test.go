package ollama

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

func TestDisplayName(t *testing.T) {
	for in, want := range map[string]string{
		"registry.ollama.ai/library/qwen3.6/35b-a3b-coding": "qwen3.6:35b-a3b-coding",
		"registry.ollama.ai/someone/model/26b":              "someone/model:26b",
		"hf.co/org/repo/Q4_K_M":                             "hf.co/org/repo:Q4_K_M",
	} {
		if got := displayName(in); got != want {
			t.Errorf("displayName(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestList(t *testing.T) {
	dir := t.TempDir()
	write := func(rel, content string) {
		p := filepath.Join(dir, rel)
		os.MkdirAll(filepath.Dir(p), 0o755)
		if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("blobs/sha256-aaa", "GGUF weights")
	write("blobs/sha256-bbb", "GGUF vision")
	write("blobs/sha256-ccc", `{"temperature":0.6,"num_ctx":65536,"stop":["<|im_end|>"]}`)
	write("blobs/sha256-ddd", "You are helpful.")
	write("manifests/registry.ollama.ai/library/demo/7b", `{"layers":[
		{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:aaa","size":12},
		{"mediaType":"application/vnd.ollama.image.projector","digest":"sha256:bbb","size":11},
		{"mediaType":"application/vnd.ollama.image.params","digest":"sha256:ccc","size":60},
		{"mediaType":"application/vnd.ollama.image.system","digest":"sha256:ddd","size":16}]}`)
	write("manifests/registry.ollama.ai/library/broken/1b", `{"layers":[
		{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:missing","size":1}]}`)

	models, errs := List(dir)
	if len(models) != 1 || len(errs) != 1 {
		t.Fatalf("got %d models, %d errors (%v)", len(models), len(errs), errs)
	}
	m := models[0]
	if m.Name != "demo:7b" || m.Vision == "" || m.Size != 23 || m.System != "You are helpful." {
		t.Errorf("unexpected model: %+v", m)
	}
	if v, ok := m.Param("num_ctx"); !ok || v != 65536 {
		t.Errorf("num_ctx = %v, %v", v, ok)
	}
	if _, err := Find(dir, "demo:7b"); err != nil {
		t.Error(err)
	}
	if _, err := Find(dir, "demo"); err == nil {
		t.Error("demo means demo:latest, which doesn't exist")
	}
}

func TestFreeGPU(t *testing.T) {
	loaded := []string{"gemma4:31b"}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/ps":
			var ms []map[string]any
			for _, n := range loaded {
				ms = append(ms, map[string]any{"name": n, "size_vram": 1 << 30})
			}
			json.NewEncoder(w).Encode(map[string]any{"models": ms})
		case "/api/generate":
			var req map[string]any
			json.NewDecoder(r.Body).Decode(&req)
			if req["keep_alive"] != float64(0) {
				t.Errorf("unload request: %v", req)
			}
			loaded = nil
		}
	}))
	defer srv.Close()
	t.Setenv("OLLAMA_HOST", srv.URL)
	names, err := FreeGPU(context.Background())
	if err != nil || len(names) != 1 || names[0] != "gemma4:31b" {
		t.Errorf("FreeGPU = %v, %v", names, err)
	}

	// Ollama not running: nothing to do, no error.
	t.Setenv("OLLAMA_HOST", "127.0.0.1:1")
	if names, err := FreeGPU(context.Background()); err != nil || len(names) != 0 {
		t.Errorf("no Ollama: %v, %v", names, err)
	}
}

func TestAPIBase(t *testing.T) {
	for in, want := range map[string]string{
		"":                       "http://127.0.0.1:11434",
		"0.0.0.0":                "http://0.0.0.0:11434",
		"127.0.0.1:12345":        "http://127.0.0.1:12345",
		"http://localhost:11434": "http://localhost:11434",
	} {
		t.Setenv("OLLAMA_HOST", in)
		if got := apiBase(); got != want {
			t.Errorf("OLLAMA_HOST=%q: %s, want %s", in, got, want)
		}
	}
}

// Ollama 0.40's manifests-v2: links to manifest blobs, manifest lists with a
// GGUF and an MLX version, variants only there, and the old folder too.
func TestListManifestsV2(t *testing.T) {
	dir := t.TempDir()
	write := func(rel, content string) {
		p := filepath.Join(dir, rel)
		os.MkdirAll(filepath.Dir(p), 0o755)
		if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	link := func(rel, blob string) {
		p := filepath.Join(dir, "manifests-v2", rel)
		os.MkdirAll(filepath.Dir(p), 0o755)
		target, _ := filepath.Rel(filepath.Dir(p), filepath.Join(dir, "blobs", blob))
		if err := os.Symlink(target, p); err != nil {
			t.Skip("symlinks unavailable:", err)
		}
	}
	write("blobs/sha256-w", "GGUF weights")
	write("blobs/sha256-p", `{"num_ctx":131072}`)
	write("blobs/sha256-gguf", `{"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:w","size":12}]}`)
	write("blobs/sha256-list", `{"mediaType":"application/vnd.ollama.manifest.list.v2+json","manifests":[
		{"digest":"sha256:mlx","runner":"mlx","format":"safetensors"},
		{"digest":"sha256:gguf","runner":"llamacpp","format":"gguf"}]}`)
	write("blobs/sha256-variant", `{"layers":[
		{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:w","size":12},
		{"mediaType":"application/vnd.ollama.image.params","digest":"sha256:p","size":18}]}`)
	write("blobs/sha256-mlxonly", `{"mediaType":"application/vnd.ollama.manifest.list.v2+json","manifests":[
		{"digest":"sha256:mlx","runner":"mlx","format":"safetensors"}]}`)
	link("ollama.com/library/demo/7b", "sha256-list")
	link("ollama.com/library/demo/7b-128k", "sha256-variant")
	link("ollama.com/library/mac/1b", "sha256-mlxonly")
	// The old folder: a stale copy of demo:7b (ignored) and an old model.
	write("manifests/registry.ollama.ai/library/demo/7b", `{"layers":[]}`)
	write("manifests/registry.ollama.ai/library/old/1b", `{"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:w","size":12}]}`)

	models, errs := List(dir)
	var names []string
	for _, m := range models {
		names = append(names, m.Name)
		if m.Weights != filepath.Join(dir, "blobs", "sha256-w") {
			t.Errorf("%s: weights %q", m.Name, m.Weights)
		}
	}
	if len(models) != 3 || names[0] != "demo:7b" || names[1] != "demo:7b-128k" || names[2] != "old:1b" {
		t.Fatalf("models %v, errors %v", names, errs)
	}
	if models[1].SetContext() != 131072 {
		t.Errorf("variant's num_ctx = %d", models[1].SetContext())
	}
	if len(errs) != 1 || !errors.Is(errs[0], ErrNotGGUF) {
		t.Errorf("errors = %v, want one ErrNotGGUF for mac:1b", errs)
	}
}
