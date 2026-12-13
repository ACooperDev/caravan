// Package ollama reads the models Ollama has downloaded: their manifests,
// weights, vision files and Modelfile settings. It only reads; Ollama stays
// the model manager.
package ollama

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
)

// Model is one Ollama model (name:tag).
type Model struct {
	Name     string         // as Ollama shows it, e.g. qwen3.6:35b-a3b-coding
	Weights  string         // path to the weights GGUF
	Vision   string         // path to the vision (projector) GGUF, if any
	Draft    string         // path to a separate draft model, if any
	Params   map[string]any // Modelfile PARAMETERs (temperature, num_ctx, stop…)
	Template string         // Modelfile TEMPLATE, if set
	System   string         // Modelfile SYSTEM, if set
	Size     int64          // bytes of weights + vision + draft
	Added    bool           // a plain file added with "caravan add", not Ollama's
	// Unusable is why Caravan can't run a model Ollama lists (e.g. one in
	// MLX format: ErrNotGGUF); nil for a usable one.
	Unusable error
}

// Dir finds Ollama's models folder: $OLLAMA_MODELS, then the usual places
// for a per-user install and for the Linux system service.
func Dir() (string, error) {
	var candidates []string
	if d := os.Getenv("OLLAMA_MODELS"); d != "" {
		candidates = append(candidates, d)
	}
	if home, err := os.UserHomeDir(); err == nil {
		candidates = append(candidates, filepath.Join(home, ".ollama", "models"))
	}
	if runtime.GOOS == "linux" {
		candidates = append(candidates,
			"/var/lib/ollama/.ollama/models",   // Arch Linux package
			"/usr/share/ollama/.ollama/models", // official install script
		)
	}
	for _, d := range candidates {
		for _, sub := range manifestDirs {
			if st, err := os.Stat(filepath.Join(d, sub)); err == nil && st.IsDir() {
				return d, nil
			}
		}
	}
	return "", fmt.Errorf("Ollama's models folder wasn't found (looked in %s); set OLLAMA_MODELS",
		strings.Join(candidates, ", "))
}

// manifestDirs are where Ollama keeps its manifests, newest first. Ollama
// 0.40 added manifests-v2, where each entry is a link to a blob holding
// the manifest; models made with "ollama create" (variants) are only
// there. Older models are also in manifests.
var manifestDirs = []string{"manifests-v2", "manifests"}

type manifest struct {
	MediaType string `json:"mediaType"`
	// A manifest list (manifests-v2): one entry per format, e.g. a GGUF one
	// for llama.cpp and an MLX one for Apple Silicon.
	Manifests []struct {
		Digest string `json:"digest"`
		Format string `json:"format"`
	} `json:"manifests"`
	Layers []struct {
		MediaType string `json:"mediaType"`
		Digest    string `json:"digest"`
		Size      int64  `json:"size"`
	} `json:"layers"`
}

// List reads every model under dir. Models that can't be read are skipped
// and reported in the returned errors. A model in both manifest folders is
// read from the newer one.
func List(dir string) ([]Model, []error) {
	var models []Model
	var errs []error
	seen := map[string]bool{}
	for _, sub := range manifestDirs {
		root := filepath.Join(dir, sub)
		if _, err := os.Stat(root); err != nil {
			continue
		}
		filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				errs = append(errs, err)
				return nil
			}
			if d.IsDir() {
				return nil
			}
			rel, err := filepath.Rel(root, path)
			if err != nil {
				return nil
			}
			name := displayName(filepath.ToSlash(rel))
			if seen[name] {
				return nil
			}
			seen[name] = true
			m, err := load(dir, path, name)
			if err != nil {
				errs = append(errs, err)
				return nil
			}
			models = append(models, m)
			return nil
		})
	}
	sort.Slice(models, func(i, j int) bool { return models[i].Name < models[j].Name })
	return models, errs
}

// Find returns the model with the given name. A name without a tag means
// ":latest", as in Ollama.
func Find(dir, name string) (Model, error) {
	if !strings.Contains(lastPart(name), ":") {
		name += ":latest"
	}
	models, _ := List(dir)
	for _, m := range models {
		if m.Name == name {
			return m, nil
		}
	}
	return Model{}, fmt.Errorf("model %q not found in Ollama (try \"ollama list\")", name)
}

func lastPart(name string) string {
	if i := strings.LastIndex(name, "/"); i >= 0 {
		return name[i+1:]
	}
	return name
}

// displayName turns a manifest path into Ollama's name:
// registry.ollama.ai/library/qwen3/8b → qwen3:8b (ollama.com/… in
// manifests-v2 the same),
// registry.ollama.ai/user/model/tag  → user/model:tag,
// other.host/ns/model/tag            → other.host/ns/model:tag.
func displayName(rel string) string {
	parts := strings.Split(rel, "/")
	if len(parts) < 2 {
		return rel
	}
	tag, path := parts[len(parts)-1], parts[:len(parts)-1]
	if len(path) >= 2 && (path[0] == "registry.ollama.ai" || path[0] == "ollama.com") {
		path = path[1:]
		if len(path) >= 2 && path[0] == "library" {
			path = path[1:]
		}
	}
	return strings.Join(path, "/") + ":" + tag
}

func load(dir, manifestPath, name string) (Model, error) {
	b, err := os.ReadFile(manifestPath)
	if err != nil {
		return Model{}, err
	}
	var mf manifest
	if err := json.Unmarshal(b, &mf); err != nil {
		return Model{}, fmt.Errorf("%s: %w", name, err)
	}
	if strings.Contains(mf.MediaType, "manifest.list") {
		// Pick the GGUF version; read its manifest from the blobs.
		var formats []string
		digest := ""
		for _, e := range mf.Manifests {
			if strings.EqualFold(e.Format, "gguf") {
				digest = e.Digest
				break
			}
			formats = append(formats, e.Format)
		}
		if digest == "" {
			return Model{}, fmt.Errorf("%s: %w (%s)", name, ErrNotGGUF, strings.Join(formats, ", "))
		}
		b, err := os.ReadFile(filepath.Join(dir, "blobs", strings.Replace(digest, ":", "-", 1)))
		if err != nil {
			return Model{}, fmt.Errorf("%s: %w", name, err)
		}
		mf = manifest{}
		if err := json.Unmarshal(b, &mf); err != nil {
			return Model{}, fmt.Errorf("%s: %w", name, err)
		}
	}
	m := Model{Name: name}
	for _, l := range mf.Layers {
		blob := filepath.Join(dir, "blobs", strings.Replace(l.Digest, ":", "-", 1))
		kind := l.MediaType[strings.LastIndex(l.MediaType, ".")+1:]
		switch kind {
		case "model":
			m.Weights = blob
			m.Size += l.Size
		case "projector":
			m.Vision = blob
			m.Size += l.Size
		case "draft":
			m.Draft = blob
			m.Size += l.Size
		case "params":
			if b, err := os.ReadFile(blob); err == nil {
				json.Unmarshal(b, &m.Params)
			}
		case "template":
			if b, err := os.ReadFile(blob); err == nil {
				m.Template = string(b)
			}
		case "system":
			if b, err := os.ReadFile(blob); err == nil {
				m.System = string(b)
			}
		}
	}
	if m.Weights == "" {
		return Model{}, fmt.Errorf("%s: no weights layer (not a GGUF model?)", name)
	}
	if _, err := os.Stat(m.Weights); err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return Model{}, fmt.Errorf("%s: weights file missing", name)
		}
		return Model{}, fmt.Errorf("%s: %w", name, err)
	}
	return m, nil
}

// WeightsID identifies the model's weights: Ollama's blob name (a hash of
// the file), or the path of an added file. Variants made from a model share
// its weights, so they have the same ID.
func (m Model) WeightsID() string {
	if base := filepath.Base(m.Weights); strings.HasPrefix(base, "sha256-") {
		return base
	}
	if m.Weights != "" {
		return m.Weights
	}
	return m.Name
}

// Param returns a numeric Modelfile parameter.
func (m Model) Param(name string) (float64, bool) {
	v, ok := m.Params[name].(float64)
	return v, ok
}

// SetContext is the context the Modelfile sets with num_ctx, or 0 when it
// doesn't set one (Ollama then picks its default).
func (m Model) SetContext() uint64 {
	if v, ok := m.Param("num_ctx"); ok && v > 0 {
		return uint64(v)
	}
	return 0
}
