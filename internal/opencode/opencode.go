// Package opencode registers the model Caravan runs with OpenCode, under a
// "caravan" provider in OpenCode's global opencode.json. Everything else in
// the file is kept as it is, in the same order; only the whitespace is
// normalized. The file is backed up before each change.
package opencode

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"

	"github.com/ACooperDev/caravan/internal/jsonobj"
)

// Provider is the provider ID Caravan uses in opencode.json.
const Provider = "caravan"

// BackupName is the copy of opencode.json from before Caravan's last change.
const BackupName = "opencode.json.caravan-backup"

// outputTokens is the longest reply OpenCode asks for (its limit.output).
const outputTokens = 16384

// Model is what OpenCode needs to know about the running model.
type Model struct {
	ID       string // the model's Ollama name, as the API serves it
	Context  uint64 // the launched context in tokens; 0 if unknown
	Vision   bool   // takes images
	Thinking bool   // can think (OpenCode shows the reasoning)
}

// Result says what Register did.
type Result int

const (
	NotSetUp  Result = iota // no caravan provider yet: nothing done
	Unchanged               // the entry was already right
	Updated                 // opencode.json written
)

// Dir is OpenCode's global config folder: $XDG_CONFIG_HOME/opencode, else
// ~/.config/opencode (on every OS).
func Dir() (string, error) {
	if d := os.Getenv("XDG_CONFIG_HOME"); d != "" {
		return filepath.Join(d, "opencode"), nil
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, ".config", "opencode"), nil
}

// ErrJSONC: the config is opencode.jsonc, which may hold comments that a
// rewrite would lose.
var ErrJSONC = errors.New("OpenCode's config is opencode.jsonc (it may have comments, which Caravan would lose); add the provider by hand (see the guide)")

// Register adds or updates m under the caravan provider in
// dir/opencode.json, with baseURL as the provider's address. With create
// false it only updates a file that already has the provider ("caravan
// setup opencode" adds it); with create true it adds it, making the folder
// and file if needed.
func Register(dir, baseURL string, m Model, create bool) (Result, error) {
	path := filepath.Join(dir, "opencode.json")
	old, err := os.ReadFile(path)
	mode := fs.FileMode(0o644)
	switch {
	case errors.Is(err, fs.ErrNotExist):
		if _, err := os.Stat(filepath.Join(dir, "opencode.jsonc")); err == nil {
			if !create {
				return NotSetUp, nil
			}
			return 0, ErrJSONC
		}
		if !create {
			return NotSetUp, nil
		}
		old = nil
	case err != nil:
		return 0, err
	default:
		if st, err := os.Stat(path); err == nil {
			mode = st.Mode().Perm()
		}
	}
	if !create && !hasProvider(old) {
		return NotSetUp, nil
	}
	updated, err := update(old, baseURL, m)
	if err != nil {
		return 0, fmt.Errorf("%s: %w (left unchanged)", path, err)
	}
	if old != nil && bytes.Equal(old, updated) {
		return Unchanged, nil
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return 0, err
	}
	if old != nil {
		if err := os.WriteFile(filepath.Join(dir, BackupName), old, mode); err != nil {
			return 0, fmt.Errorf("backing up %s: %w", path, err)
		}
	}
	return Updated, jsonobj.WriteAtomic(path, updated, mode)
}

// hasProvider reports whether config has a caravan provider.
func hasProvider(config []byte) bool {
	var c struct {
		Provider map[string]json.RawMessage `json:"provider"`
	}
	return json.Unmarshal(config, &c) == nil && c.Provider[Provider] != nil
}

// update returns opencode.json (old, possibly empty) with m registered.
func update(old []byte, baseURL string, m Model) ([]byte, error) {
	root := &jsonobj.Object{}
	if len(bytes.TrimSpace(old)) > 0 {
		var err error
		if root, err = jsonobj.Parse(old); err != nil {
			return nil, err
		}
	} else {
		root.Set("$schema", "https://opencode.ai/config.json")
	}
	providers, err := root.Child("provider")
	if err != nil {
		return nil, err
	}
	prov, err := providers.Child(Provider)
	if err != nil {
		return nil, err
	}
	prov.SetDefault("npm", "@ai-sdk/openai-compatible")
	prov.SetDefault("name", "Caravan")
	opts, err := prov.Child("options")
	if err != nil {
		return nil, err
	}
	opts.Set("baseURL", baseURL)
	opts.SetDefault("apiKey", "caravan") // llama-server checks none
	prov.SetObject("options", opts)

	models, err := prov.Child("models")
	if err != nil {
		return nil, err
	}
	entry, err := models.Child(m.ID)
	if err != nil {
		return nil, err
	}
	entry.SetDefault("name", m.ID+" (Caravan)")
	entry.Set("tool_call", true)
	entry.Set("reasoning", m.Thinking)
	entry.Set("attachment", m.Vision)
	if m.Context > 0 {
		limit, err := entry.Child("limit")
		if err != nil {
			return nil, err
		}
		limit.Set("context", m.Context)
		limit.Set("output", min(outputTokens, m.Context/2))
		entry.SetObject("limit", limit)
	}
	models.SetObject(m.ID, entry)
	prov.SetObject("models", models)
	providers.SetObject(Provider, prov)
	root.SetObject("provider", providers)

	out, err := root.Marshal()
	if err != nil {
		return nil, err
	}
	var buf bytes.Buffer
	if err := json.Indent(&buf, out, "", "  "); err != nil {
		return nil, err
	}
	buf.WriteByte('\n')
	return buf.Bytes(), nil
}
