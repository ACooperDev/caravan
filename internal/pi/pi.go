// Package pi registers the model Caravan runs with pi agent, by adding or
// updating a "caravan" provider in pi's models.json. Everything else in the
// file (other providers, other models, fields Caravan doesn't manage) is
// kept as it is, in the same order; only the whitespace is normalized. The
// file is backed up before each change.
package pi

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"

	"github.com/ACooperDev/caravan/internal/jsonobj"
)

// Provider is the provider ID Caravan uses in models.json.
const Provider = "caravan"

// Model is what pi needs to know about the running model.
type Model struct {
	ID            string // the model's Ollama name, as the API serves it
	ContextWindow uint64 // the launched context, in tokens
	Vision        bool   // takes images
	// Thinking: the chat template takes enable_thinking, so pi's thinking
	// setting can turn it on and off (Qwen 3.5+, Gemma 4).
	Thinking bool
	// Efforts: the template's reasoning_effort levels besides off (Qwen 4:
	// xhigh, high, low). pi's thinking levels with the same name pass
	// them on; the others are hidden.
	Efforts []string
}

// piLevels are pi's thinking levels, besides off.
var piLevels = []string{"minimal", "low", "medium", "high", "xhigh", "max"}

// Result says what Register did.
type Result int

const (
	NotInstalled Result = iota // no pi agent folder: nothing done
	Unchanged                  // the entry was already right
	Updated                    // models.json written
)

// Dir is pi's agent folder: $PI_CODING_AGENT_DIR, else ~/.pi/agent.
func Dir() (string, error) {
	if d := os.Getenv("PI_CODING_AGENT_DIR"); d != "" {
		return d, nil
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, ".pi", "agent"), nil
}

// BackupName is the copy of models.json from before Caravan's last change.
const BackupName = "models.json.caravan-backup"

// Register adds or updates m under the caravan provider in dir/models.json,
// with baseURL as the provider's address. It does nothing if dir doesn't
// exist (pi isn't installed).
func Register(dir, baseURL string, m Model) (Result, error) {
	if st, err := os.Stat(dir); err != nil || !st.IsDir() {
		return NotInstalled, nil
	}
	path := filepath.Join(dir, "models.json")
	old, err := os.ReadFile(path)
	mode := fs.FileMode(0o644)
	switch {
	case errors.Is(err, fs.ErrNotExist):
		old = nil
	case err != nil:
		return 0, err
	default:
		if st, err := os.Stat(path); err == nil {
			mode = st.Mode().Perm()
		}
	}
	updated, err := update(old, baseURL, m)
	if err != nil {
		return 0, fmt.Errorf("%s: %w (left unchanged)", path, err)
	}
	if old != nil && bytes.Equal(old, updated) {
		return Unchanged, nil
	}
	if old != nil {
		if err := os.WriteFile(filepath.Join(dir, BackupName), old, mode); err != nil {
			return 0, fmt.Errorf("backing up %s: %w", path, err)
		}
	}
	return Updated, jsonobj.WriteAtomic(path, updated, mode)
}

// update returns models.json (old, possibly empty) with m registered.
func update(old []byte, baseURL string, m Model) ([]byte, error) {
	root := &jsonobj.Object{}
	if len(bytes.TrimSpace(old)) > 0 {
		var err error
		if root, err = jsonobj.Parse(old); err != nil {
			return nil, err
		}
	} else {
		root.Set("$schema", "https://pi.dev/schemas/models.schema.json")
	}
	providers, err := root.Child("providers")
	if err != nil {
		return nil, err
	}
	prov, err := providers.Child(Provider)
	if err != nil {
		return nil, err
	}
	prov.SetDefault("name", "Caravan")
	prov.Set("api", "openai-completions")
	prov.SetDefault("apiKey", "caravan")
	prov.Set("baseUrl", baseURL)

	var models []json.RawMessage
	if raw, ok := prov.Get("models"); ok {
		if err := json.Unmarshal(raw, &models); err != nil {
			return nil, errors.New(`"models" of the caravan provider isn't a list`)
		}
	}
	entry, at := &jsonobj.Object{}, -1
	for i, raw := range models {
		o, err := jsonobj.Parse(raw)
		if err != nil {
			continue // not an object: leave it for pi to complain about
		}
		var id string
		if v, ok := o.Get("id"); ok && json.Unmarshal(v, &id) == nil && id == m.ID {
			entry, at = o, i
			break
		}
	}
	entry.Set("id", m.ID)
	entry.Set("contextWindow", m.ContextWindow)
	input := []string{"text"}
	if m.Vision {
		input = append(input, "image")
	}
	entry.Set("input", input)
	entry.Set("reasoning", m.Thinking)
	compat, err := entry.Child("compat")
	if err != nil {
		return nil, err
	}
	var oldFormat string
	if v, ok := compat.Get("thinkingFormat"); ok {
		json.Unmarshal(v, &oldFormat)
	}
	switch {
	case m.Thinking && len(m.Efforts) > 0:
		// pi's level goes to the template's reasoning_effort; off turns
		// thinking off and sends no level (Qwen 4 refuses the two
		// together).
		compat.Set("thinkingFormat", "chat-template")
		compat.Set("chatTemplateKwargs", map[string]any{
			"enable_thinking":  map[string]any{"$var": "thinking.enabled"},
			"reasoning_effort": map[string]any{"$var": "thinking.effort", "omitWhenOff": true},
		})
		levels := map[string]any{}
		for _, l := range piLevels {
			if slices.Contains(m.Efforts, l) {
				levels[l] = l
			} else {
				levels[l] = nil // hidden in pi
			}
		}
		entry.Set("thinkingLevelMap", levels)
	case m.Thinking:
		compat.Set("thinkingFormat", "qwen-chat-template")
	default:
		compat.Remove("thinkingFormat")
	}
	if oldFormat == "chat-template" && !(m.Thinking && len(m.Efforts) > 0) {
		// Caravan set these for an earlier model with this name.
		compat.Remove("chatTemplateKwargs")
		entry.Remove("thinkingLevelMap")
	}
	if compat.Len() == 0 {
		entry.Remove("compat")
	} else {
		entry.SetObject("compat", compat)
	}
	raw, err := entry.Marshal()
	if err != nil {
		return nil, err
	}
	if at >= 0 {
		models[at] = raw
	} else {
		models = append(models, raw)
	}
	prov.Set("models", models)
	providers.SetObject(Provider, prov)
	root.SetObject("providers", providers)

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
