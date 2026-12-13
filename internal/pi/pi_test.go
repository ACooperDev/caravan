package pi

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const base = "http://127.0.0.1:8080/v1"

const existing = `{
  "providers": {
    "ollama": {
      "api": "openai-completions",
      "apiKey": "ollama",
      "baseUrl": "http://127.0.0.1:11434/v1",
      "models": [ {"_launch": true, "id": "qwen3.6:35b-a3b-coding", "input": ["text","image"], "reasoning": true} ]
    },
    "caravan": {
      "name": "Caravan",
      "api": "openai-completions",
      "apiKey": "caravan",
      "baseUrl": "http://127.0.0.1:8080/v1",
      "models": [
        {"id": "qwen3.6:35b-a3b-coding", "maxTokens": 32768, "contextWindow": 131072,
         "input": ["text","image"], "reasoning": true,
         "compat": {"thinkingFormat": "qwen-chat-template", "supportsDeveloperRole": false}},
        {"id": "gemma4:31b", "contextWindow": 131072, "input": ["text","image"], "reasoning": true,
         "compat": {"thinkingFormat": "qwen-chat-template"}}
      ]
    }
  }
}`

// decoded is models.json as plain Go values, for checking contents.
type decoded struct {
	Providers map[string]struct {
		BaseURL string           `json:"baseUrl"`
		API     string           `json:"api"`
		Models  []map[string]any `json:"models"`
	} `json:"providers"`
}

func read(t *testing.T, dir string) (decoded, string) {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(dir, "models.json"))
	if err != nil {
		t.Fatal(err)
	}
	var d decoded
	if err := json.Unmarshal(b, &d); err != nil {
		t.Fatalf("invalid JSON written: %v\n%s", err, b)
	}
	return d, string(b)
}

func find(d decoded, id string) map[string]any {
	for _, m := range d.Providers[Provider].Models {
		if m["id"] == id {
			return m
		}
	}
	return nil
}

func TestNotInstalled(t *testing.T) {
	r, err := Register(filepath.Join(t.TempDir(), "missing"), base, Model{ID: "x", ContextWindow: 1024})
	if err != nil || r != NotInstalled {
		t.Fatalf("got %v, %v", r, err)
	}
}

func TestCreatesFile(t *testing.T) {
	dir := t.TempDir()
	r, err := Register(dir, base, Model{ID: "qwen3.6:35b-a3b-coding", ContextWindow: 65536, Vision: true, Thinking: true})
	if err != nil || r != Updated {
		t.Fatalf("got %v, %v", r, err)
	}
	d, text := read(t, dir)
	m := find(d, "qwen3.6:35b-a3b-coding")
	if m == nil || m["contextWindow"] != 65536.0 || m["reasoning"] != true {
		t.Fatalf("entry: %v\n%s", m, text)
	}
	if d.Providers[Provider].BaseURL != base || d.Providers[Provider].API != "openai-completions" {
		t.Fatalf("provider: %+v", d.Providers[Provider])
	}
	if _, err := os.Stat(filepath.Join(dir, BackupName)); err == nil {
		t.Fatal("backup made of a file that didn't exist")
	}
}

func TestUpdatesAndKeepsTheRest(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "models.json")
	os.WriteFile(path, []byte(existing), 0o600)

	r, err := Register(dir, base, Model{ID: "qwen3.6:35b-a3b-coding", ContextWindow: 65536, Vision: true, Thinking: true})
	if err != nil || r != Updated {
		t.Fatalf("got %v, %v", r, err)
	}
	d, text := read(t, dir)
	m := find(d, "qwen3.6:35b-a3b-coding")
	if m["contextWindow"] != 65536.0 {
		t.Errorf("contextWindow not updated: %v", m["contextWindow"])
	}
	if m["maxTokens"] != 32768.0 {
		t.Errorf("user's maxTokens lost: %v", m)
	}
	if c, _ := m["compat"].(map[string]any); c["supportsDeveloperRole"] != false || c["thinkingFormat"] != "qwen-chat-template" {
		t.Errorf("compat: %v", m["compat"])
	}
	if find(d, "gemma4:31b") == nil {
		t.Error("other caravan model removed")
	}
	if len(d.Providers["ollama"].Models) != 1 || d.Providers["ollama"].Models[0]["_launch"] != true {
		t.Errorf("ollama provider changed: %+v", d.Providers["ollama"])
	}
	// Order kept: ollama before caravan, id first in the entry.
	if strings.Index(text, `"ollama"`) > strings.Index(text, `"caravan"`) {
		t.Error("providers reordered")
	}
	if !strings.Contains(text, "{\n          \"id\": \"qwen3.6:35b-a3b-coding\",\n          \"maxTokens\"") {
		t.Errorf("entry fields reordered:\n%s", text)
	}
	if st, _ := os.Stat(path); st.Mode().Perm() != 0o600 {
		t.Errorf("mode changed to %v", st.Mode().Perm())
	}
	if b, err := os.ReadFile(filepath.Join(dir, BackupName)); err != nil || string(b) != existing {
		t.Errorf("backup missing or wrong: %v", err)
	}

	// Same again: nothing to write.
	if r, err := Register(dir, base, Model{ID: "qwen3.6:35b-a3b-coding", ContextWindow: 65536, Vision: true, Thinking: true}); err != nil || r != Unchanged {
		t.Fatalf("second run: %v, %v", r, err)
	}
}

func TestNoThinkingNoVision(t *testing.T) {
	dir := t.TempDir()
	os.WriteFile(filepath.Join(dir, "models.json"), []byte(existing), 0o644)
	if _, err := Register(dir, base, Model{ID: "gemma4:31b", ContextWindow: 32768}); err != nil {
		t.Fatal(err)
	}
	d, _ := read(t, dir)
	m := find(d, "gemma4:31b")
	if m["reasoning"] != false || m["compat"] != nil {
		t.Errorf("thinking settings left: %v", m)
	}
	if in, _ := m["input"].([]any); len(in) != 1 || in[0] != "text" {
		t.Errorf("input: %v", m["input"])
	}
}

func TestNewModelAppended(t *testing.T) {
	dir := t.TempDir()
	os.WriteFile(filepath.Join(dir, "models.json"), []byte(existing), 0o644)
	if _, err := Register(dir, base, Model{ID: "qwen3-coder-next", ContextWindow: 131072}); err != nil {
		t.Fatal(err)
	}
	d, _ := read(t, dir)
	ms := d.Providers[Provider].Models
	if len(ms) != 3 || ms[2]["id"] != "qwen3-coder-next" {
		t.Fatalf("models: %v", ms)
	}
}

func TestInvalidFileLeftAlone(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "models.json")
	bad := `{"providers": {` // cut off
	os.WriteFile(path, []byte(bad), 0o644)
	if _, err := Register(dir, base, Model{ID: "x", ContextWindow: 1024}); err == nil {
		t.Fatal("no error for invalid JSON")
	}
	if b, _ := os.ReadFile(path); string(b) != bad {
		t.Fatal("invalid file was changed")
	}
}

// A template with reasoning_effort levels (Qwen 4): pi's levels with the
// same names pass through, the others are hidden; switching the name to a
// model without levels takes those settings away again.
func TestReasoningEffortLevels(t *testing.T) {
	dir := t.TempDir()
	q := Model{ID: "qwen4:35b", ContextWindow: 65536, Thinking: true, Efforts: []string{"xhigh", "high", "low"}}
	if _, err := Register(dir, base, q); err != nil {
		t.Fatal(err)
	}
	d, _ := read(t, dir)
	m := find(d, "qwen4:35b")
	compat, _ := m["compat"].(map[string]any)
	if compat["thinkingFormat"] != "chat-template" {
		t.Fatalf("compat: %v", compat)
	}
	kw, _ := compat["chatTemplateKwargs"].(map[string]any)
	effort, _ := kw["reasoning_effort"].(map[string]any)
	enable, _ := kw["enable_thinking"].(map[string]any)
	if effort["$var"] != "thinking.effort" || effort["omitWhenOff"] != true || enable["$var"] != "thinking.enabled" {
		t.Errorf("kwargs: %v", kw)
	}
	levels, _ := m["thinkingLevelMap"].(map[string]any)
	want := map[string]any{"minimal": nil, "low": "low", "medium": nil, "high": "high", "xhigh": "xhigh", "max": nil}
	for k, v := range want {
		if got, ok := levels[k]; !ok || got != v {
			t.Errorf("level %s = %v, want %v", k, got, v)
		}
	}

	q.Efforts = nil
	if _, err := Register(dir, base, q); err != nil {
		t.Fatal(err)
	}
	d, _ = read(t, dir)
	m = find(d, "qwen4:35b")
	compat, _ = m["compat"].(map[string]any)
	if compat["thinkingFormat"] != "qwen-chat-template" || compat["chatTemplateKwargs"] != nil || m["thinkingLevelMap"] != nil {
		t.Errorf("after: %v", m)
	}
}
