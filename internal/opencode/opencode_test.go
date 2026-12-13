package opencode

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const base = "http://127.0.0.1:8080/v1"

func read(t *testing.T, dir string) map[string]any {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(dir, "opencode.json"))
	if err != nil {
		t.Fatal(err)
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatal(err)
	}
	return m
}

func model(c map[string]any, id string) map[string]any {
	p := c["provider"].(map[string]any)["caravan"].(map[string]any)
	m, _ := p["models"].(map[string]any)[id].(map[string]any)
	return m
}

// A launch leaves OpenCode alone until "caravan setup opencode" adds the
// provider; then launches keep it up to date.
func TestOnlyOnceSetUp(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "opencode")
	m := Model{ID: "qwen4:35b", Context: 65536, Vision: true, Thinking: true}
	if r, err := Register(dir, base, m, false); err != nil || r != NotSetUp {
		t.Fatalf("before setup: %v %v", r, err)
	}
	if _, err := os.Stat(dir); err == nil {
		t.Fatal("made OpenCode's folder without being asked")
	}
	if r, err := Register(dir, base, m, true); err != nil || r != Updated {
		t.Fatalf("setup: %v %v", r, err)
	}
	c := read(t, dir)
	p := c["provider"].(map[string]any)["caravan"].(map[string]any)
	if p["npm"] != "@ai-sdk/openai-compatible" || p["options"].(map[string]any)["baseURL"] != base {
		t.Errorf("provider: %v", p)
	}
	e := model(c, "qwen4:35b")
	limit, _ := e["limit"].(map[string]any)
	if limit["context"] != 65536.0 || limit["output"] != 16384.0 || e["attachment"] != true || e["reasoning"] != true || e["tool_call"] != true {
		t.Errorf("model: %v", e)
	}
	if r, _ := Register(dir, base, m, false); r != Unchanged {
		t.Errorf("again: %v", r)
	}
	g := Model{ID: "gemma4:12b", Context: 8192}
	if r, _ := Register(dir, base, g, false); r != Updated {
		t.Errorf("launch after setup: %v", r)
	}
	c = read(t, dir)
	if model(c, "qwen4:35b") == nil || model(c, "gemma4:12b")["limit"].(map[string]any)["output"] != 4096.0 {
		t.Errorf("both models: %v", c)
	}
}

// The user's own settings stay, in order; a backup is kept.
func TestKeepsTheRest(t *testing.T) {
	dir := t.TempDir()
	old := `{"$schema":"https://opencode.ai/config.json","theme":"dark","provider":{"other":{"npm":"x"},"caravan":{"name":"Mine","models":{"old:1b":{"name":"Old"}}}},"model":"other/a"}`
	os.WriteFile(filepath.Join(dir, "opencode.json"), []byte(old), 0o600)
	if _, err := Register(dir, base, Model{ID: "new:2b", Context: 32768}, false); err != nil {
		t.Fatal(err)
	}
	b, _ := os.ReadFile(filepath.Join(dir, "opencode.json"))
	s := string(b)
	if strings.Index(s, `"theme"`) > strings.Index(s, `"provider"`) || !strings.Contains(s, `"model": "other/a"`) || !strings.Contains(s, `"Mine"`) || !strings.Contains(s, `"old:1b"`) {
		t.Errorf("rest changed:\n%s", s)
	}
	if bk, _ := os.ReadFile(filepath.Join(dir, BackupName)); string(bk) != old {
		t.Error("no backup")
	}
	if st, _ := os.Stat(filepath.Join(dir, "opencode.json")); st.Mode().Perm() != 0o600 {
		t.Errorf("mode %v", st.Mode())
	}
}

func TestJSONCLeftAlone(t *testing.T) {
	dir := t.TempDir()
	os.WriteFile(filepath.Join(dir, "opencode.jsonc"), []byte("{ // mine\n}"), 0o644)
	if _, err := Register(dir, base, Model{ID: "m"}, true); err != ErrJSONC {
		t.Errorf("err = %v", err)
	}
	if r, err := Register(dir, base, Model{ID: "m"}, false); err != nil || r != NotSetUp {
		t.Errorf("launch: %v %v", r, err)
	}
}
