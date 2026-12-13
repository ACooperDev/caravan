package launch

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// backend records the last request body and streams two chunks back.
func backend(got *map[string]any) *httptest.Server {
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		*got = nil
		json.Unmarshal(b, got)
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, "data: one\n\n")
		w.(http.Flusher).Flush()
		io.WriteString(w, "data: two\n\n")
	}))
}

func post(t *testing.T, url, body string) string {
	t.Helper()
	resp, err := http.Post(url+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return string(b)
}

func TestProxyAddsSystemAndStop(t *testing.T) {
	var got map[string]any
	be := backend(&got)
	defer be.Close()
	h, err := Proxy{Target: be.URL, System: "Be brief.", Stop: []string{"<|im_end|>"}}.Handler()
	if err != nil {
		t.Fatal(err)
	}
	px := httptest.NewServer(h)
	defer px.Close()

	out := post(t, px.URL, `{"messages":[{"role":"user","content":"hi"}],"stop":"END","stream":true}`)
	if out != "data: one\n\ndata: two\n\n" {
		t.Errorf("stream not passed through: %q", out)
	}
	msgs := got["messages"].([]any)
	if len(msgs) != 2 || msgs[0].(map[string]any)["content"] != "Be brief." {
		t.Errorf("system not added: %v", msgs)
	}
	if stop := got["stop"].([]any); len(stop) != 2 || stop[0] != "END" || stop[1] != "<|im_end|>" {
		t.Errorf("stop = %v", stop)
	}

	// A request with its own system message keeps it.
	post(t, px.URL, `{"messages":[{"role":"system","content":"Mine."},{"role":"user","content":"hi"}]}`)
	msgs = got["messages"].([]any)
	if len(msgs) != 2 || msgs[0].(map[string]any)["content"] != "Mine." {
		t.Errorf("own system replaced: %v", msgs)
	}
}

func TestProxyPassesOtherRequests(t *testing.T) {
	var got map[string]any
	be := backend(&got)
	defer be.Close()
	h, _ := Proxy{Target: be.URL}.Handler() // nothing to add
	px := httptest.NewServer(h)
	defer px.Close()
	post(t, px.URL, `{"messages":[{"role":"user","content":"hi"}]}`)
	if _, ok := got["stop"]; ok {
		t.Error("stop added though the Modelfile has none")
	}
}

func TestProxyAnthropicMessages(t *testing.T) {
	var got map[string]any
	be := backend(&got)
	defer be.Close()
	h, _ := Proxy{Target: be.URL, System: "Be brief.", Stop: []string{"<|im_end|>"}}.Handler()
	px := httptest.NewServer(h)
	defer px.Close()

	resp, err := http.Post(px.URL+"/v1/messages", "application/json",
		strings.NewReader(`{"model":"x","max_tokens":10,"messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if got["system"] != "Be brief." {
		t.Errorf("system = %v", got["system"])
	}
	if s := got["stop_sequences"].([]any); len(s) != 1 || s[0] != "<|im_end|>" {
		t.Errorf("stop_sequences = %v", s)
	}
	if _, ok := got["stop"]; ok {
		t.Error("OpenAI's stop field added to an Anthropic request")
	}

	// Claude Code sends its own system prompt: keep it.
	resp, _ = http.Post(px.URL+"/v1/messages", "application/json",
		strings.NewReader(`{"system":"Mine.","messages":[{"role":"user","content":"hi"}]}`))
	resp.Body.Close()
	if got["system"] != "Mine." {
		t.Errorf("own system replaced: %v", got["system"])
	}
}

func TestFoldSystem(t *testing.T) {
	parse := func(s string) []any {
		var v []any
		if err := json.Unmarshal([]byte(s), &v); err != nil {
			t.Fatal(err)
		}
		return v
	}
	for _, tc := range []struct {
		name      string
		in        string
		keepFirst bool
		want      string
	}{
		{"Claude Code: system after the user turn joins it", `[
			{"role":"user","content":[{"type":"text","text":"hi"}]},
			{"role":"system","content":[{"type":"text","text":"env"}]}]`, false,
			`[{"role":"user","content":[{"type":"text","text":"hi"},{"type":"text","text":"env"}]}]`},
		{"system first, Anthropic: goes before the next user turn", `[
			{"role":"system","content":"env"},
			{"role":"user","content":"hi"}]`, false,
			`[{"role":"user","content":[{"type":"text","text":"env"},{"type":"text","text":"hi"}]}]`},
		{"system after an assistant turn waits for the next user turn", `[
			{"role":"user","content":"a"},{"role":"assistant","content":"b"},
			{"role":"system","content":"env"},{"role":"user","content":"c"}]`, false,
			`[{"role":"user","content":"a"},{"role":"assistant","content":"b"},
			  {"role":"user","content":[{"type":"text","text":"env"},{"type":"text","text":"c"}]}]`},
		{"system last with no user turn becomes one", `[
			{"role":"user","content":"a"},{"role":"assistant","content":"b"},
			{"role":"system","content":"env"}]`, false,
			`[{"role":"user","content":"a"},{"role":"assistant","content":"b"},
			  {"role":"user","content":[{"type":"text","text":"env"}]}]`},
	} {
		got, moved := foldSystem(parse(tc.in), tc.keepFirst)
		gotJSON, _ := json.Marshal(got)
		wantJSON, _ := json.Marshal(parse(tc.want))
		if !moved || string(gotJSON) != string(wantJSON) {
			t.Errorf("%s:\n got %s\nwant %s", tc.name, gotJSON, wantJSON)
		}
	}

	// OpenAI: a system message at the start stays; nothing moved.
	in := parse(`[{"role":"system","content":"s"},{"role":"user","content":"hi"}]`)
	if _, moved := foldSystem(in, true); moved {
		t.Error("moved a leading OpenAI system message")
	}
}

func TestProxyFoldsClaudeCodeSystem(t *testing.T) {
	var got map[string]any
	be := backend(&got)
	defer be.Close()
	h, _ := Proxy{Target: be.URL}.Handler() // no Modelfile settings: still folds
	px := httptest.NewServer(h)
	defer px.Close()
	resp, err := http.Post(px.URL+"/v1/messages", "application/json", strings.NewReader(
		`{"system":[{"type":"text","text":"S"}],"messages":[{"role":"user","content":"hi"},{"role":"system","content":"env"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	msgs := got["messages"].([]any)
	if len(msgs) != 1 || msgs[0].(map[string]any)["role"] != "user" {
		t.Errorf("messages = %v", msgs)
	}
}
