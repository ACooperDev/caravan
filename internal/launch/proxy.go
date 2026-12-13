package launch

import (
	"bytes"
	"encoding/json"
	"io"
	"log"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strconv"
)

// Proxy sits in front of llama-server and applies the Modelfile settings
// llama-server has no flags for: SYSTEM (added when a request has no system
// message) and stop (added to each request). It handles OpenAI-style
// requests (pi, OpenCode, …) and Anthropic Messages requests (Claude Code).
// It also moves system messages from the middle of a conversation into the
// user turn next to them, since many chat templates (Qwen's among them)
// refuse a system message anywhere but first; Claude Code sends one.
type Proxy struct {
	Target string   // llama-server's base URL, e.g. http://127.0.0.1:8081
	System string   // Modelfile SYSTEM
	Stop   []string // Modelfile stop parameters
}

// maxBody is the largest request the proxy rewrites (long agent prompts
// with images can be large).
const maxBody = 64 << 20

// Handler returns the proxy's HTTP handler.
func (p Proxy) Handler() (http.Handler, error) {
	target, err := url.Parse(p.Target)
	if err != nil {
		return nil, err
	}
	rp := &httputil.ReverseProxy{
		Rewrite: func(r *httputil.ProxyRequest) {
			r.SetURL(target)
			r.Out.Host = target.Host
		},
		FlushInterval: -1, // stream tokens as they come
		// A cut-off reply (a member dropped out) is reported by the runner;
		// don't print Go's own message about it too.
		ErrorLog: log.New(io.Discard, "", 0),
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			switch r.URL.Path {
			case "/v1/chat/completions", "/chat/completions", "/v1/completions", "/completions", "/completion", "/v1/messages":
				if err := p.rewrite(r); err != nil {
					http.Error(w, err.Error(), http.StatusBadRequest)
					return
				}
			}
		}
		rp.ServeHTTP(w, r)
	}), nil
}

// rewrite adds SYSTEM and stop to a JSON request body.
func (p Proxy) rewrite(r *http.Request) error {
	body, err := io.ReadAll(io.LimitReader(r.Body, maxBody+1))
	r.Body.Close()
	if err != nil {
		return err
	}
	if len(body) > maxBody {
		r.Body = io.NopCloser(bytes.NewReader(body)) // too big to rewrite; pass as is
		return nil
	}
	var req map[string]any
	if json.Unmarshal(body, &req) != nil {
		r.Body = io.NopCloser(bytes.NewReader(body)) // not JSON; let llama-server answer
		return nil
	}
	// Anthropic Messages requests (Claude Code) carry the system prompt in
	// "system" and stop words in "stop_sequences".
	anthropic := r.URL.Path == "/v1/messages"
	changed := false
	if msgs, ok := req["messages"].([]any); ok {
		// Anthropic messages never hold the system prompt; OpenAI ones may
		// start with it.
		if out, moved := foldSystem(msgs, !anthropic); moved {
			req["messages"] = out
			changed = true
		}
	}
	if p.System != "" {
		if anthropic {
			if sys, ok := req["system"]; !ok || sys == "" || sys == nil {
				req["system"] = p.System
				changed = true
			}
		} else if msgs, ok := req["messages"].([]any); ok && !hasSystem(msgs) {
			req["messages"] = append([]any{map[string]any{"role": "system", "content": p.System}}, msgs...)
			changed = true
		}
	}
	if len(p.Stop) > 0 {
		key := "stop"
		if anthropic {
			key = "stop_sequences"
		}
		stops := toStrings(req[key])
		for _, s := range p.Stop {
			if !contains(stops, s) {
				stops = append(stops, s)
				changed = true
			}
		}
		req[key] = stops
	}
	if changed {
		if body, err = json.Marshal(req); err != nil {
			return err
		}
	}
	r.Body = io.NopCloser(bytes.NewReader(body))
	r.ContentLength = int64(len(body))
	r.Header.Set("Content-Length", strconv.Itoa(len(body)))
	return nil
}

// foldSystem moves system (and developer) messages into the user turn next
// to them: the one before, else the one after, else a user message of their
// own. keepFirst leaves a system message at the very start alone.
func foldSystem(msgs []any, keepFirst bool) ([]any, bool) {
	isSystem := func(m any) bool {
		mm, ok := m.(map[string]any)
		return ok && (mm["role"] == "system" || mm["role"] == "developer")
	}
	moved := false
	var out []any
	var pending []any // system content waiting for the next user message
	for i, m := range msgs {
		switch {
		case isSystem(m) && i == 0 && keepFirst:
			out = append(out, m)
		case isSystem(m):
			moved = true
			parts := contentParts(m.(map[string]any)["content"])
			if n := len(out); n > 0 && role(out[n-1]) == "user" {
				out[n-1] = withParts(out[n-1], parts, false)
			} else {
				pending = append(pending, parts...)
			}
		case len(pending) > 0 && role(m) == "user":
			out = append(out, withParts(m, pending, true))
			pending = nil
		default:
			if len(pending) > 0 {
				out = append(out, map[string]any{"role": "user", "content": pending})
				pending = nil
			}
			out = append(out, m)
		}
	}
	if len(pending) > 0 {
		out = append(out, map[string]any{"role": "user", "content": pending})
	}
	return out, moved
}

func role(m any) any {
	if mm, ok := m.(map[string]any); ok {
		return mm["role"]
	}
	return nil
}

// contentParts reads message content (a string or a list of parts) as a
// list of parts; text parts look the same in both APIs.
func contentParts(c any) []any {
	switch v := c.(type) {
	case string:
		if v == "" {
			return nil
		}
		return []any{map[string]any{"type": "text", "text": v}}
	case []any:
		return v
	}
	return nil
}

// withParts returns a copy of message m with parts added before or after
// its content.
func withParts(m any, parts []any, before bool) any {
	mm := m.(map[string]any)
	out := make(map[string]any, len(mm))
	for k, v := range mm {
		out[k] = v
	}
	own := contentParts(mm["content"])
	if before {
		out["content"] = append(append([]any{}, parts...), own...)
	} else {
		out["content"] = append(append([]any{}, own...), parts...)
	}
	return out
}

func hasSystem(msgs []any) bool {
	for _, m := range msgs {
		if mm, ok := m.(map[string]any); ok && (mm["role"] == "system" || mm["role"] == "developer") {
			return true
		}
	}
	return false
}

// toStrings reads an OpenAI "stop" value: a string or a list of strings.
func toStrings(v any) []string {
	switch s := v.(type) {
	case string:
		return []string{s}
	case []any:
		var out []string
		for _, x := range s {
			if str, ok := x.(string); ok {
				out = append(out, str)
			}
		}
		return out
	}
	return nil
}

func contains(list []string, s string) bool {
	for _, x := range list {
		if x == s {
			return true
		}
	}
	return false
}

// StopWords reads the Modelfile's stop parameter(s).
func StopWords(params map[string]any) []string { return toStrings(params["stop"]) }
