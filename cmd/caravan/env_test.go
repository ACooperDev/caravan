package main

import (
	"strings"
	"testing"

	"github.com/ACooperDev/caravan/internal/llamacpp"
	"github.com/ACooperDev/caravan/internal/protocol"
)

func TestFormatEnv(t *testing.T) {
	vars := []envVar{{"ANTHROPIC_MODEL", "qwen3.6:35b-a3b-coding"}, {"X", "it's"}}
	for shell, want := range map[string]string{
		"sh":         "export ANTHROPIC_MODEL=qwen3.6:35b-a3b-coding\nexport X='it'\\''s'\n",
		"fish":       "set -gx ANTHROPIC_MODEL qwen3.6:35b-a3b-coding\nset -gx X 'it'\\''s'\n",
		"powershell": "$env:ANTHROPIC_MODEL = 'qwen3.6:35b-a3b-coding'\n$env:X = 'it''s'\n",
	} {
		got, err := formatEnv(vars, shell)
		if err != nil || got != want {
			t.Errorf("%s:\n got %q, %v\nwant %q", shell, got, err, want)
		}
	}
	if _, err := formatEnv(vars, "tcsh"); err == nil {
		t.Error("unknown shell accepted")
	}
}

func TestClaudeEnv(t *testing.T) {
	got := map[string]string{}
	for _, v := range claudeEnv("m:1", 32768) {
		got[v.Name] = v.Value
	}
	if got["ANTHROPIC_BASE_URL"] != "http://"+apiAddr() {
		t.Errorf("base URL %q", got["ANTHROPIC_BASE_URL"])
	}
	for name, v := range got {
		if strings.HasSuffix(name, "_MODEL") && v != "m:1" {
			t.Errorf("%s = %q", name, v)
		}
	}
	if got["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] != "32768" {
		t.Errorf("context = %q", got["CLAUDE_CODE_MAX_CONTEXT_TOKENS"])
	}
	for _, v := range claudeEnv("m:1", 0) {
		if v.Name == "CLAUDE_CODE_MAX_CONTEXT_TOKENS" {
			t.Error("context set though unknown")
		}
	}
	if got["ANTHROPIC_AUTH_TOKEN"] == "" {
		t.Error("no auth token: Claude Code asks for a login without one")
	}
}

func TestChooseSpeculation(t *testing.T) {
	for _, tc := range []struct {
		name             string
		mtp              bool
		draft            string
		shares           bool
		machines         int
		noDraft          bool
		wantMTP, wantDft bool
		wantNote         bool
	}{
		{name: "MTP head", mtp: true, machines: 2, wantMTP: true},
		{name: "draft model", draft: "d.gguf", machines: 2, wantDft: true},
		{name: "shared draft, one machine", draft: "d.gguf", shares: true, machines: 1, wantDft: true},
		{name: "shared draft, split", draft: "d.gguf", shares: true, machines: 2, wantNote: true},
		{name: "nothing", machines: 1},
		{name: "--no-draft, MTP", mtp: true, machines: 1, noDraft: true, wantNote: true},
		{name: "--no-draft, draft", draft: "d.gguf", machines: 1, noDraft: true, wantNote: true},
		{name: "--no-draft, nothing to turn off", machines: 1, noDraft: true},
	} {
		s := chooseSpeculation(tc.mtp, tc.draft, tc.shares, tc.machines, tc.noDraft)
		if (s.MTP > 0) != tc.wantMTP || (s.Draft != "") != tc.wantDft || (s.Note != "") != tc.wantNote {
			t.Errorf("%s: got %+v", tc.name, s)
		}
	}
}

func TestMemberLlamaProblem(t *testing.T) {
	var st protocol.Status
	st.Machine.Hostname = "dell"
	if err := memberLlamaProblem(st); err == nil {
		t.Error("member without llama.cpp accepted")
	}
	// An older Caravan says its llama.cpp matches its own (older) pin.
	st.Llama, st.LlamaMatch = "version: 12774 (1715275)", true
	if err := memberLlamaProblem(st); err == nil || !strings.Contains(err.Error(), "update Caravan") {
		t.Errorf("older member's llama.cpp: %v", err)
	}
	st.Llama = "version: 1.1.1-dev (build 13017, commit " + llamacpp.Commit + "4e)"
	if err := memberLlamaProblem(st); err != nil {
		t.Errorf("matching member refused: %v", err)
	}
}

func TestOpenAIEnv(t *testing.T) {
	got := map[string]string{}
	for _, v := range openaiEnv() {
		got[v.Name] = v.Value
	}
	want := "http://" + apiAddr() + "/v1"
	if got["OPENAI_BASE_URL"] != want || got["OPENAI_API_BASE"] != want || got["OPENAI_API_KEY"] == "" {
		t.Errorf("%v", got)
	}
}
