package profile

import (
	"strings"
	"testing"
)

func TestProblemTooNew(t *testing.T) {
	p := &Profile{Arch: "qwen4exp", LoadError: "error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'"}
	if got := p.Problem(); !strings.Contains(got, "newer Caravan") || strings.Contains(got, "Hugging Face") {
		t.Errorf("tokenizer llama.cpp doesn't know: %q", got)
	}
	if p.ProblemLabel() != "not supported" {
		t.Errorf("label %q", p.ProblemLabel())
	}
	// Any other load failure still points at the file.
	p.LoadError = "tensor 'blk.0.ffn_down.weight' data is not within the file bounds"
	if got := p.Problem(); !strings.Contains(got, "Hugging Face") || p.ProblemLabel() != "won't load" {
		t.Errorf("broken file: %q, %q", got, p.ProblemLabel())
	}
}
