package profile

import (
	"slices"
	"testing"
)

func TestTemplateEfforts(t *testing.T) {
	qwen4 := `{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}`
	if got := templateEfforts(qwen4); !slices.Equal(got, []string{"xhigh", "high", "low"}) {
		t.Errorf("qwen4: %v", got)
	}
	if got := templateEfforts(`{%- if enable_thinking -%}`); got != nil {
		t.Errorf("no levels: %v", got)
	}
}
