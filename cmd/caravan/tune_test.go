package main

import (
	"bytes"
	"errors"
	"strings"
	"testing"

	"github.com/ACooperDev/caravan/internal/config"
)

// The table shows every setting tested and marks the fastest; the result is
// saved for that model and setup, and tuning is turned on so launches use it.
func TestSaveTune(t *testing.T) {
	old := config.Dir
	dir := t.TempDir()
	config.Dir = func() (string, error) { return dir, nil }
	defer func() { config.Dir = old }()

	st := &config.Leader{}
	// Qwen 4 on one machine (our measurements): 2 draft tokens fastest.
	r := func(n int, explain, edit float64) tuneResult {
		return tuneResult{Drafts: n, Explain: explain, Edit: edit, Tokens: 512 + 930, Seconds: 512/explain + 930/edit}
	}
	results := []tuneResult{r(0, 30.7, 30.3), r(1, 38.6, 44.3), r(2, 38.2, 48.2), {Drafts: 4, Err: errors.New("crashed")}}
	var out bytes.Buffer
	if err := saveTune(&out, st, "qwen4", "sha256-w", false, results); err != nil {
		t.Fatal(err)
	}
	s := out.String()
	if !strings.Contains(s, "MTP with 2 draft tokens") || !strings.Contains(s, "← fastest") || strings.Count(s, "← fastest") != 1 {
		t.Errorf("table:\n%s", s)
	}
	if !strings.Contains(s, "now use MTP with 2 draft tokens") {
		t.Errorf("saved line:\n%s", s)
	}
	if !st.IsMTPAuto("sha256-w") {
		t.Error("tuning not turned on")
	}
	if c := decideMTP(st, "sha256-w", false, 4, 0, false); c.Drafts != 2 {
		t.Errorf("a launch would use %d (%s)", c.Drafts, c.Note)
	}
	// Split was not tuned: still the first step of automatic tuning there.
	if c := decideMTP(st, "sha256-w", true, 4, 0, false); c.Drafts != 2 || !strings.Contains(c.Note, "trying") {
		t.Errorf("split: %+v", c)
	}
	// Without a result for MTP off, nothing to compare against.
	if err := saveTune(&out, &config.Leader{}, "m", "m", false, results[1:3]); err == nil {
		t.Error("saved without MTP off")
	}
}
