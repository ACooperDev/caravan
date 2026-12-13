package main

import (
	"strings"
	"testing"

	"github.com/ACooperDev/caravan/internal/config"
)

// Without tuning, a launch uses the model's draft_num_predict (2 if it sets
// none). Flags win for one launch.
func TestDecideMTPUsesTheModelsSetting(t *testing.T) {
	st := &config.Leader{}
	cases := []struct {
		modelDrafts, force int
		off                bool
		want               int
		note               string
	}{
		{4, 0, false, 4, "the model's draft_num_predict"},
		{0, 0, false, 0, "draft_num_predict is 0"},
		{-1, 0, false, 2, "sets no draft_num_predict"},
		{4, 1, false, 1, "--draft"},
		{4, 0, true, 0, "--no-draft"},
	}
	for _, c := range cases {
		got := decideMTP(st, "m", true, c.modelDrafts, c.force, c.off)
		if got.Drafts != c.want || !strings.Contains(got.Note, c.note) {
			t.Errorf("%+v: got %+v", c, got)
		}
	}
	if msg := recordMTP(st, "m", true, 4, 500, 30); msg != "" || len(st.MTPSpeeds) != 0 {
		t.Error("nothing is measured unless tuning is on")
	}
}

// Tuning tries 2, then off, then 4 (if 2 beat off) or 1 (if it didn't),
// and keeps the fastest; one machine and a split are tuned separately.
func TestTuneMTP(t *testing.T) {
	st := &config.Leader{}
	st.SetMTPAuto("qwen4", true)
	// Measure a setting with three 500-token replies at tokS.
	measure := func(split bool, drafts int, tokS float64) string {
		var msg string
		for i := 0; i < 3; i++ {
			msg = recordMTP(st, "qwen4", split, drafts, 500, tokS)
		}
		return msg
	}
	step := func(split bool, want int) {
		t.Helper()
		if c := decideMTP(st, "qwen4", split, 4, 0, false); c.Drafts != want {
			t.Fatalf("split=%v: launch uses %d, want %d (%s)", split, c.Drafts, want, c.Note)
		}
	}
	// Split (Qwen 4 with the Dell): off wins.
	step(true, 2)
	if msg := measure(true, 2, 27.3); !strings.Contains(msg, "next launch of this model tries MTP off") {
		t.Errorf("after 2: %q", msg)
	}
	step(true, 0)
	if msg := measure(true, 0, 32.7); !strings.Contains(msg, "tries MTP with 1 draft token") {
		t.Errorf("after off: %q", msg)
	}
	step(true, 1)
	if msg := measure(true, 1, 28.7); !strings.Contains(msg, "now use MTP off") {
		t.Errorf("after 1: %q", msg)
	}
	step(true, 0)

	// On one machine: 2 beats off, 4 doesn't beat 2.
	step(false, 2)
	measure(false, 2, 38.2)
	measure(false, 0, 30.7)
	step(false, 4)
	if msg := measure(false, 4, 30.7); !strings.Contains(msg, "now use MTP with 2 draft tokens") {
		t.Errorf("alone: %q", msg)
	}
	step(false, 2)

	// A count barely faster than off isn't worth it.
	speeds := map[int]*config.Speed{
		2: {Replies: 3, Tokens: 1500, Seconds: 1500 / 32.5},
		0: {Replies: 3, Tokens: 1500, Seconds: 1500 / 32.0},
		4: {Replies: 3, Tokens: 1500, Seconds: 1500 / 31.0},
	}
	if n, done := config.TuneMTP(speeds); !done || n != 0 {
		t.Errorf("2%% faster than off: got %d, done %v", n, done)
	}
}

// Tuning saved under a model's name moves to its weights, keeping what's
// already saved there.
func TestMigrateMTP(t *testing.T) {
	st := &config.Leader{}
	st.SetMTPAuto("qwen4", true)
	for n, tokS := range map[int]float64{0: 30.9, 1: 30.3, 2: 29.3, 4: 23.9} {
		st.MTPSpeedsFor("qwen4", true)[n] = &config.Speed{Replies: 3, Tokens: 1441, Seconds: 1441 / tokS}
	}
	if !st.MigrateMTP("qwen4", "sha256-w") {
		t.Fatal("nothing moved")
	}
	if st.IsMTPAuto("qwen4") || st.MTPSpeeds[config.MTPKey("qwen4", true)] != nil {
		t.Error("the old name is still there")
	}
	if c := decideMTP(st, "sha256-w", true, 4, 0, false); c.Drafts != 0 || !strings.Contains(c.Note, "fastest measured") {
		t.Errorf("after moving: %+v", c)
	}
	if st.MigrateMTP("qwen4", "sha256-w") || st.MigrateMTP("variant", "sha256-w") {
		t.Error("moved twice")
	}
	// Another name with the same weights doesn't replace it.
	st.MTPSpeedsFor("variant", true)[0] = &config.Speed{Replies: 3, Tokens: 1, Seconds: 1}
	st.MigrateMTP("variant", "sha256-w")
	if len(st.MTPSpeedsFor("sha256-w", true)) != 4 {
		t.Error("replaced the saved speeds")
	}
}
