package main

import (
	"fmt"
	"path/filepath"
	"strings"

	"github.com/ACooperDev/caravan/internal/config"
)

// MTP speculation guesses draft tokens ahead (draft_num_predict of them)
// and checks them in one pass. The best count differs a lot by model and
// setup: qwen3.6 is fastest with 4; Qwen 4 with 2 on
// one machine (48 tok/s on code edits, 30 with MTP off) but with MTP off
// when split (33 tok/s; 19 with 4). So a launch uses the model's own
// draft_num_predict, and Caravan can tune it per model when asked to.

// mtpChoice is the draft count a launch uses (0 = MTP off), and what to
// tell the user.
type mtpChoice struct {
	Drafts int
	Note   string
}

// decideMTP picks the draft count for a model with an MTP head: a flag for
// this launch first (--no-draft, --draft N), then tuning if the user turned
// it on for the model, else the model's draft_num_predict (modelDrafts; -1
// if it sets none). model is its weights ID (ollama.Model.WeightsID).
func decideMTP(state *config.Leader, model string, split bool, modelDrafts, forceDrafts int, forceOff bool) mtpChoice {
	switch {
	case forceOff:
		return mtpChoice{0, "MTP off (--no-draft)."}
	case forceDrafts > 0:
		return mtpChoice{forceDrafts, fmt.Sprintf("MTP with %d draft tokens (--draft).", forceDrafts)}
	}
	if !state.IsMTPAuto(model) {
		const tip = " Press s in the model list to let Caravan find the fastest setting."
		switch {
		case modelDrafts == 0:
			return mtpChoice{0, "MTP off (the model's draft_num_predict is 0)." + tip}
		case modelDrafts > 0:
			return mtpChoice{modelDrafts, fmt.Sprintf("MTP with %d draft tokens (the model's draft_num_predict).", modelDrafts) + tip}
		}
		return mtpChoice{config.DefaultMTPDrafts, fmt.Sprintf("MTP with %d draft tokens (the model sets no draft_num_predict).", config.DefaultMTPDrafts) + tip}
	}
	speeds := state.MTPSpeedsFor(model, split)
	n, done := config.TuneMTP(speeds)
	if done {
		return mtpChoice{n, fmt.Sprintf("%s: the fastest measured for this model %s (%s).", draftsLabel(n), where(split), summary(speeds))}
	}
	return mtpChoice{n, fmt.Sprintf("Tuning MTP for this model %s: trying %s this time.", where(split), draftsLabel(n))}
}

// recordMTP counts a reply's speed for the draft count in use, when the
// model is being tuned, and says when a step is complete. It returns what
// to print, or "".
func recordMTP(state *config.Leader, model string, split bool, drafts, tokens int, tokS float64) string {
	if !state.IsMTPAuto(model) {
		return ""
	}
	speeds := state.MTPSpeedsFor(model, split)
	if speeds[drafts] == nil {
		speeds[drafts] = &config.Speed{}
	}
	s := speeds[drafts]
	was := s.Measured()
	s.Add(tokens, tokS)
	if was || !s.Measured() {
		return ""
	}
	n, done := config.TuneMTP(speeds)
	if done {
		return fmt.Sprintf("Measured %s: %.1f tok/s. Tuning done: launches of this model %s now use %s (%s).",
			draftsLabel(drafts), s.TokS(), where(split), draftsLabel(n), summary(speeds))
	}
	return fmt.Sprintf("Measured %s: %.1f tok/s. The next launch of this model tries %s.", draftsLabel(drafts), s.TokS(), draftsLabel(n))
}

// draftsLabel: "MTP off" or "MTP with N draft tokens".
func draftsLabel(n int) string {
	switch n {
	case 0:
		return "MTP off"
	case 1:
		return "MTP with 1 draft token"
	}
	return fmt.Sprintf("MTP with %d draft tokens", n)
}

// summary lists the measured speeds, e.g. "off 32.7, 1: 28.7, 2: 27.3 tok/s".
func summary(speeds map[int]*config.Speed) string {
	s := ""
	for _, n := range []int{0, 1, 2, 3, 4} {
		if !speeds[n].Measured() {
			continue
		}
		if s != "" {
			s += ", "
		}
		if n == 0 {
			s += fmt.Sprintf("off %.1f", speeds[n].TokS())
		} else {
			s += fmt.Sprintf("%d: %.1f", n, speeds[n].TokS())
		}
	}
	return s + " tok/s"
}

func where(split bool) string {
	if split {
		return "split across machines"
	}
	return "on this PC"
}

// modelDrafts is the model's draft_num_predict, or -1 if it sets none.
func modelDrafts(params map[string]any) int {
	if v, ok := params["draft_num_predict"].(float64); ok && v >= 0 {
		return int(v)
	}
	return -1
}

// migrateMTP moves tuning saved under model names to their weights, which
// variants share. It saves the state if anything moved.
func migrateMTP(state *config.Leader) error {
	named := func(key string) bool { return !strings.HasPrefix(key, "sha256-") && !filepath.IsAbs(key) }
	old := false
	for _, k := range state.MTPAuto {
		old = old || named(k)
	}
	for k := range state.MTPSpeeds {
		old = old || named(k)
	}
	if !old {
		return nil
	}
	models, err := allModels()
	if err != nil {
		return nil // no models to match; the launch reports it
	}
	changed := false
	for _, m := range models {
		if m.Weights != "" && state.MigrateMTP(m.Name, m.WeightsID()) {
			changed = true
		}
	}
	if !changed {
		return nil
	}
	return config.SaveLeader(state)
}
