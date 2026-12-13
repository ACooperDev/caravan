package main

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/ACooperDev/caravan/internal/config"
	"github.com/ACooperDev/caravan/internal/launch"
	"github.com/ACooperDev/caravan/internal/ollama"
)

// A member that drops out of a running model: the model runs again without
// it, at the same context, for as long as it fits.
func TestLaunchAgainWithoutDroppedMember(t *testing.T) {
	old := relaunch
	defer func() { relaunch = old }()
	dropped := func(id string, loaded bool) error {
		return &launch.DroppedError{Who: id + " (gone)", IDs: []string{id}, Context: 131072, Loaded: loaded}
	}
	noFit := errors.New("a 128k context doesn't fit")
	for _, c := range []struct {
		name    string
		first   error
		opt     launchOptions
		results []error // what each relaunch returns
		calls   int
		want    string // in the final error; "" = nil
	}{
		{"stopped by the user", nil, launchOptions{}, nil, 0, ""},
		{"runs again, then stopped", dropped("dell", true), launchOptions{}, []error{nil}, 1, ""},
		{"doesn't fit without it", dropped("dell", true), launchOptions{}, []error{noFit}, 1, "can't run without dell (gone): a 128k context doesn't fit"},
		{"a second member drops too", dropped("dell", true), launchOptions{}, []error{dropped("mac", true), nil}, 2, ""},
		{"while loading: no", dropped("dell", false), launchOptions{}, nil, 0, "dell (gone) dropped out"},
		{"with --on: no", dropped("dell", true), launchOptions{On: "dell"}, nil, 0, "dell (gone) dropped out"},
		{"unknown member: no", &launch.DroppedError{Who: "a member", Loaded: true}, launchOptions{}, nil, 0, "a member dropped out"},
	} {
		var calls []launchOptions
		relaunch = func(_ context.Context, _ *config.Leader, _ ollama.Model, opt launchOptions) error {
			calls = append(calls, opt)
			return c.results[len(calls)-1]
		}
		err := launchAgainIfNeeded(context.Background(), &config.Leader{}, ollama.Model{}, c.opt, c.first)
		if len(calls) != c.calls {
			t.Errorf("%s: %d relaunches, want %d", c.name, len(calls), c.calls)
		}
		if (err == nil) != (c.want == "") || err != nil && !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: err = %v, want %q", c.name, err, c.want)
		}
		for i, opt := range calls {
			if opt.Context != 131072 || len(opt.Exclude) != i+1 || opt.Exclude[0] != "dell" {
				t.Errorf("%s: relaunch %d with %+v", c.name, i, opt)
			}
		}
	}
}

func TestWifiNote(t *testing.T) {
	ms := time.Millisecond
	for _, c := range []struct {
		member, via string
		ping        time.Duration
		want        string // "" = no note
	}{
		{"ethernet", "ethernet", ms / 2, ""},
		{"", "", ms / 2, ""},
		{"wifi", "ethernet", ms, "dell is on wifi"},
		{"ethernet", "wifi", 4 * ms, "over its wifi"},
		{"ethernet", "ethernet", 6 * ms, "answers in 6ms, which looks like wifi"},
		{"thunderbolt", "thunderbolt", 300 * time.Microsecond, ""},
	} {
		got := wifiNote("dell", c.member, c.via, c.ping)
		if (got == "") != (c.want == "") || !strings.Contains(got, c.want) {
			t.Errorf("%s/%s %s: %q, want %q", c.member, c.via, c.ping, got, c.want)
		}
	}
}
