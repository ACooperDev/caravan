package config

import (
	"slices"
	"testing"
)

func testLeader() *Leader {
	return &Leader{
		Members: map[string]PairedMember{
			"MAC1":  {Name: "Macbook-Air.local"},
			"DELL1": {Name: "DESKTOP-ABC"},
			"DELL2": {Name: "desktop-abc2"},
		},
		Selected: []string{"MAC1", "DELL1"},
	}
}

func TestFindMember(t *testing.T) {
	l := testLeader()
	for query, want := range map[string]string{
		"MAC1":              "MAC1",  // ID
		"macbook-air.local": "MAC1",  // name, case ignored
		"macbook":           "MAC1",  // unique start of a name
		"desktop-abc":       "DELL1", // exact name wins over a longer one
		"DESKTOP-ABC2":      "DELL2",
	} {
		got, err := l.FindMember(query)
		if err != nil || got != want {
			t.Errorf("FindMember(%q) = %q, %v; want %q", query, got, err, want)
		}
	}
	for _, query := range []string{"desk", "nothing", ""} {
		if got, err := l.FindMember(query); err == nil {
			t.Errorf("FindMember(%q) = %q; want an error", query, got)
		}
	}
}

func TestForget(t *testing.T) {
	l := testLeader()
	l.Forget("MAC1")
	if _, ok := l.Members["MAC1"]; ok {
		t.Error("MAC1 still paired")
	}
	if !slices.Equal(l.Selected, []string{"DELL1"}) {
		t.Errorf("Selected = %v, want [DELL1]", l.Selected)
	}
	if len(l.Members) != 2 {
		t.Errorf("%d members left, want 2", len(l.Members))
	}
}
