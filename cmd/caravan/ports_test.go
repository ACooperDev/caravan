package main

import (
	"net"
	"strconv"
	"strings"
	"testing"

	"github.com/ACooperDev/caravan/internal/config"
)

// --port is saved and used for the API address; 8080 is the default and
// isn't stored.
func TestAPIPort(t *testing.T) {
	dir := t.TempDir()
	old := config.Dir
	config.Dir = func() (string, error) { return dir, nil }
	defer func() { config.Dir = old }()

	if got := apiAddr(); got != "127.0.0.1:8080" {
		t.Fatalf("default: %s", got)
	}
	st := &config.Leader{}
	if err := setAPIPort(st, 9000); err != nil {
		t.Fatal(err)
	}
	if got := apiAddr(); got != "127.0.0.1:9000" {
		t.Errorf("after --port 9000: %s", got)
	}
	if err := setAPIPort(st, 8080); err != nil || st.APIPort != 0 || apiAddr() != "127.0.0.1:8080" {
		t.Errorf("back to the default: %d, %s, %v", st.APIPort, apiAddr(), err)
	}
	if err := setAPIPort(st, 70000); err == nil {
		t.Error("70000 accepted")
	}

	// A port another program holds is reported before anything loads.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Skip(err)
	}
	defer ln.Close()
	busy := ln.Addr().(*net.TCPAddr).Port
	setAPIPort(st, busy)
	if err := checkAPIPort(); err == nil || !strings.Contains(err.Error(), "in use by another program") || !strings.Contains(err.Error(), strconv.Itoa(busy)) {
		t.Errorf("busy port: %v", err)
	}
	if p, err := freePort(); err != nil || p == 0 {
		t.Errorf("freePort: %d %v", p, err)
	}
}
