//go:build !windows

package main

import (
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
)

// stopSignals stop a running model or member cleanly: Ctrl-C, "caravan
// stop" or kill (SIGTERM), and the terminal window closing (SIGHUP).
var stopSignals = []os.Signal{os.Interrupt, syscall.SIGTERM, syscall.SIGHUP}

// ignoreBrokenPipe keeps Caravan alive to clean up when its output goes
// nowhere (e.g. "caravan launch | head" after head exits): writes then fail
// quietly instead of killing it and leaving llama-server running.
func ignoreBrokenPipe() { signal.Ignore(syscall.SIGPIPE) }

// isLlamaServer checks a process is llama-server before Caravan stops it:
// the process number in the file may since have gone to another program.
func isLlamaServer(pid int) bool {
	out, err := exec.Command("ps", "-p", strconv.Itoa(pid), "-o", "comm=").Output()
	return err == nil && filepath.Base(strings.TrimSpace(string(out))) == "llama-server"
}
