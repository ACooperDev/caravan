package main

import (
	"os"
	"os/exec"
	"strconv"
	"strings"
	"syscall"
)

// stopSignals stop a running model or member cleanly: Ctrl-C, and the
// console window closing (Go delivers that as SIGTERM).
var stopSignals = []os.Signal{os.Interrupt, syscall.SIGTERM}

func ignoreBrokenPipe() {}

// isLlamaServer checks a process is llama-server before Caravan stops it:
// the process number in the file may since have gone to another program.
func isLlamaServer(pid int) bool {
	out, err := exec.Command("tasklist", "/FI", "PID eq "+strconv.Itoa(pid), "/NH", "/FO", "CSV").Output()
	return err == nil && strings.HasPrefix(strings.ToLower(strings.TrimSpace(string(out))), `"llama-server.exe"`)
}
