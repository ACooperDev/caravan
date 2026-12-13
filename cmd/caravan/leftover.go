package main

import (
	"context"
	"fmt"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"time"

	"github.com/ACooperDev/caravan/internal/launch"
)

// stopContext ends when the user stops Caravan: Ctrl-C, "caravan stop", or
// closing the terminal window. Caravan then stops llama-server and the
// members' RPC servers, so nothing is left holding GPU memory.
func stopContext() (context.Context, context.CancelFunc) {
	ignoreBrokenPipe()
	return signal.NotifyContext(context.Background(), stopSignals...)
}

// stopLeftover stops a llama-server that an earlier Caravan left running
// (it was killed, or the computer slept through its cleanup). Such a model
// holds GPU memory but has no API in front of it, so nothing can use it.
// A model another "caravan" is still running is left alone.
func stopLeftover() {
	path, err := launch.PIDPath()
	if err != nil {
		return
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return
	}
	if pid := leaderPID(); pid > 0 && pid != os.Getpid() && processAlive(pid) {
		return // its own model: "caravan stop" stops it
	}
	pid, _ := strconv.Atoi(strings.TrimSpace(string(b)))
	if pid > 0 && processAlive(pid) && isLlamaServer(pid) {
		fmt.Printf("Stopping a model an earlier Caravan left running (llama-server, process %d)…\n", pid)
		stopProcess(pid)
		for i := 0; i < 20 && processAlive(pid); i++ {
			time.Sleep(500 * time.Millisecond)
		}
		if p, err := os.FindProcess(pid); err == nil && processAlive(pid) {
			p.Kill()
		}
	}
	os.Remove(path)
}

// leaderPID is the process running a model, from the PID file, or 0.
func leaderPID() int {
	p, err := pidPath()
	if err != nil {
		return 0
	}
	b, err := os.ReadFile(p)
	if err != nil {
		return 0
	}
	pid, _ := strconv.Atoi(strings.TrimSpace(string(b)))
	return pid
}
