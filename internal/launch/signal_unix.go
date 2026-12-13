//go:build !windows

package launch

import (
	"os"
	"syscall"
)

// interrupt asks a process to stop cleanly.
func interrupt(p *os.Process) { p.Signal(syscall.SIGINT) }
