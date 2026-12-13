//go:build !windows

package launch

import (
	"os/exec"
	"syscall"
)

// detach puts llama-server in its own process group, so Ctrl-C in the
// terminal reaches only Caravan, which then stops it in order.
func detach(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	dieWithParent(cmd.SysProcAttr)
}
