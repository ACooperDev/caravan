package member

import (
	"os/exec"
	"syscall"
)

// dieWithParent has Linux stop ggml-rpc-server if "caravan join" dies
// without cleaning up (e.g. kill -9), so it never holds the GPU on its own.
func dieWithParent(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Pdeathsig: syscall.SIGTERM}
}
