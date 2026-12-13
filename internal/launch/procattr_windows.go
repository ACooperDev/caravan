package launch

import (
	"os/exec"
	"syscall"
)

// detach starts llama-server in its own process group, so Ctrl-C in the
// console reaches only Caravan, which then stops it in order.
func detach(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{CreationFlags: syscall.CREATE_NEW_PROCESS_GROUP}
}
