package launch

import "syscall"

// dieWithParent has Linux stop llama-server if Caravan dies without
// cleaning up (e.g. kill -9), so it never holds the GPU on its own.
func dieWithParent(a *syscall.SysProcAttr) { a.Pdeathsig = syscall.SIGTERM }
