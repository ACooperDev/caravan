//go:build !linux && !windows

package launch

import "syscall"

// dieWithParent: only Linux can stop a child when its parent dies. On macOS
// a leftover llama-server is stopped by the next "caravan" instead.
func dieWithParent(*syscall.SysProcAttr) {}
