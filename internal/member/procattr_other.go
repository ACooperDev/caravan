//go:build !linux

package member

import "os/exec"

// dieWithParent: only Linux can stop a child when its parent dies.
// Elsewhere "caravan join" stops ggml-rpc-server when it's stopped or its
// window closes.
func dieWithParent(*exec.Cmd) {}
