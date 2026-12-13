//go:build !windows

package main

import "syscall"

func processAlive(pid int) bool { return syscall.Kill(pid, 0) == nil }

// stopProcess asks the running leader to stop cleanly (it stops its members).
func stopProcess(pid int) error { return syscall.Kill(pid, syscall.SIGTERM) }
