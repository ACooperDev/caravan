//go:build !linux

package netinfo

// UnaddressedCables is empty off Linux: Windows and macOS give a cable
// without a router an address themselves (169.254.x.x).
func UnaddressedCables() []string { return nil }
