//go:build !linux

package netinfo

// ActiveFirewall: Windows and macOS ask the user the first time, so
// there's nothing to explain.
func ActiveFirewall() string { return "" }
