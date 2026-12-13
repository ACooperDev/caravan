package netinfo

import (
	"net"
	"os"
	"path/filepath"
	"strings"
)

// UnaddressedCables lists wired ports with a cable plugged in but no IPv4
// address: on a direct cable or a switch without a router, nothing hands
// one out, and Linux (unlike Windows and macOS) doesn't make one up.
func UnaddressedCables() []string {
	dirs, _ := filepath.Glob("/sys/class/net/*")
	var out []string
	for _, d := range dirs {
		name := filepath.Base(d)
		if !exists(filepath.Join(d, "device")) || exists(filepath.Join(d, "wireless")) {
			continue // virtual, or wifi
		}
		if b, err := os.ReadFile(filepath.Join(d, "carrier")); err != nil || strings.TrimSpace(string(b)) != "1" {
			continue // no cable, or the port is off
		}
		if !hasIPv4(name) {
			out = append(out, name)
		}
	}
	return out
}

func hasIPv4(name string) bool {
	ifc, err := net.InterfaceByName(name)
	if err != nil {
		return true // can't tell: don't complain
	}
	addrs, _ := ifc.Addrs()
	for _, a := range addrs {
		if ipn, ok := a.(*net.IPNet); ok && ipn.IP.To4() != nil {
			return true
		}
	}
	return false
}

func exists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}
