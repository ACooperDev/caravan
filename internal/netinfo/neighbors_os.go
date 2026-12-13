package netinfo

import (
	"net/netip"
	"os"
	"os/exec"
	"runtime"
)

func neighbors(ifc Iface) []netip.Addr {
	var all []netip.Addr
	switch runtime.GOOS {
	case "linux":
		b, err := os.ReadFile("/proc/net/arp")
		if err != nil {
			return nil
		}
		all = parseProcARP(string(b), ifc.Name)
	case "darwin":
		out, err := exec.Command("arp", "-an", "-i", ifc.Name).Output()
		if err != nil {
			return nil
		}
		all = parseBSDARP(string(out), ifc.Name)
	case "windows":
		out, err := exec.Command("arp", "-a").Output()
		if err != nil {
			return nil
		}
		all = parseWindowsARP(string(out), ifc.Prefix.Addr())
	}
	// Keep only addresses on this interface's subnet.
	var out []netip.Addr
	for _, a := range all {
		if ifc.Prefix.Contains(a) && a != ifc.Prefix.Addr() {
			out = append(out, a)
		}
	}
	return out
}
