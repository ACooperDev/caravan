package netinfo

import (
	"net/netip"
	"strings"
)

// Neighbors lists the IPv4 addresses this machine has recently exchanged
// packets with on the interface (its ARP table). After a discovery
// broadcast, members that answered show up here even if a firewall dropped
// their reply, so the leader can contact them directly.
func Neighbors(ifc Iface) []netip.Addr {
	return neighbors(ifc)
}

// parseProcARP reads Linux /proc/net/arp:
//
//	IP address       HW type     Flags       HW address            Mask     Device
//	192.168.1.20     0x1         0x2         aa:bb:cc:dd:ee:ff     *        eth0
func parseProcARP(s, device string) []netip.Addr {
	var out []netip.Addr
	for _, line := range strings.Split(s, "\n")[1:] {
		f := strings.Fields(line)
		if len(f) < 6 || f[5] != device || f[2] == "0x0" || f[3] == "00:00:00:00:00:00" {
			continue
		}
		if a, err := netip.ParseAddr(f[0]); err == nil {
			out = append(out, a)
		}
	}
	return out
}

// parseBSDARP reads macOS `arp -an` output:
//
//	? (192.168.1.10) at aa:bb:cc:dd:ee:ff on en7 ifscope [ethernet]
//	? (192.168.1.9) at (incomplete) on en7 ifscope [ethernet]
func parseBSDARP(s, device string) []netip.Addr {
	var out []netip.Addr
	for _, line := range strings.Split(s, "\n") {
		f := strings.Fields(line)
		if len(f) < 6 || f[2] != "at" || f[3] == "(incomplete)" || f[4] != "on" || f[5] != device {
			continue
		}
		ip := strings.Trim(f[1], "()")
		if a, err := netip.ParseAddr(ip); err == nil {
			out = append(out, a)
		}
	}
	return out
}

// parseWindowsARP reads Windows `arp -a` output, which groups entries by
// the local interface address:
//
//	Interface: 192.168.1.10 --- 0x5
//	  Internet Address      Physical Address      Type
//	  192.168.1.20          aa-bb-cc-dd-ee-ff     dynamic
func parseWindowsARP(s string, local netip.Addr) []netip.Addr {
	var out []netip.Addr
	inSection := false
	for _, line := range strings.Split(s, "\n") {
		f := strings.Fields(line)
		if len(f) >= 2 && f[0] == "Interface:" {
			a, err := netip.ParseAddr(f[1])
			inSection = err == nil && a == local
			continue
		}
		if !inSection || len(f) < 3 || f[2] != "dynamic" {
			continue
		}
		if a, err := netip.ParseAddr(f[0]); err == nil {
			out = append(out, a)
		}
	}
	return out
}
