// Package netinfo finds the LAN interfaces Caravan may use and describes
// their links.
package netinfo

import (
	"net"
	"net/netip"
)

// Iface is one IPv4 address on a usable LAN interface.
type Iface struct {
	Name   string
	Prefix netip.Prefix // address and subnet, e.g. 192.168.1.10/24
}

// IsLAN reports whether addr is a private or link-local IPv4 address: the
// only addresses Caravan talks to. Link-local (169.254/16) covers direct
// Thunderbolt cables without DHCP.
func IsLAN(addr netip.Addr) bool {
	addr = addr.Unmap()
	return addr.Is4() && (addr.IsPrivate() || addr.IsLinkLocalUnicast())
}

// LANInterfaces lists the up, non-loopback interfaces with a LAN IPv4
// address.
func LANInterfaces() ([]Iface, error) {
	ifs, err := net.Interfaces()
	if err != nil {
		return nil, err
	}
	var out []Iface
	for _, ifc := range ifs {
		if ifc.Flags&net.FlagUp == 0 || ifc.Flags&net.FlagLoopback != 0 {
			continue
		}
		addrs, err := ifc.Addrs()
		if err != nil {
			continue
		}
		for _, a := range addrs {
			ipn, ok := a.(*net.IPNet)
			if !ok {
				continue
			}
			ip, ok := netip.AddrFromSlice(ipn.IP)
			if !ok {
				continue
			}
			ip = ip.Unmap()
			ones, _ := ipn.Mask.Size()
			if IsLAN(ip) {
				out = append(out, Iface{Name: ifc.Name, Prefix: netip.PrefixFrom(ip, ones)})
			}
		}
	}
	return out, nil
}

// InterfaceFor returns the LAN interface that owns ip, if any.
func InterfaceFor(ip netip.Addr) (Iface, bool) {
	ifs, err := LANInterfaces()
	if err != nil {
		return Iface{}, false
	}
	ip = ip.Unmap()
	for _, ifc := range ifs {
		if ifc.Prefix.Addr() == ip {
			return ifc, true
		}
	}
	return Iface{}, false
}

// Broadcast returns the subnet's IPv4 broadcast address.
func Broadcast(p netip.Prefix) netip.Addr {
	a := p.Addr().As4()
	bits := p.Bits()
	for i := 0; i < 4; i++ {
		for b := 0; b < 8; b++ {
			if i*8+b >= bits {
				a[i] |= 0x80 >> b
			}
		}
	}
	return netip.AddrFrom4(a)
}

// Hosts lists the host addresses in p (no network or broadcast address),
// skipping p's own address. It returns nil for subnets larger than maxHosts,
// which are too big to scan one address at a time.
func Hosts(p netip.Prefix, maxHosts int) []netip.Addr {
	hostBits := 32 - p.Bits()
	if hostBits < 2 || hostBits > 30 || (1<<hostBits)-2 > maxHosts {
		return nil
	}
	self := p.Addr()
	first := p.Masked().Addr().Next()
	last := Broadcast(p)
	var out []netip.Addr
	for a := first; a.Less(last); a = a.Next() {
		if a != self {
			out = append(out, a)
		}
	}
	return out
}

// LinkInfo describes an interface's link: its kind (ethernet, wifi,
// thunderbolt or unknown) and speed in Mbit/s (0 if unknown).
func LinkInfo(name string) (kind string, speedMbps int) {
	return linkInfo(name)
}

// WarmLinks looks up the link of every LAN interface in the background, so
// the first status a member sends doesn't wait for it (slow on Windows).
func WarmLinks() {
	ifs, err := LANInterfaces()
	if err != nil {
		return
	}
	for _, ifc := range ifs {
		go LinkInfo(ifc.Name)
	}
}

// CableHint explains how to give a cable with no address one, for
// UnaddressedCables' ports, or "" if there are none.
func CableHint(ports []string) string {
	if len(ports) == 0 {
		return ""
	}
	p := ports[0]
	return "The cable on " + p + " has no address: nothing on it hands one out (a direct cable or a switch without a router),\n" +
		"  and Linux doesn't make one up. To let it pick one itself, as Windows and macOS do:\n" +
		"    nmcli connection add type ethernet ifname " + p + " con-name caravan-" + p + " ipv4.method link-local ipv6.method link-local\n" +
		"    nmcli connection up caravan-" + p + "\n" +
		"  Or give each machine a fixed address (user guide, docs/guide.md: \"Direct cable or switch without a router\")."
}
