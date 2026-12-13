package netinfo

import (
	"fmt"
	"net/netip"
	"strings"
)

// FirewallHint explains how to let leaders through a Linux firewall that
// drops their connections silently (ufw, firewalld), for a member on the
// given networks; "" for no firewall. port is discovery and status (UDP and
// TCP), rpcPort carries the model.
func FirewallHint(firewall string, nets []netip.Prefix, port, rpcPort int) string {
	if firewall == "" {
		return ""
	}
	var b strings.Builder
	fmt.Fprintf(&b, "%s is on here. It drops leaders' connections without asking, so no leader finds this machine\n", firewall)
	fmt.Fprintf(&b, "until ports %d and %d are open to your network. If you haven't opened them yet:\n", port, rpcPort)
	seen := map[netip.Prefix]bool{} // wifi and a cable on one network
	for _, n := range nets {
		n = n.Masked()
		if seen[n] {
			continue
		}
		seen[n] = true
		switch firewall {
		case "ufw":
			fmt.Fprintf(&b, "    sudo ufw allow from %s to any port %d\n", n, port)
			fmt.Fprintf(&b, "    sudo ufw allow from %s to any port %d proto tcp\n", n, rpcPort)
		case "firewalld":
			for _, p := range []string{fmt.Sprintf("%d protocol=tcp", port), fmt.Sprintf("%d protocol=udp", port), fmt.Sprintf("%d protocol=tcp", rpcPort)} {
				fmt.Fprintf(&b, "    sudo firewall-cmd --permanent --add-rich-rule='rule family=ipv4 source address=%s port port=%s accept'\n", n, p)
			}
		}
	}
	if firewall == "firewalld" {
		b.WriteString("    sudo firewall-cmd --reload\n")
	}
	return strings.TrimRight(b.String(), "\n")
}
