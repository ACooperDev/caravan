package netinfo

import (
	"os/exec"
	"strings"
)

// ActiveFirewall names the firewall that's on, of those that drop
// connections silently (ufw, firewalld), or "". It asks systemd, which
// needs no root.
func ActiveFirewall() string {
	for _, fw := range []string{"ufw", "firewalld"} {
		out, _ := exec.Command("systemctl", "is-active", fw).Output()
		if strings.TrimSpace(string(out)) == "active" {
			return fw
		}
	}
	return ""
}
