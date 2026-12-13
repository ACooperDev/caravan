package netinfo

import (
	"net/netip"
	"strings"
	"testing"
)

func TestFirewallHint(t *testing.T) {
	nets := []netip.Prefix{netip.MustParsePrefix("192.168.50.7/24"), netip.MustParsePrefix("192.168.50.9/24")}
	if FirewallHint("", nets, 50051, 50052) != "" {
		t.Error("hint without a firewall")
	}
	ufw := FirewallHint("ufw", nets, 50051, 50052)
	if strings.Count(ufw, "sudo ufw") != 2 {
		t.Errorf("one network twice:\n%s", ufw)
	}
	for _, want := range []string{"sudo ufw allow from 192.168.50.0/24 to any port 50051\n", "port 50052 proto tcp"} {
		if !strings.Contains(ufw, want) {
			t.Errorf("ufw hint lacks %q:\n%s", want, ufw)
		}
	}
	fd := FirewallHint("firewalld", nets, 50051, 50052)
	if strings.Count(fd, "--add-rich-rule") != 3 || !strings.Contains(fd, "source address=192.168.50.0/24 port port=50051 protocol=udp") || !strings.HasSuffix(fd, "--reload") {
		t.Errorf("firewalld hint:\n%s", fd)
	}
}
