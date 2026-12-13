package netinfo

import (
	"net/netip"
	"testing"
)

func TestIsLAN(t *testing.T) {
	for s, want := range map[string]bool{
		"192.168.1.10": true,
		"10.1.2.3":     true,
		"172.20.0.1":   true,
		"169.254.10.1": true, // Thunderbolt link-local
		"8.8.8.8":      false,
		"127.0.0.1":    false,
		"fd00::1":      false, // IPv4 only for now
	} {
		if got := IsLAN(netip.MustParseAddr(s)); got != want {
			t.Errorf("IsLAN(%s) = %v, want %v", s, got, want)
		}
	}
}

func TestBroadcast(t *testing.T) {
	for p, want := range map[string]string{
		"192.168.1.10/24": "192.168.1.255",
		"10.0.5.1/22":     "10.0.7.255",
		"169.254.3.4/16":  "169.254.255.255",
		"192.168.1.1/30":  "192.168.1.3",
	} {
		if got := Broadcast(netip.MustParsePrefix(p)).String(); got != want {
			t.Errorf("Broadcast(%s) = %s, want %s", p, got, want)
		}
	}
}

func TestHosts(t *testing.T) {
	h := Hosts(netip.MustParsePrefix("192.168.1.10/24"), 1024)
	if len(h) != 253 { // 254 hosts minus ourselves
		t.Fatalf("got %d hosts, want 253", len(h))
	}
	if h[0].String() != "192.168.1.1" || h[len(h)-1].String() != "192.168.1.254" {
		t.Errorf("range %s..%s", h[0], h[len(h)-1])
	}
	for _, a := range h {
		if a.String() == "192.168.1.10" {
			t.Error("own address included")
		}
	}
	if Hosts(netip.MustParsePrefix("169.254.3.4/16"), 1024) != nil {
		t.Error("/16 should be too big to scan")
	}
}

func TestNeighborParsers(t *testing.T) {
	proc := `IP address       HW type     Flags       HW address            Mask     Device
192.168.1.20     0x1         0x2         aa:bb:cc:dd:ee:ff     *        eth0
192.168.1.9      0x1         0x0         00:00:00:00:00:00     *        eth0
192.168.1.1      0x1         0x2         11:22:33:44:55:66     *        wlan0
`
	if got := parseProcARP(proc, "eth0"); len(got) != 1 || got[0].String() != "192.168.1.20" {
		t.Errorf("parseProcARP = %v", got)
	}

	bsd := `? (192.168.1.10) at aa:bb:cc:dd:ee:ff on en7 ifscope [ethernet]
? (192.168.1.9) at (incomplete) on en7 ifscope [ethernet]
? (169.254.1.2) at 11:22:33:44:55:66 on bridge0 [bridge]
`
	if got := parseBSDARP(bsd, "en7"); len(got) != 1 || got[0].String() != "192.168.1.10" {
		t.Errorf("parseBSDARP = %v", got)
	}

	win := `
Interface: 192.168.1.10 --- 0x5
  Internet Address      Physical Address      Type
  192.168.1.1           11-22-33-44-55-66     dynamic
  192.168.1.20          aa-bb-cc-dd-ee-ff     dynamic
  192.168.1.255         ff-ff-ff-ff-ff-ff     static

Interface: 169.254.5.5 --- 0x9
  Internet Address      Physical Address      Type
  169.254.7.7           aa-aa-aa-aa-aa-aa     dynamic
`
	got := parseWindowsARP(win, netip.MustParseAddr("192.168.1.10"))
	if len(got) != 2 || got[1].String() != "192.168.1.20" {
		t.Errorf("parseWindowsARP = %v", got)
	}
}

func TestMacPortKind(t *testing.T) {
	out := `
Hardware Port: Wi-Fi
Device: en0
Ethernet Address: aa:bb:cc:dd:ee:ff

Hardware Port: USB 10/100/1000 LAN
Device: en7
Ethernet Address: 11:22:33:44:55:66

Hardware Port: Thunderbolt Bridge
Device: bridge0
Ethernet Address: N/A
`
	for dev, want := range map[string]string{"en0": "wifi", "en7": "ethernet", "bridge0": "thunderbolt", "en9": "unknown"} {
		if got := macPortKind(out, dev); got != want {
			t.Errorf("macPortKind(%s) = %s, want %s", dev, got, want)
		}
	}
}

func TestMacMediaSpeed(t *testing.T) {
	for out, want := range map[string]int{
		"\tmedia: autoselect (1000baseT <full-duplex>)\n":  1000,
		"\tmedia: autoselect (10Gbase-T <full-duplex>)\n":  10000,
		"\tmedia: autoselect (2500Base-T <full-duplex>)\n": 2500,
		"\tmedia: autoselect\n":                            0,
		"no media line":                                    0,
	} {
		if got := macMediaSpeed(out); got != want {
			t.Errorf("macMediaSpeed(%q) = %d, want %d", out, got, want)
		}
	}
}

func TestParseNetAdapter(t *testing.T) {
	for in, want := range map[string]struct {
		kind  string
		speed int
	}{
		`{"ReceiveLinkSpeed":1000000000,"PhysicalMediaType":"802.3","InterfaceDescription":"Intel(R) Ethernet Connection (11) I219-LM"}`: {"ethernet", 1000},
		`{"ReceiveLinkSpeed":2500000000,"PhysicalMediaType":"802.3","InterfaceDescription":"Realtek USB 2.5GbE Family Controller"}`:      {"ethernet", 2500},
		`{"ReceiveLinkSpeed":866700000,"PhysicalMediaType":"Native 802.11","InterfaceDescription":"Intel(R) Wi-Fi 6 AX201 160MHz"}`:      {"wifi", 866},
		`{"ReceiveLinkSpeed":10000000000,"PhysicalMediaType":"Unspecified","InterfaceDescription":"Thunderbolt(TM) Networking"}`:         {"thunderbolt", 10000},
		`not json`: {"unknown", 0},
	} {
		kind, speed := parseNetAdapter([]byte(in))
		if kind != want.kind || speed != want.speed {
			t.Errorf("parseNetAdapter(%s) = %s, %d; want %s, %d", in, kind, speed, want.kind, want.speed)
		}
	}
}
