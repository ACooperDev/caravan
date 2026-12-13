package netinfo

import (
	"encoding/json"
	"strconv"
	"strings"
)

// macPortKind finds device in `networksetup -listallhardwareports` output and
// classifies its hardware port.
func macPortKind(out, device string) string {
	var port string
	for _, line := range strings.Split(out, "\n") {
		line = strings.TrimSpace(line)
		if v, ok := strings.CutPrefix(line, "Hardware Port: "); ok {
			port = v
		} else if v, ok := strings.CutPrefix(line, "Device: "); ok && v == device {
			p := strings.ToLower(port)
			switch {
			case strings.Contains(p, "wi-fi"), strings.Contains(p, "airport"):
				return "wifi"
			case strings.Contains(p, "thunderbolt"):
				return "thunderbolt"
			case strings.Contains(p, "ethernet"), strings.Contains(p, "lan"):
				return "ethernet"
			}
			return "unknown"
		}
	}
	return "unknown"
}

// macMediaSpeed reads the speed from ifconfig's media line, e.g.
// "media: autoselect (1000baseT <full-duplex>)" gives 1000 and
// "(10Gbase-T ...)" gives 10000.
func macMediaSpeed(out string) int {
	for _, line := range strings.Split(out, "\n") {
		_, media, ok := strings.Cut(strings.TrimSpace(line), "media: ")
		if !ok {
			continue
		}
		open := strings.Index(media, "(")
		if open < 0 {
			return 0
		}
		s := strings.ToLower(media[open+1:])
		i := strings.Index(s, "base")
		if i <= 0 {
			return 0
		}
		num, mult := s[:i], 1
		if strings.HasSuffix(num, "g") {
			num, mult = strings.TrimSuffix(num, "g"), 1000
		}
		v, err := strconv.Atoi(num)
		if err != nil {
			return 0
		}
		return v * mult
	}
	return 0
}

// parseNetAdapter reads PowerShell's Get-NetAdapter output (as JSON):
//
//	{"ReceiveLinkSpeed": 1000000000, "PhysicalMediaType": "802.3",
//	 "InterfaceDescription": "Intel(R) Ethernet Connection I219-LM"}
func parseNetAdapter(out []byte) (kind string, speedMbps int) {
	var a struct {
		ReceiveLinkSpeed     uint64
		PhysicalMediaType    string
		InterfaceDescription string
	}
	if json.Unmarshal(out, &a) != nil {
		return "unknown", 0
	}
	media, desc := strings.ToLower(a.PhysicalMediaType), strings.ToLower(a.InterfaceDescription)
	switch {
	case strings.Contains(desc, "thunderbolt"):
		kind = "thunderbolt"
	case strings.Contains(media, "802.11") || strings.Contains(desc, "wi-fi") || strings.Contains(desc, "wireless"):
		kind = "wifi"
	case strings.Contains(media, "802.3"):
		kind = "ethernet"
	default:
		kind = "unknown"
	}
	return kind, int(a.ReceiveLinkSpeed / 1_000_000)
}
