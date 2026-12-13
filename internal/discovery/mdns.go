package discovery

import (
	"context"
	"encoding/binary"
	"net"
	"net/netip"
	"strings"
	"time"

	"github.com/ACooperDev/caravan/internal/netinfo"
)

// mDNS lets members be found where the leader can't try every address (a
// direct cable or a switch without a router, where machines make up
// 169.254.x.x addresses; big networks) even when the leader's firewall
// drops the replies to its broadcast. A member that hears the broadcast
// also announces itself to the mDNS multicast group, which firewalls let
// in by default (ufw: "allow MULTICAST mDNS for service discovery"), and
// the leader then contacts it over TCP (outgoing, so allowed).
//
// The announcement is a proper mDNS response, one TXT record named
// <member id>._caravan._tcp.local, so Bonjour, Avahi and other listeners on
// the group ignore it cleanly.

// MDNSGroup is the mDNS multicast group and port.
var MDNSGroup = &net.UDPAddr{IP: net.IPv4(224, 0, 0, 251), Port: 5353}

const mdnsService = "_caravan._tcp.local"

// Announcement is the mDNS packet a member sends: a response (no question)
// with one TXT record, <id>._caravan._tcp.local, "caravan=1".
func Announcement(id string) []byte {
	b := make([]byte, 12, 128)
	binary.BigEndian.PutUint16(b[2:], 0x8400) // response, authoritative
	binary.BigEndian.PutUint16(b[6:], 1)      // one answer
	for _, label := range strings.Split(id+"."+mdnsService, ".") {
		if len(label) == 0 || len(label) > 63 {
			label = "x" // an ID never has dots or 64+ characters; keep it valid anyway
		}
		b = append(b, byte(len(label)))
		b = append(b, label...)
	}
	b = append(b, 0)
	b = binary.BigEndian.AppendUint16(b, 16)     // TXT
	b = binary.BigEndian.AppendUint16(b, 0x8001) // IN, cache flush
	b = binary.BigEndian.AppendUint32(b, 120)    // TTL, seconds
	txt := "caravan=1"
	b = binary.BigEndian.AppendUint16(b, uint16(1+len(txt)))
	b = append(b, byte(len(txt)))
	return append(b, txt...)
}

// IsAnnouncement reports whether an mDNS packet is a member's
// announcement: a response whose first answer is named
// <something>._caravan._tcp.local.
func IsAnnouncement(b []byte) bool {
	if len(b) < 12 || b[2]&0x80 == 0 || binary.BigEndian.Uint16(b[4:]) != 0 || binary.BigEndian.Uint16(b[6:]) == 0 {
		return false // not a response, or it has questions, or no answers
	}
	var labels []string
	for i := 12; ; {
		if i >= len(b) {
			return false
		}
		n := int(b[i])
		if n == 0 {
			break
		}
		if n > 63 || i+1+n > len(b) { // compression pointers aren't used by members
			return false
		}
		labels = append(labels, string(b[i+1:i+1+n]))
		i += 1 + n
	}
	return len(labels) == 4 && strings.EqualFold(strings.Join(labels[1:], "."), mdnsService)
}

// listenMDNS reports the senders of member announcements heard on one
// interface until the deadline. It returns at once if the group can't be
// joined there (e.g. no multicast on that interface).
func listenMDNS(ctx context.Context, ifc netinfo.Iface, deadline time.Time, found func(netip.Addr)) {
	ni, err := net.InterfaceByName(ifc.Name)
	if err != nil {
		return
	}
	conn, err := net.ListenMulticastUDP("udp4", ni, MDNSGroup)
	if err != nil {
		return
	}
	defer conn.Close()
	conn.SetReadDeadline(deadline)
	go func() {
		<-ctx.Done()
		conn.Close()
	}()
	buf := make([]byte, 9000)
	for {
		n, from, err := conn.ReadFromUDP(buf)
		if err != nil {
			return // deadline or closed
		}
		if a := from.AddrPort().Addr().Unmap(); netinfo.IsLAN(a) && IsAnnouncement(buf[:n]) {
			found(a)
		}
	}
}
