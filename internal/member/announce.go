package member

import (
	"context"
	"net"
	"net/netip"
	"syscall"
	"time"

	"github.com/ACooperDev/caravan/internal/discovery"
	"github.com/ACooperDev/caravan/internal/netinfo"
)

// announce sends this member's mDNS announcement out of each LAN interface,
// after a leader's broadcast: a leader whose firewall drops the direct
// reply still hears it (see discovery.Announcement). At most once a second.
func (s *Server) announce() {
	s.mu.Lock()
	if time.Since(s.lastAnnounce) < time.Second {
		s.mu.Unlock()
		return
	}
	s.lastAnnounce = time.Now()
	id := s.State.ID
	s.mu.Unlock()

	ifs, err := netinfo.LANInterfaces()
	if err != nil {
		return
	}
	packet := discovery.Announcement(id)
	for _, ifc := range ifs {
		sendMulticast(ifc.Prefix.Addr(), packet)
	}
}

// sendMulticast sends a packet to the mDNS group out of the interface that
// owns from. Without IP_MULTICAST_IF, the system would pick one interface
// for multicast (often wifi), not the cable the leader is on.
func sendMulticast(from netip.Addr, packet []byte) {
	ip := from.As4()
	lc := net.ListenConfig{Control: func(_, _ string, c syscall.RawConn) error {
		var serr error
		if err := c.Control(func(fd uintptr) { serr = setMulticastIf(fd, ip) }); err != nil {
			return err
		}
		return serr
	}}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	conn, err := lc.ListenPacket(ctx, "udp4", net.JoinHostPort(from.String(), "0"))
	if err != nil {
		return
	}
	defer conn.Close()
	conn.WriteTo(packet, discovery.MDNSGroup)
}
