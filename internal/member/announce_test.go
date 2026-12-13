package member

import (
	"net"
	"testing"
	"time"

	"github.com/ACooperDev/caravan/internal/discovery"
	"github.com/ACooperDev/caravan/internal/netinfo"
)

// The announcement goes out of the chosen interface to the mDNS group, and
// a listener on that interface hears it (looped back locally).
func TestSendMulticast(t *testing.T) {
	ifs, err := netinfo.LANInterfaces()
	if err != nil || len(ifs) == 0 {
		t.Skip("no LAN interface")
	}
	ifc := ifs[0]
	ni, err := net.InterfaceByName(ifc.Name)
	if err != nil || ni.Flags&net.FlagMulticast == 0 {
		t.Skip("no multicast on", ifc.Name)
	}
	conn, err := net.ListenMulticastUDP("udp4", ni, discovery.MDNSGroup)
	if err != nil {
		t.Skip("can't join the mDNS group:", err)
	}
	defer conn.Close()
	sendMulticast(ifc.Prefix.Addr(), discovery.Announcement("test-member"))
	conn.SetReadDeadline(time.Now().Add(3 * time.Second))
	buf := make([]byte, 9000)
	for {
		n, from, err := conn.ReadFromUDP(buf)
		if err != nil {
			t.Fatalf("no announcement heard on %s: %v", ifc.Name, err)
		}
		if discovery.IsAnnouncement(buf[:n]) && from.IP.Equal(ifc.Prefix.Addr().AsSlice()) {
			return
		}
	}
}
