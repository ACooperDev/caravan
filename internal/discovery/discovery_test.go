package discovery

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"testing"
	"time"

	"github.com/ACooperDev/caravan/internal/protocol"
)

func member(addr, id, kind string, speed int, ping time.Duration) Member {
	return Member{
		Addr: netip.MustParseAddr(addr),
		Status: protocol.Status{
			ID:   id,
			Link: protocol.Link{Kind: kind, SpeedMbps: speed},
		},
		Ping: ping,
	}
}

func TestDedupePrefersBestLink(t *testing.T) {
	found := map[netip.Addr]Member{}
	for _, m := range []Member{
		member("192.168.1.21", "mac", "wifi", 0, time.Millisecond),
		member("192.168.1.20", "mac", "ethernet", 1000, 2*time.Millisecond),
		member("169.254.1.2", "mac", "thunderbolt", 0, 3*time.Millisecond),
		member("192.168.1.50", "dell", "ethernet", 1000, time.Millisecond),
		member("192.168.1.60", "", "ethernet", 1000, time.Millisecond), // no ID
	} {
		found[m.Addr] = m
	}
	out := dedupe(found)
	if len(out) != 3 {
		t.Fatalf("got %d members, want 3: %+v", len(out), out)
	}
	for _, m := range out {
		if m.Status.ID != "mac" {
			continue
		}
		if m.Addr.String() != "169.254.1.2" {
			t.Errorf("mac reached via %s, want the Thunderbolt address", m.Addr)
		}
		if len(m.OtherAddrs) != 2 || m.OtherAddrs[0].String() != "192.168.1.20" {
			t.Errorf("OtherAddrs = %v", m.OtherAddrs)
		}
	}
}

func TestBetterFallsBackToSpeedThenPing(t *testing.T) {
	gig := member("10.0.0.1", "x", "ethernet", 1000, 2*time.Millisecond)
	tenGig := member("10.0.0.2", "x", "ethernet", 10000, 3*time.Millisecond)
	if !better(tenGig, gig) {
		t.Error("10 Gb/s should beat 1 Gb/s")
	}
	fast := member("10.0.0.3", "x", "ethernet", 1000, time.Millisecond)
	if !better(fast, gig) {
		t.Error("lower ping should win when the links match")
	}
}

// A member slower to answer than the connection timeout (a Windows member
// running nvidia-smi) must still be found.
func TestSlowMemberFound(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/status" {
			time.Sleep(time.Second)
		}
		json.NewEncoder(w).Encode(protocol.Status{Protocol: protocol.Version, ID: "slow"})
	}))
	defer srv.Close()
	ap := netip.MustParseAddrPort(srv.Listener.Addr().String())
	found, err := Scan(context.Background(), Options{
		Port: int(ap.Port()), Timeout: 300 * time.Millisecond, MaxHosts: 0,
		Extra: []netip.Addr{ap.Addr()},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(found) != 1 || found[0].Status.ID != "slow" {
		t.Fatalf("found %+v", found)
	}
}
