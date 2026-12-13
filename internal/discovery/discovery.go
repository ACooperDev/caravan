// Package discovery is the leader's side of finding members.
//
// The leader looks for members two ways at once, so that its own firewall
// doesn't have to allow anything in:
//   - a UDP broadcast query on each LAN interface (members reply directly;
//     a strict leader firewall may drop these replies)
//   - an HTTP probe of every address in small subnets (/22 or smaller).
//     These are outgoing connections, which firewalls let back in.
//
// Large subnets, such as link-local Thunderbolt links (169.254/16), rely on
// the broadcast.
package discovery

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/netip"
	"sort"
	"sync"
	"time"

	"github.com/ACooperDev/caravan/internal/netinfo"
	"github.com/ACooperDev/caravan/internal/pairing"
	"github.com/ACooperDev/caravan/internal/protocol"
)

// Member is a machine that answered.
type Member struct {
	Addr   netip.Addr
	Via    string // leader's interface that reaches it
	Status protocol.Status
	Ping   time.Duration // round trip of a small HTTP request
	// Other addresses the same member answered at, on slower links.
	OtherAddrs []netip.Addr `json:",omitempty"`
}

// linkRank orders link kinds from best to worst.
var linkRank = map[string]int{"thunderbolt": 0, "ethernet": 1, "unknown": 2, "": 2, "wifi": 3}

// better reports whether a is a better way to reach a member than b.
func better(a, b Member) bool {
	ra, rb := linkRank[a.Status.Link.Kind], linkRank[b.Status.Link.Kind]
	if ra != rb {
		return ra < rb
	}
	if a.Status.Link.SpeedMbps != b.Status.Link.SpeedMbps {
		return a.Status.Link.SpeedMbps > b.Status.Link.SpeedMbps
	}
	return a.Ping < b.Ping
}

// dedupe keeps one entry per member (by status ID), choosing its best link.
func dedupe(found map[netip.Addr]Member) []Member {
	byID := map[string]Member{}
	var noID []Member
	for _, m := range found {
		id := m.Status.ID
		if id == "" {
			noID = append(noID, m)
			continue
		}
		cur, ok := byID[id]
		if !ok {
			byID[id] = m
			continue
		}
		if better(m, cur) {
			m.OtherAddrs = append(cur.OtherAddrs, cur.Addr)
			byID[id] = m
		} else {
			cur.OtherAddrs = append(cur.OtherAddrs, m.Addr)
			byID[id] = cur
		}
	}
	out := noID
	for _, m := range byID {
		sort.Slice(m.OtherAddrs, func(i, j int) bool { return m.OtherAddrs[i].Less(m.OtherAddrs[j]) })
		out = append(out, m)
	}
	return out
}

// Options tune a scan.
type Options struct {
	Port    int
	Timeout time.Duration // how long to wait for broadcast replies and connections
	// Answer is how long a member that accepted the connection gets to
	// send its status (default 5 s). Kept apart from Timeout: building a
	// status can take a second (nvidia-smi is slow to start on Windows),
	// while addresses with nobody there should be given up on quickly.
	Answer   time.Duration
	MaxHosts int          // largest subnet to probe address by address
	Extra    []netip.Addr // addresses to try as well, e.g. from --member
	// Sign signs a GET of path for the member with this ID, if this leader
	// is paired with it ("" if not). A paired member gives its details
	// (hardware, llama.cpp, link) only in reply to a signed request.
	Sign func(memberID, path string) string
	// Elsewhere, if set, hears of members that announced themselves but
	// have an address outside every network this machine is on (e.g.
	// 192.168.0.5 and 10.0.0.5 on one cable), so they can't be reached.
	Elsewhere func(addr netip.Addr)
	// MDNSOnly accepts only members found by their mDNS announcement: the
	// broadcast is still sent (it's what makes members announce), but its
	// replies, the ARP table, the address sweep and Extra are ignored. For
	// testing that path ("caravan scan --mdns-only").
	MDNSOnly bool
}

// Scan finds members on every LAN interface.
func Scan(ctx context.Context, opt Options) ([]Member, error) {
	ifs, err := netinfo.LANInterfaces()
	if err != nil {
		return nil, err
	}
	answer := opt.Answer
	if answer == 0 {
		answer = 5 * time.Second
	}
	tr := &http.Transport{
		DialContext:         (&net.Dialer{Timeout: opt.Timeout}).DialContext,
		MaxIdleConnsPerHost: 1,
	}
	defer tr.CloseIdleConnections()
	client := &http.Client{Timeout: answer, Transport: tr}

	var (
		mu    sync.Mutex
		found = map[netip.Addr]Member{}
		wg    sync.WaitGroup
		sem   = make(chan struct{}, 128) // concurrent probes
	)
	// probe asks one address for its status, once.
	tried := map[netip.Addr]bool{}
	probe := func(addr netip.Addr, via string) {
		mu.Lock()
		if tried[addr] {
			mu.Unlock()
			return
		}
		tried[addr] = true
		mu.Unlock()
		wg.Add(1)
		go func() {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			m, err := fetch(ctx, client, addr, opt.Port, opt.Sign)
			if err != nil {
				return
			}
			m.Via = via
			mu.Lock()
			found[addr] = m
			mu.Unlock()
		}()
	}

	own := map[netip.Addr]bool{}
	for _, ifc := range ifs {
		own[ifc.Prefix.Addr()] = true
	}
	reachable := func(a netip.Addr) bool {
		for _, ifc := range ifs {
			if ifc.Prefix.Masked().Contains(a) {
				return true
			}
		}
		return false
	}
	var told sync.Map // addresses reported to Elsewhere
	deadline := time.Now().Add(opt.Timeout)
	var bwg sync.WaitGroup // broadcast and mDNS listeners
	for _, ifc := range ifs {
		// Members that hear the broadcast also announce themselves over
		// mDNS, which gets through a firewall that drops their replies.
		bwg.Add(1)
		go func() {
			defer bwg.Done()
			listenMDNS(ctx, ifc, deadline, func(addr netip.Addr) {
				switch {
				case own[addr]:
				case reachable(addr):
					probe(addr, ifc.Name)
				case opt.Elsewhere != nil:
					if _, seen := told.LoadOrStore(addr, true); !seen {
						opt.Elsewhere(addr)
					}
				}
			})
		}()
	}
	time.Sleep(50 * time.Millisecond) // let the mDNS listeners join the group first
	for _, ifc := range ifs {
		bwg.Add(1)
		go func() {
			defer bwg.Done()
			broadcast(ctx, ifc, opt, func(addr netip.Addr) {
				if !own[addr] && !opt.MDNSOnly {
					probe(addr, ifc.Name)
				}
			})
			if opt.MDNSOnly {
				return
			}
			// A strict firewall on this machine may have dropped the
			// replies, but members that answered are now in the ARP
			// table. Contact them directly (outgoing, so allowed).
			for _, a := range netinfo.Neighbors(ifc) {
				if !own[a] {
					probe(a, ifc.Name)
				}
			}
		}()
		if opt.MDNSOnly {
			continue
		}
		for _, h := range netinfo.Hosts(ifc.Prefix, opt.MaxHosts) {
			if !own[h] {
				probe(h, ifc.Name)
			}
		}
	}
	for _, a := range opt.Extra {
		if !opt.MDNSOnly {
			probe(a, "")
		}
	}

	// Broadcast listeners stop at the timeout. Once they have, no new
	// probes can start, so wait for the ones still running.
	bwg.Wait()
	wg.Wait()

	out := dedupe(found)
	sort.Slice(out, func(i, j int) bool { return out[i].Addr.Less(out[j].Addr) })
	return out, nil
}

// fetch gets a member's status and measures its ping. When sign can sign
// for the member, it asks again for the details.
func fetch(ctx context.Context, client *http.Client, addr netip.Addr, port int, sign func(id, path string) string) (Member, error) {
	base := fmt.Sprintf("http://%s", netip.AddrPortFrom(addr, uint16(port)))
	var st protocol.Status
	if err := getJSON(ctx, client, base+"/status", "", &st); err != nil {
		return Member{}, err
	}
	if st.Protocol == 0 {
		return Member{}, fmt.Errorf("%s: not a Caravan member", addr)
	}
	if sign != nil && st.Paired && !st.Details && st.ID != "" {
		if h := sign(st.ID, "/status"); h != "" {
			var full protocol.Status
			// Only if it's the same member and it accepted the signature.
			if getJSON(ctx, client, base+"/status", h, &full) == nil && full.Details && full.ID == st.ID {
				st = full
			}
		}
	}
	// Ping: best of three on the kept-alive connection, so it measures the
	// network and not the TCP handshake.
	best := time.Duration(0)
	for i := 0; i < 3; i++ {
		start := time.Now()
		req, _ := http.NewRequestWithContext(ctx, "GET", base+"/ping", nil)
		resp, err := client.Do(req)
		if err != nil {
			break
		}
		resp.Body.Close()
		if d := time.Since(start); best == 0 || d < best {
			best = d
		}
	}
	return Member{Addr: addr, Status: st, Ping: best}, nil
}

func getJSON(ctx context.Context, client *http.Client, url, auth string, v any) error {
	req, err := http.NewRequestWithContext(ctx, "GET", url, nil)
	if err != nil {
		return err
	}
	if auth != "" {
		req.Header.Set(pairing.Header, auth)
	}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("%s: %s", url, resp.Status)
	}
	return json.NewDecoder(resp.Body).Decode(v)
}

// broadcast sends a discovery query out of one interface and reports each
// LAN address that replies.
func broadcast(ctx context.Context, ifc netinfo.Iface, opt Options, found func(netip.Addr)) {
	conn, err := net.ListenUDP("udp4", &net.UDPAddr{IP: ifc.Prefix.Addr().AsSlice()})
	if err != nil {
		return
	}
	defer conn.Close()
	dst := &net.UDPAddr{IP: netinfo.Broadcast(ifc.Prefix).AsSlice(), Port: opt.Port}
	deadline := time.Now().Add(opt.Timeout)
	conn.SetDeadline(deadline)

	// Send a few times: UDP can drop packets.
	go func() {
		for i := 0; i < 3 && time.Now().Before(deadline) && ctx.Err() == nil; i++ {
			conn.WriteToUDP([]byte(protocol.Query), dst)
			time.Sleep(opt.Timeout / 4)
		}
	}()
	buf := make([]byte, 512)
	for {
		n, from, err := conn.ReadFromUDP(buf)
		if err != nil {
			return // deadline or closed
		}
		if string(buf[:n]) != protocol.Reply {
			continue
		}
		if a := from.AddrPort().Addr().Unmap(); netinfo.IsLAN(a) {
			found(a)
		}
	}
}
