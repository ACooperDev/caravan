package main

import (
	"context"

	tea "charm.land/bubbletea/v2"
	"encoding/json"
	"flag"
	"fmt"
	"net/http"
	"net/netip"
	"os"
	"os/signal"
	"strings"
	"sync"
	"text/tabwriter"
	"time"

	"github.com/ACooperDev/caravan/internal/config"
	"github.com/ACooperDev/caravan/internal/discovery"
	"github.com/ACooperDev/caravan/internal/hw"
	"github.com/ACooperDev/caravan/internal/leader"
	"github.com/ACooperDev/caravan/internal/llamacpp"
	"github.com/ACooperDev/caravan/internal/member"
	"github.com/ACooperDev/caravan/internal/netinfo"
	"github.com/ACooperDev/caravan/internal/protocol"
	"github.com/ACooperDev/caravan/internal/ui"
)

func runInfo(args []string) error {
	fs := flag.NewFlagSet("info", flag.ExitOnError)
	asJSON := fs.Bool("json", false, "print JSON")
	fs.Parse(args)

	info := hw.Detect()
	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(info)
	}
	fmt.Printf("Machine   %s (%s/%s)\n", info.Hostname, info.OS, info.Arch)
	fmt.Printf("CPU       %s\n", orDash(info.CPU))
	fmt.Printf("RAM       %s free of %s\n", gb(info.RAMFree), gb(info.RAMTotal))
	switch {
	case len(info.GPUs) == 0 && info.GPUProblem != "":
		fmt.Println("GPU       not usable: " + info.GPUProblem)
	case len(info.GPUs) == 0:
		fmt.Println("GPU       none found (CPU only)")
	}
	for _, g := range info.GPUs {
		shared := ""
		if g.Shared {
			shared = ", shared with RAM"
		}
		fmt.Printf("GPU       %s (%s): %s free of %s%s\n", g.Name, g.Backend, gb(g.MemFree), gb(g.MemTotal), shared)
	}
	for _, n := range info.Notes {
		fmt.Printf("Note      %s\n", n)
	}
	return nil
}

func runJoin(args []string) error {
	fs := flag.NewFlagSet("join", flag.ExitOnError)
	unpair := fs.Bool("unpair", false, "forget the paired leader before starting")
	fs.Parse(args)

	state, err := config.LoadMember()
	if err != nil {
		return fmt.Errorf("reading saved state: %w", err)
	}
	if *unpair && state.Leader != nil {
		fmt.Printf("Forgetting leader %s.\n", state.Leader.Name)
		state.Leader = nil
		if err := config.SaveMember(state); err != nil {
			return err
		}
	}

	ctx, stop := stopContext()
	defer stop()
	info := hw.Detect()
	fmt.Printf("Caravan %s member: %s, %s\n", version, info.Hostname, describeGPUs(info))
	netinfo.WarmLinks() // slow on Windows: look it up before the leader asks
	if h := netinfo.CableHint(netinfo.UnaddressedCables()); h != "" {
		fmt.Println(h)
	}
	if fw := netinfo.ActiveFirewall(); fw != "" {
		var nets []netip.Prefix
		if ifs, err := netinfo.LANInterfaces(); err == nil {
			for _, ifc := range ifs {
				nets = append(nets, ifc.Prefix)
			}
		}
		fmt.Println(netinfo.FirewallHint(fw, nets, protocol.Port, protocol.RPCPort))
	}
	srv := &member.Server{Port: protocol.Port, Version: version, Log: os.Stdout, State: state}

	// llama.cpp: download it the first time (the leader can't use this
	// machine until it's here).
	in, err := llamaInstall(ctx, true)
	if err != nil {
		if ctx.Err() != nil {
			return nil
		}
		fmt.Printf("llama.cpp isn't available: %v\nThis member can be found and paired, but not used for models.\n", err)
	} else {
		v, _ := llamacpp.VersionOf(in)
		srv.Llama, srv.LlamaVersion = &in, firstLine(v)
		if !llamacpp.Matches(v) {
			fmt.Printf("Warning: llama.cpp here is %q, not the pinned %s; the leader will refuse it.\n", firstLine(v), llamacpp.Version)
		}
	}
	defer srv.Close()
	return srv.Run(ctx)
}

func runLeader(args []string) error {
	fs := flag.NewFlagSet("caravan", flag.ExitOnError)
	port := fs.Int("port", 0, "port for Caravan's API, which AI clients use (default 8080); remembered for next time")
	fs.Usage = func() {
		fmt.Print(usage)
		fmt.Println("\nOptions for caravan (the screen):")
		fs.PrintDefaults()
	}
	fs.Parse(args)
	state, err := config.LoadLeader()
	if err != nil {
		return fmt.Errorf("reading saved state: %w", err)
	}
	if err := migrateMTP(state); err != nil {
		return err
	}
	if err := setAPIPort(state, *port); err != nil {
		return err
	}
	stopLeftover() // before measuring free GPU memory
	freeOllamaGPU(context.Background())
	self := hw.Detect()
	client := &leader.Client{
		Name:  self.Hostname,
		State: state,
		Port:  protocol.Port,
		HTTP:  &http.Client{Timeout: 5 * time.Second},
	}
	var notesMu sync.Mutex
	var elsewhere []string // members on another network, from the last scan
	scan := func(ctx context.Context) ([]discovery.Member, error) {
		var extra []netip.Addr
		for _, pm := range state.Members {
			if a, err := netip.ParseAddr(pm.LastAddr); err == nil {
				extra = append(extra, a) // also try where paired members were last seen
			}
		}
		var foundMu sync.Mutex
		var found []string
		members, err := discovery.Scan(ctx, discovery.Options{
			Port: protocol.Port, Timeout: 1500 * time.Millisecond, MaxHosts: 1022, Extra: extra, Sign: client.Sign,
			Elsewhere: func(a netip.Addr) {
				foundMu.Lock()
				found = append(found, elsewhereNote(a))
				foundMu.Unlock()
			},
		})
		if h := netinfo.CableHint(netinfo.UnaddressedCables()); h != "" {
			found = append(found, h)
		}
		notesMu.Lock()
		elsewhere = found
		notesMu.Unlock()
		return members, err
	}
	// Notes from the last scan, shown under the machines.
	netNotes := func() []string {
		notesMu.Lock()
		defer notesMu.Unlock()
		return elsewhere
	}

	loadModels := func() ([]ui.Candidate, error) {
		models, err := allModels()
		if err != nil {
			return nil, err
		}
		var out []ui.Candidate
		for _, om := range models {
			c := ui.Candidate{Name: om.Name, WeightsID: om.WeightsID(), SetContext: om.SetContext(), Ollama: !om.Added, Drafts: modelDrafts(om.Params)}
			p, err := loadProfile(om)
			if err != nil {
				c.Err = err
			} else if p.Arch == "bert" || p.Arch == "nomic-bert" {
				continue // embedding models stay on Ollama
			} else {
				c.Model = planModel(om, p)
			}
			out = append(out, c)
		}
		return out, nil
	}

	screen := ui.New(client, scan, self, loadModels, state.LastModel).WithNetNotes(netNotes)
	screen.LeaderLlama = localLlamaLabel()
	final, err := tea.NewProgram(screen).Run()
	if err != nil {
		return err
	}
	res := final.(ui.Model).Result()
	if !res.Confirmed {
		return nil
	}
	state.Selected = state.Selected[:0]
	for _, r := range res.Selected {
		state.Selected = append(state.Selected, r.Member.Status.ID)
	}
	state.LastModel = res.Model.Name
	if err := config.SaveLeader(state); err != nil {
		return err
	}
	om, err := findModel(res.Model.Name)
	if err != nil {
		return err
	}
	var members []discovery.Member
	for _, r := range res.Selected {
		members = append(members, r.Member)
	}
	ctx, stop := stopContext()
	defer stop()
	opt := launchOptions{On: res.Model.On}
	return launchAgainIfNeeded(ctx, client.State, om, opt, launchModel(ctx, client, self, members, om, opt))
}

func runScan(args []string) error {
	fs := flag.NewFlagSet("scan", flag.ExitOnError)
	timeout := fs.Duration("timeout", 1500*time.Millisecond, "how long to wait for answers")
	var extra addrList
	fs.Var(&extra, "member", "also try this address (repeatable)")
	sweep := fs.Bool("sweep", true, "also probe each address on small subnets (false: broadcast only)")
	asJSON := fs.Bool("json", false, "print JSON")
	mdnsOnly := fs.Bool("mdns-only", false, "only list members found by their mDNS announcement (to test that path)")
	fs.Parse(args)

	maxHosts := 1022
	if !*sweep {
		maxHosts = 0
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	// Paired members give their details only to this leader's signature.
	var sign func(id, path string) string
	if state, err := config.LoadLeader(); err == nil {
		sign = (&leader.Client{State: state}).Sign
		// Paired members where they were last seen: found even when the
		// sweep and broadcast can't reach them (a big network, or a
		// firewall here dropping broadcast replies).
		for _, pm := range state.Members {
			if a, err := netip.ParseAddr(pm.LastAddr); err == nil {
				extra = append(extra, a)
			}
		}
	}
	var foundMu sync.Mutex
	var notes []string
	members, err := discovery.Scan(ctx, discovery.Options{
		Port: protocol.Port, Timeout: *timeout, MaxHosts: maxHosts, Extra: extra, Sign: sign, MDNSOnly: *mdnsOnly,
		Elsewhere: func(a netip.Addr) {
			foundMu.Lock()
			notes = append(notes, elsewhereNote(a))
			foundMu.Unlock()
		},
	})
	if err != nil {
		return err
	}
	if h := netinfo.CableHint(netinfo.UnaddressedCables()); h != "" {
		notes = append(notes, h)
	}
	defer func() {
		if *asJSON {
			return
		}
		for _, n := range notes {
			fmt.Println("\n" + n)
		}
	}()
	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(members)
	}

	self := hw.Detect()
	w := tabwriter.NewWriter(os.Stdout, 0, 0, 3, ' ', 0)
	fmt.Fprintln(w, "Machine\tAddress\tGPU\tGPU free\tRAM free\tllama.cpp\tLink\tPing")
	fmt.Fprintf(w, "%s (leader)\t—\t%s\t%s\t%s\t%s\t—\t—\n",
		self.Hostname, gpuNames(self), gb(self.TotalGPUFree()), gb(self.RAMFree), orDash(localLlamaLabel()))
	for _, m := range members {
		mi := m.Status.Machine
		if !m.Status.Details {
			fmt.Fprintf(w, "%s\t%s\t—\t—\t—\t—\t—\t%s\n", mi.Hostname, m.Addr, fmt.Sprintf("%.1f ms", float64(m.Ping.Microseconds())/1000))
			continue
		}
		fmt.Fprintf(w, "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n",
			mi.Hostname, m.Addr, gpuNames(mi), gb(mi.TotalGPUFree()), gb(mi.RAMFree), ui.LlamaLabel(m.Status),
			describeLink(m.Status.Link), fmt.Sprintf("%.1f ms", float64(m.Ping.Microseconds())/1000))
	}
	w.Flush()
	for _, m := range members {
		if len(m.OtherAddrs) > 0 {
			fmt.Printf("\n%s also answers at %v; using %s, the better link.\n",
				m.Status.Machine.Hostname, m.OtherAddrs, m.Addr)
		}
	}
	for _, m := range members {
		if !m.Status.Details && m.Status.Protocol == protocol.Version {
			fmt.Printf("\n%s shows its details only to its paired leader (%s).\n", m.Status.Machine.Hostname,
				map[bool]string{true: "paired with another leader, or this one doesn't have its key", false: "not paired yet: select it in \"caravan\" to pair"}[m.Status.Paired])
		}
	}
	if len(members) == 0 {
		fmt.Println("\nNo members found. On each member, run \"caravan join\" and allow it through the firewall.")
	}
	for _, m := range members {
		if why := ui.Outdated(m.Status); why != "" {
			fmt.Printf("\n%s %s: update Caravan there and restart \"caravan join\".\n", m.Status.Machine.Hostname, why)
		}
	}
	return nil
}

// addrList is a repeatable --member flag.
type addrList []netip.Addr

func (a *addrList) String() string { return fmt.Sprint(*a) }
func (a *addrList) Set(s string) error {
	addr, err := netip.ParseAddr(s)
	if err != nil {
		return err
	}
	*a = append(*a, addr)
	return nil
}

// gb formats bytes in binary gigabytes, so a 16 GB GPU shows as 16.0 GB.
func gb(b uint64) string { return fmt.Sprintf("%.1f GB", float64(b)/(1<<30)) }

func orDash(s string) string {
	if s == "" {
		return "—"
	}
	return s
}

func gpuNames(i hw.Info) string {
	if len(i.GPUs) == 0 {
		return "CPU only"
	}
	names := make([]string, len(i.GPUs))
	for n, g := range i.GPUs {
		names[n] = g.Name
	}
	return strings.Join(names, " + ")
}

func describeGPUs(i hw.Info) string {
	if len(i.GPUs) == 0 {
		return "no GPU (CPU only), " + gb(i.RAMFree) + " RAM free"
	}
	return gpuNames(i) + ", " + gb(i.TotalGPUFree()) + " GPU memory free"
}

func describeLink(l protocol.Link) string {
	s := l.Kind
	if s == "" {
		s = "unknown"
	}
	if l.SpeedMbps >= 1000 {
		s += fmt.Sprintf(" %g Gb/s", float64(l.SpeedMbps)/1000)
	} else if l.SpeedMbps > 0 {
		s += fmt.Sprintf(" %d Mb/s", l.SpeedMbps)
	}
	return s
}

// elsewhereNote explains a member that announced itself from an address
// outside every network this PC is on.
func elsewhereNote(a netip.Addr) string {
	here := "none"
	if ifs, err := netinfo.LANInterfaces(); err == nil && len(ifs) > 0 {
		var ps []string
		for _, ifc := range ifs {
			ps = append(ps, ifc.Prefix.String())
		}
		here = strings.Join(ps, ", ")
	}
	return fmt.Sprintf("A member announced itself from %s, which isn't on any network this PC is on (%s), so it can't be reached.\n"+
		"  Give both machines addresses on the same network (user guide, docs/guide.md: \"Direct cable or switch without a router\").", a, here)
}
