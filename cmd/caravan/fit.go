package main

import (
	"context"
	"flag"
	"fmt"
	"net/http"
	"net/netip"
	"strconv"
	"strings"
	"time"

	"github.com/ACooperDev/caravan/internal/config"
	"github.com/ACooperDev/caravan/internal/discovery"
	"github.com/ACooperDev/caravan/internal/hw"
	"github.com/ACooperDev/caravan/internal/leader"
	"github.com/ACooperDev/caravan/internal/planner"
	"github.com/ACooperDev/caravan/internal/protocol"
)

func runFit(args []string) error {
	fs := flag.NewFlagSet("fit", flag.ExitOnError)
	cache := fs.Int("cache", 0, "context cache: 16 or 8 bits (default: the model's setting, normally 16)")
	spec := fs.String("machines", "", `made-up machines instead of the real ones, e.g. "3x16/30" (three with
a 16 GB GPU and 30 GB RAM) or "16/30,12" (GB GPU / GB RAM; the first is the
leader, and only its RAM is used)`)
	on := fs.String("on", "", `the whole model on this member (name or the start of it; with --machines,
its number, e.g. "2")`)
	fs.Usage = func() {
		fmt.Println("Usage: caravan fit <model> [--machines spec] [--on MEMBER]\n\nShows whether a model fits, the largest context, and where its layers go.")
		fs.PrintDefaults()
	}
	// Allow the model before or after the flags.
	var name string
	if len(args) > 0 && !strings.HasPrefix(args[0], "-") {
		name, args = args[0], args[1:]
	}
	fs.Parse(args)
	if name == "" && fs.NArg() > 0 {
		name = fs.Arg(0)
	}
	if name == "" {
		fs.Usage()
		return fmt.Errorf("which model?")
	}

	om, err := findModel(name)
	if err != nil {
		return err
	}
	p, err := loadProfile(om)
	if err != nil {
		return err
	}
	model := planModel(om, p)

	var machines []planner.Machine
	if *spec != "" {
		machines, err = parseMachines(*spec)
		if err != nil {
			return err
		}
	} else {
		warnOllamaGPU(context.Background())
		machines, err = currentMachines()
		if err != nil {
			return err
		}
	}
	planner.SortMembers(machines)

	kind := "dense"
	if p.IsMoE() {
		kind = fmt.Sprintf("MoE, %d of %d experts per token", p.ExpertsUsed, p.ExpertsTotal)
	}
	fmt.Printf("%s: %s, %s, %s, %s weights", om.Name, p.Arch, kind, p.FileType, gb(p.Weights()))
	if model.Vision > 0 {
		fmt.Printf(" + %s vision", gb(model.Vision))
	}
	fmt.Println()
	if !p.Supported {
		fmt.Printf("\nThis model can't run with Caravan: %s.\n", p.Problem())
		return nil
	}
	fmt.Print("Machines: ")
	for i, mc := range machines {
		if i > 0 {
			fmt.Print("; ")
		}
		fmt.Printf("%s %s GPU", mc.Name, gb(mc.GPUFree))
		if i == 0 && mc.RAMFree > 0 {
			fmt.Printf(" + %s RAM", gb(mc.RAMFree))
		}
	}
	fmt.Println()

	ctx128 := p.ContextMemory(131072, 1, 16)
	fmt.Printf("\nContext: %s per token; 128k takes %s (%s with an 8-bit cache)\n",
		kb(p.KVPerToken()), gb(ctx128), gb(p.ContextMemory(131072, 1, 8)))

	bits := *cache
	if bits == 0 {
		if state, err := config.LoadLeader(); err == nil {
			bits = state.CacheBits(om.Name)
		}
	}
	onName := ""
	if *on != "" {
		if onName, err = findMachine(*on, machines); err != nil {
			return err
		}
	}
	f := planner.FitContextOn(model, machines, 1, bits, onName)
	if f.Err != nil {
		fmt.Printf("\nWon't fit: %v.\n", f.Err)
		return nil
	}
	fmt.Printf("Largest context: %s (%s with an 8-bit cache); the model's maximum is %s\n",
		tokens(f.MaxContext), tokens(f.MaxContextQ8), tokens(p.MaxContext))
	fmt.Printf("Suggested for agents: %s with the %d-bit cache", tokens(f.Suggested), f.Bits)
	if f.Bits == 16 {
		fmt.Print(" (--cache 8 halves the context memory)")
	}
	fmt.Println()
	if set := om.SetContext(); set > 0 {
		fmt.Printf("Set in the Modelfile: %s", tokens(set))
		switch {
		case set > f.Max() && f.Bits == 16 && set <= f.MaxContextQ8:
			fmt.Print(", fits only with --cache 8")
		case set > f.Max():
			fmt.Print(", too big for these machines")
		default:
			fmt.Print(", fits")
		}
		fmt.Println()
	} else if !om.Added {
		fmt.Println("Set in the Modelfile: nothing (Ollama uses its default)")
	}

	fmt.Printf("\nPlan at %s:\n", tokens(f.Suggested))
	for _, part := range f.Plan.Parts {
		layers := layerRange(part)
		ram := ""
		if part.RAM > 0 {
			ram = fmt.Sprintf(" + %s RAM", gb(part.RAM))
		}
		fmt.Printf("  %-28s %-14s %s GPU%s\n", part.Machine, layers, gb(part.GPU), ram)
	}
	if f.Plan.ExpertsInRAM > 0 {
		fmt.Printf("  Experts of the first %d layers in the leader's RAM.\n", f.Plan.ExpertsInRAM)
	}
	if f.Plan.CPULayers > 0 {
		fmt.Printf("  First %d layers on the leader's CPU.\n", f.Plan.CPULayers)
	}
	if f.Plan.OnMember() {
		fmt.Println("  Whole model on a member: the leader serves the API.")
		if f.Plan.SideOnCPU && model.Vision > 0 {
			fmt.Println("  The vision model runs on the leader's CPU (no room on its GPU).")
		}
	} else if f.Plan.Machines < len(machines) {
		if p.IsLooped() {
			fmt.Printf("\nUses 1 of the %d machines: this model repeats some of its layers per token, and llama.cpp can't split such a model across machines yet.\n", len(machines))
		} else if f.Plan.UsesRAM() {
			fmt.Printf("\nUses %d of the %d machines: no combination of their GPUs holds the whole model, so it uses the fewest machines, with the rest in the leader's RAM.\n", f.Plan.Machines, len(machines))
		} else {
			fmt.Printf("\nUses %d of the %d machines: the whole model fits on their GPUs.\n", f.Plan.Machines, len(machines))
		}
	}
	return nil
}

// findMachine finds the member --on names among machines (not the leader):
// by name (case ignored), the unique start of a name, or, for made-up
// machines, its number ("2" is "machine 2").
func findMachine(query string, machines []planner.Machine) (string, error) {
	if _, err := strconv.Atoi(query); err == nil {
		query = "machine " + query
	}
	q := strings.ToLower(query)
	var prefix, names []string
	for _, mc := range machines[1:] {
		names = append(names, mc.Name)
		if strings.ToLower(mc.Name) == q {
			return mc.Name, nil
		}
		if strings.HasPrefix(strings.ToLower(mc.Name), q) {
			prefix = append(prefix, mc.Name)
		}
	}
	switch len(prefix) {
	case 1:
		return prefix[0], nil
	case 0:
		if len(names) == 0 {
			return "", fmt.Errorf("no members to put it on")
		}
		return "", fmt.Errorf("%q isn't one of the members (%s)", query, strings.Join(names, ", "))
	}
	return "", fmt.Errorf("%q matches more than one member (%s)", query, strings.Join(prefix, ", "))
}

// currentMachines is this machine plus the members selected last time
// that answer now.
func currentMachines() ([]planner.Machine, error) {
	self := hw.Detect()
	machines := []planner.Machine{planner.FromInfo(self, true)}
	printNotes([]string{self.InUseNote("This PC")})
	state, err := config.LoadLeader()
	if err != nil {
		return nil, err
	}
	if len(state.Selected) == 0 {
		return machines, nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	var extra []netip.Addr
	for _, pm := range state.Members {
		if a, err := netip.ParseAddr(pm.LastAddr); err == nil {
			extra = append(extra, a)
		}
	}
	client := &leader.Client{Name: self.Hostname, State: state, Port: protocol.Port, HTTP: &http.Client{Timeout: 5 * time.Second}}
	found, err := discovery.Scan(ctx, discovery.Options{Port: protocol.Port, Timeout: 1500 * time.Millisecond, MaxHosts: 1022, Extra: extra, Sign: client.Sign})
	if err != nil {
		return nil, err
	}
	for _, m := range found {
		if !state.IsSelected(m.Status.ID) {
			continue
		}
		if !m.Status.Details || m.Status.Llama == "" || client.PairState(ctx, m.Addr, m.Status.ID, m.Status.Paired) != leader.Paired {
			continue
		}
		machines = append(machines, planner.FromInfo(m.Status.Machine, false))
		printNotes([]string{m.Status.Machine.InUseNote(m.Status.Machine.Hostname)})
	}
	return machines, nil
}

// parseMachines reads "3x16/30" or "16/30,12": [count x] GPU GB [/ RAM GB].
func parseMachines(spec string) ([]planner.Machine, error) {
	var out []planner.Machine
	for _, item := range strings.Split(spec, ",") {
		item = strings.TrimSpace(item)
		count := 1
		if c, rest, ok := strings.Cut(item, "x"); ok {
			n, err := strconv.Atoi(c)
			if err != nil || n < 1 || n > 16 {
				return nil, fmt.Errorf("bad machine count in %q", item)
			}
			count, item = n, rest
		}
		gpuStr, ramStr, _ := strings.Cut(item, "/")
		gpu, err := strconv.ParseFloat(gpuStr, 64)
		if err != nil || gpu < 0 {
			return nil, fmt.Errorf("bad GPU size in %q", item)
		}
		ram := 0.0
		if ramStr != "" {
			if ram, err = strconv.ParseFloat(ramStr, 64); err != nil || ram < 0 {
				return nil, fmt.Errorf("bad RAM size in %q", item)
			}
		}
		for i := 0; i < count; i++ {
			mc := planner.Machine{
				Name:    fmt.Sprintf("machine %d", len(out)+1),
				GPUFree: uint64(gpu * (1 << 30)),
				RAMFree: uint64(ram * (1 << 30)),
			}
			if len(out) == 0 {
				mc.Name += " (leader)"
			}
			out = append(out, mc)
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no machines in %q", spec)
	}
	return out, nil
}

func tokens(n uint64) string {
	if n >= 1024 && n%1024 == 0 {
		return fmt.Sprintf("%dk", n/1024)
	}
	return strconv.FormatUint(n, 10)
}

func fileSize(path string) uint64 {
	if path == "" {
		return 0
	}
	if st, err := statFile(path); err == nil {
		return uint64(st)
	}
	return 0
}
