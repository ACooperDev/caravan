package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"net/http"
	"net/netip"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/ACooperDev/caravan/internal/config"
	"github.com/ACooperDev/caravan/internal/discovery"
	"github.com/ACooperDev/caravan/internal/gguf"
	"github.com/ACooperDev/caravan/internal/hw"
	"github.com/ACooperDev/caravan/internal/launch"
	"github.com/ACooperDev/caravan/internal/leader"
	"github.com/ACooperDev/caravan/internal/llamacpp"
	"github.com/ACooperDev/caravan/internal/netinfo"
	"github.com/ACooperDev/caravan/internal/ollama"
	"github.com/ACooperDev/caravan/internal/opencode"
	"github.com/ACooperDev/caravan/internal/pi"
	"github.com/ACooperDev/caravan/internal/planner"
	"github.com/ACooperDev/caravan/internal/protocol"
	"github.com/ACooperDev/caravan/internal/ui"
)

const (
	mib = 1 << 20
)

func runLaunch(args []string) error {
	fs := flag.NewFlagSet("launch", flag.ExitOnError)
	ctxFlag := fs.Int("context", 0, "context in tokens (default: the Modelfile's if it fits, else the suggested)")
	cache := fs.Int("cache", 0, "context cache: 16 or 8 bits (default: the model's setting, normally 16)")
	useAll := fs.Bool("use-all", false, "use every selected machine, even when fewer would do")
	noDraft := fs.Bool("no-draft", false, "turn speculation off (no MTP, no draft model)")
	draft := fs.Int("draft", 0, "MTP draft tokens for this launch, instead of the model's draft_num_predict (models with an MTP head)")
	on := fs.String("on", "", "run the whole model on this member (name, start of its name, or ID); this PC only serves the API")
	port := fs.Int("port", 0, "port for Caravan's API, which AI clients use (default 8080); remembered for next time")
	fs.Usage = func() {
		fmt.Println("Usage: caravan launch [model] [--context N] [--cache 8] [--use-all] [--draft N | --no-draft] [--on MEMBER] [--port N]\n\nRuns a model on the machines selected last time (default: the last model).")
		fs.PrintDefaults()
	}
	var name string
	if len(args) > 0 && !strings.HasPrefix(args[0], "-") {
		name, args = args[0], args[1:]
	}
	fs.Parse(args)

	ctx, stop := stopContext()
	defer stop()
	state, err := config.LoadLeader()
	if err != nil {
		return err
	}
	if err := migrateMTP(state); err != nil {
		return err
	}
	if name == "" {
		name = state.LastModel
	}
	if name == "" {
		return errors.New(`which model? (or choose one in "caravan" first)`)
	}
	om, err := findModel(name)
	if err != nil {
		return err
	}
	// Refuse a model llama.cpp can't load before touching Ollama or members.
	if p, err := loadProfile(om); err == nil && !p.Supported {
		return fmt.Errorf("%s can't run with Caravan: %s", om.Name, p.Problem())
	}
	if *draft > 0 && *noDraft {
		return errors.New("--draft and --no-draft don't go together")
	}
	if *cache != 0 && *cache != 8 && *cache != 16 {
		return errors.New("--cache is 16 or 8")
	}
	if err := setAPIPort(state, *port); err != nil {
		return err
	}
	state.LastModel = om.Name
	config.SaveLeader(state)
	opt := launchOptions{Context: uint64(*ctxFlag), Cache: *cache, UseAll: *useAll, NoDraft: *noDraft, Draft: *draft, On: *on}
	return launchAgainIfNeeded(ctx, state, om, opt, launchFresh(ctx, state, om, opt))
}

// relaunch is launchFresh; tests replace it.
var relaunch = launchFresh

// launchAgainIfNeeded handles a launch that ended with err: after running
// out of GPU memory while loading it tries once more, and after a member
// dropped out of a running model it launches again without that member,
// at the same context (apps were told that size), for as long as the
// model fits.
func launchAgainIfNeeded(ctx context.Context, state *config.Leader, om ollama.Model, opt launchOptions, err error) error {
	triedMemory := false
	for ctx.Err() == nil {
		var d *launch.DroppedError
		switch {
		case errors.Is(err, launch.ErrLoadOutOfMemory) && !triedMemory:
			triedMemory = true
			err = retryOutOfMemory(ctx, state, om, opt)
		// Only a model that was running: one that couldn't load needs a
		// look. With --on, the member that left had the whole model.
		case errors.As(err, &d) && d.Loaded && len(d.IDs) > 0 && opt.On == "":
			fmt.Printf("\nThe model stopped because %s dropped out; replies in progress were cut off.\n", d.Who)
			them := "it"
			if len(d.IDs) > 1 {
				them = "them"
			}
			fmt.Printf("Launching it again without %s, with the same %s context…\n\n", them, tokens(d.Context))
			opt.Exclude = append(opt.Exclude, d.IDs...)
			opt.Context = d.Context
			err = relaunch(ctx, state, om, opt)
			if err != nil && !errors.As(err, new(*launch.DroppedError)) && !errors.Is(err, launch.ErrLoadOutOfMemory) {
				return fmt.Errorf("it can't run without %s: %v.\n"+
					"Check that \"caravan join\" is running there, then run \"caravan launch\" again", d.Who, err)
			}
		default:
			return err
		}
	}
	return err
}

// launchFresh measures this PC and the selected members now, then
// launches.
func launchFresh(ctx context.Context, state *config.Leader, om ollama.Model, opt launchOptions) error {
	freeOllamaGPU(ctx)
	self := hw.Detect()
	client := newClient(self, state)
	fmt.Println("Looking for the selected members…")
	members, err := selectedMembers(ctx, state, client)
	if err != nil {
		return err
	}
	members = slices.DeleteFunc(members, func(m discovery.Member) bool { return slices.Contains(opt.Exclude, m.Status.ID) })
	return launchModel(ctx, client, self, members, om, opt)
}

// retryOutOfMemory launches once more after llama-server ran out of GPU
// memory while loading: something took GPU memory after the plan was made,
// usually Ollama loading a model for another app. A fresh plan uses what's
// free now.
func retryOutOfMemory(ctx context.Context, state *config.Leader, om ollama.Model, opt launchOptions) error {
	fmt.Println("\nllama-server ran out of GPU memory while loading: something took GPU memory after the plan was made.")
	fmt.Println("Often that's Ollama loading a model because another app asked it (e.g. an editor's autocomplete).")
	fmt.Println("Trying once more with what's free now…")
	// A model Ollama is still loading isn't listed as loaded yet, so check
	// twice, a few seconds apart (this also lets a member release the
	// failed load's memory).
	for i := 0; i < 2; i++ {
		time.Sleep(3 * time.Second)
		freeOllamaGPU(ctx)
	}
	err := launchFresh(ctx, state, om, opt)
	if errors.Is(err, launch.ErrLoadOutOfMemory) {
		return fmt.Errorf("%w, twice. Check what else uses the GPU (nvidia-smi; \"ollama ps\": an app may keep asking Ollama for a model) and close it, or launch with a smaller --context", err)
	}
	return err
}

func newClient(self hw.Info, state *config.Leader) *leader.Client {
	return &leader.Client{Name: self.Hostname, State: state, Port: protocol.Port, HTTP: &http.Client{Timeout: 10 * time.Second}}
}

// selectedMembers finds the members selected last time that are paired with
// this leader and answer now.
func selectedMembers(ctx context.Context, state *config.Leader, client *leader.Client) ([]discovery.Member, error) {
	if len(state.Selected) == 0 {
		return nil, nil
	}
	var extra []netip.Addr
	for _, pm := range state.Members {
		if a, err := netip.ParseAddr(pm.LastAddr); err == nil {
			extra = append(extra, a)
		}
	}
	found, err := discovery.Scan(ctx, discovery.Options{Port: protocol.Port, Timeout: 1500 * time.Millisecond, MaxHosts: 1022, Extra: extra, Sign: client.Sign})
	if err != nil {
		return nil, err
	}
	var out []discovery.Member
	why := map[string]string{} // selected member ID → why it can't be used
	for _, m := range found {
		id := m.Status.ID
		if !state.IsSelected(id) {
			continue
		}
		if ui.Outdated(m.Status) != "" {
			why[id] = ui.Outdated(m.Status) + "; update Caravan there and restart \"caravan join\""
			continue
		}
		switch pair := client.PairState(ctx, m.Addr, id, m.Status.Paired); {
		case pair == leader.NoAnswer:
			why[id] = "was found but didn't answer the pairing check (is the network busy, e.g. a model loading?)"
		case pair != leader.Paired:
			why[id] = "answered, but isn't paired with this leader any more; select it in \"caravan\" to pair again"
		case !m.Status.Details:
			why[id] = "answered, but didn't send its details (is the clock on both machines right?)"
		case m.Status.Llama == "":
			why[id] = "has no llama.cpp: \"caravan join\" there couldn't download it (its window says why); restart it once it's online"
		default:
			out = append(out, m)
		}
	}
	for _, id := range state.Selected {
		used := false
		for _, m := range out {
			used = used || m.Status.ID == id
		}
		if used {
			continue
		}
		reason, ok := why[id]
		if !ok {
			reason = "wasn't found on the network (is \"caravan join\" running there?)"
		}
		fmt.Printf("  %s %s; continuing without it.\n", state.Members[id].Name, reason)
	}
	return out, nil
}

// launchModel plans, starts the members and runs the model until stopped.
// launchOptions are the choices the user can make for a launch.
type launchOptions struct {
	Context uint64 // tokens; 0 = the Modelfile's if it fits, else suggested
	Cache   int    // 16 or 8; 0 = the model's setting (normally 16)
	UseAll  bool   // use every selected machine
	NoDraft bool   // no speculation: neither MTP nor a draft model
	Draft   int    // MTP draft tokens for this launch (0 = the usual choice)
	On      string // run the whole model on this member (as the user typed it)
	// Exclude: members left out of this launch (by ID), after they dropped
	// out of the previous one; the selection stays as it is.
	Exclude []string
	// Ready, if set, runs (in its own goroutine) once the model is up, with
	// whether it's split across machines. "caravan tune" uses it.
	Ready func(split bool)
	// NoRecord: don't count replies' speeds for MTP tuning ("caravan tune"
	// records its own).
	NoRecord bool
}

func launchModel(ctx context.Context, client *leader.Client, self hw.Info, members []discovery.Member, om ollama.Model, opt launchOptions) error {
	// One model at a time: check before touching any machine.
	if err := writePID(); err != nil {
		return err
	}
	defer removePID()
	stopLeftover()
	if err := checkAPIPort(); err != nil {
		return err
	}

	in, err := llamaInstall(ctx, true)
	if err != nil {
		return err
	}
	v, err := llamacpp.VersionOf(in)
	if err != nil {
		return fmt.Errorf("llama-server --version failed: %v", err)
	}
	if !llamacpp.Matches(v) {
		return fmt.Errorf("this machine's llama.cpp is %q, not the pinned %s; every machine must run the same version", firstLine(v), llamacpp.Version)
	}
	p, err := loadProfile(om)
	if err != nil {
		return err
	}
	if !p.Supported {
		return fmt.Errorf("%s can't run with Caravan: %s", om.Name, p.Problem())
	}
	if p.IsLooped() && len(members) > 0 {
		fmt.Println("  (This model repeats some layers per token; llama.cpp can't split such a model across machines, so it runs on this PC.)")
	}

	// Members with the most free GPU memory first (the planner's order).
	sort.SliceStable(members, func(i, j int) bool {
		return members[i].Status.Machine.TotalGPUFree() > members[j].Status.Machine.TotalGPUFree()
	})
	machines := []planner.Machine{planner.FromInfo(self, true)}
	notes := []string{self.InUseNote("This PC")}
	for _, m := range members {
		machines = append(machines, planner.FromInfo(m.Status.Machine, false))
		notes = append(notes, m.Status.Machine.InUseNote(m.Status.Machine.Hostname))
	}
	printNotes(notes)
	model := planModel(om, p)
	if opt.NoDraft {
		// No draft model to load, so don't keep room for it.
		model.Draft, model.DraftProfile, model.DraftSharesContext = 0, nil, false
	}

	bits := opt.Cache
	if bits == 0 {
		bits = client.State.CacheBits(om.Name)
	}
	onName := ""
	if opt.On != "" {
		if opt.UseAll {
			return errors.New("--on and --use-all don't go together")
		}
		if onName, err = findMember(opt.On, members); err != nil {
			return err
		}
	}
	fit := planner.FitContextOn(model, machines, 1, bits, onName)
	if fit.Err != nil {
		return fmt.Errorf("%s won't fit: %v", om.Name, fit.Err)
	}
	ctxTokens, why, err := planner.ChooseContext(fit, om.SetContext(), opt.Context)
	if err != nil {
		return err
	}
	if len(opt.Exclude) > 0 && why == "--context" {
		why = "as before, without the member that dropped out"
	}
	plan, err := planner.Best(model, machines, planner.Options{Context: ctxTokens, CacheBits: bits, Seqs: 1, UseAll: opt.UseAll, On: onName})
	if err != nil {
		return err
	}
	fmt.Printf("%s with %s context, %d-bit cache (%s)\n", om.Name, tokens(ctxTokens), bits, why)
	for _, part := range plan.Parts {
		ram := ""
		if part.RAM > 0 && plan.UsesRAM() {
			ram = fmt.Sprintf(" + %s RAM", gb(part.RAM))
		}
		fmt.Printf("  %-28s %s, %s GPU%s\n", part.Machine, layerRange(part), gb(part.GPU), ram)
	}
	if plan.OnMember() {
		fmt.Println("  Whole model on a member: this PC serves the API.")
	}
	if plan.CPULayers > 0 {
		fmt.Printf("  %d layers on this PC's CPU: this will be slow. The model doesn't fit on the GPUs: select more members, use a shorter context, or close programs that use the GPU.\n", plan.CPULayers)
	}

	// Members in the plan: check their llama.cpp, start their RPC servers.
	used, err := planMembers(plan, members)
	if err != nil {
		return err
	}
	for _, m := range used {
		if err := memberLlamaProblem(m.Status); err != nil {
			return err
		}
	}
	for _, m := range used {
		viaKind, _ := netinfo.LinkInfo(m.Via)
		if n := wifiNote(m.Status.Machine.Hostname, m.Status.Link.Kind, viaKind, m.Ping); n != "" {
			fmt.Println("  " + n)
		}
	}
	localDevs, err := localDevices(in)
	if err != nil {
		return err
	}
	devices := [][]launch.Device{localDevs}
	var rpcAddrs []string
	var running []launch.Member
	r := &launch.Runner{Client: client}
	rpcIndex := 0
	for _, m := range used {
		name := m.Status.Machine.Hostname
		if b := m.Status.LlamaBuild; b != "" {
			fmt.Printf("Starting the RPC server on %s (llama.cpp %s)…\n", name, b)
		} else {
			fmt.Printf("Starting the RPC server on %s…\n", name)
		}
		sctx, cancel := context.WithTimeout(ctx, 60*time.Second)
		addr, err := client.StartRPC(sctx, m.Addr, m.Status.ID)
		cancel()
		if err != nil {
			stopMembers(client, running)
			return fmt.Errorf("starting %s: %w", name, err)
		}
		running = append(running, launch.Member{Name: name, Addr: m.Addr, ID: m.Status.ID})
		rpcAddrs = append(rpcAddrs, addr)
		var devs []launch.Device
		for _, g := range m.Status.Machine.GPUs {
			devs = append(devs, launch.Device{Name: "RPC" + strconv.Itoa(rpcIndex), FreeMiB: g.MemFree / mib})
			rpcIndex++
		}
		devices = append(devices, devs)
	}

	llamaPort, err := freePort()
	if err != nil {
		return err
	}
	cfg := launch.Config{
		Weights: om.Weights, Vision: om.Vision, Context: ctxTokens, CacheBits: bits,
		Plan: plan, Devices: devices, RPC: rpcAddrs,
		Params: om.Params, Port: llamaPort, Alias: om.Name,
	}
	spec := chooseSpeculation(p.HasMTP, om.Draft, model.DraftSharesContext, plan.Machines, opt.NoDraft || plan.SideOnCPU && !p.HasMTP)
	if plan.SideOnCPU && !p.HasMTP && om.Draft != "" && !opt.NoDraft {
		spec.Note = "Not using the draft model: this PC has no GPU room for it."
	}
	split := plan.Machines > 1
	if p.HasMTP {
		mtp := decideMTP(client.State, om.WeightsID(), split, modelDrafts(om.Params), opt.Draft, opt.NoDraft)
		spec = speculation{MTP: mtp.Drafts, Note: mtp.Note}
		// When tuning, count each reply's speed for the draft count in use.
		if !opt.NoRecord {
			r.OnReply = func(rep launch.Reply) {
				if msg := recordMTP(client.State, om.WeightsID(), split, mtp.Drafts, rep.Tokens, rep.TokS); msg != "" {
					fmt.Println("  " + msg)
					client.SaveState()
				} else if client.State.IsMTPAuto(om.WeightsID()) {
					client.SaveState()
				}
			}
		}
	}
	cfg.MTP, cfg.Draft = spec.MTP, spec.Draft
	if cfg.Draft != "" {
		if g, err := gguf.Open(cfg.Draft); err == nil {
			cfg.DraftSpec = draftSpecType(g.Arch())
		}
	}
	if spec.Note != "" {
		fmt.Println("  (" + spec.Note + ")")
	}
	r.Llama, r.Config, r.Members, r.Out = in, cfg, running, os.Stdout
	r.Proxy = launch.Proxy{Target: fmt.Sprintf("http://127.0.0.1:%d", llamaPort), System: om.System, Stop: launch.StopWords(om.Params)}
	r.ProxyAddr = apiAddr()

	// Only once it runs, so clients never list a model that failed to load.
	r.OnReady = func() {
		if !client.State.NoPi {
			registerPi(pi.Model{
				ID: om.Name, ContextWindow: ctxTokens,
				Vision: om.Vision != "", Thinking: p.Thinking, Efforts: p.Efforts,
			})
		}
		if !client.State.NoOpenCode {
			registerOpenCode(opencode.Model{ID: om.Name, Context: ctxTokens, Vision: om.Vision != "", Thinking: p.Thinking}, false)
		}
	}
	// Once it runs, watch for apps loading models onto the GPU through
	// Ollama.
	ready := r.OnReady
	r.OnReady = func() {
		if ready != nil {
			ready()
		}
		go watchOllama(ctx, 30*time.Second, ollama.Running, func(s string) { fmt.Println("  " + s) })
		if opt.Ready != nil {
			go opt.Ready(split)
		}
	}
	return r.Run(ctx)
}

// slowPing is a round trip that a cable doesn't take: on ethernet a small
// request takes well under a millisecond, on wifi several.
const slowPing = 2 * time.Millisecond

// wifiNote warns when a member is reached over wifi, which makes a split
// model slow: the member or this PC says so, or the ping gives it away
// (say the member has a cable, but its system sends the traffic over its
// wifi). "" when it looks fine.
func wifiNote(name, memberKind, viaKind string, ping time.Duration) string {
	const fix = "a split model is much faster over a cable (see \"Wifi and ethernet on the same network\" in the guide)"
	switch {
	case memberKind == "wifi":
		return fmt.Sprintf("%s is on wifi (ping %s): %s.", name, ping.Round(100*time.Microsecond), fix)
	case viaKind == "wifi":
		return fmt.Sprintf("This PC reaches %s over its wifi (ping %s): %s.", name, ping.Round(100*time.Microsecond), fix)
	case ping >= slowPing:
		return fmt.Sprintf("%s answers in %s, which looks like wifi somewhere on the way (a cable takes under 1 ms): %s.", name, ping.Round(100*time.Microsecond), fix)
	}
	return ""
}

// findMember finds the member --on names among those that answered: by ID,
// hostname (case ignored) or the unique start of a hostname. It returns the
// hostname, which is the member's name in plans.
func findMember(query string, members []discovery.Member) (string, error) {
	q := strings.ToLower(query)
	var prefix []string
	for _, m := range members {
		name := m.Status.Machine.Hostname
		if m.Status.ID == query || strings.ToLower(name) == q {
			return name, nil
		}
		if strings.HasPrefix(strings.ToLower(name), q) {
			prefix = append(prefix, name)
		}
	}
	switch len(prefix) {
	case 1:
		return prefix[0], nil
	case 0:
		var names []string
		for _, m := range members {
			names = append(names, m.Status.Machine.Hostname)
		}
		if len(names) == 0 {
			return "", fmt.Errorf("no selected member answered, so the model can't go on %q", query)
		}
		return "", fmt.Errorf("%q isn't one of the selected members that answered (%s)", query, strings.Join(names, ", "))
	}
	return "", fmt.Errorf("%q matches more than one member (%s)", query, strings.Join(prefix, ", "))
}

// planMembers is the members a plan uses, in plan order.
func planMembers(plan planner.Plan, members []discovery.Member) ([]discovery.Member, error) {
	var used []discovery.Member
	taken := map[int]bool{}
	for _, part := range plan.Parts[1:] {
		found := false
		for i, m := range members {
			if !taken[i] && m.Status.Machine.Hostname == part.Machine {
				used, taken[i], found = append(used, m), true, true
				break
			}
		}
		if !found {
			return nil, fmt.Errorf("the plan uses %s, which didn't answer", part.Machine)
		}
	}
	return used, nil
}

// memberLlamaProblem says why a member's llama.cpp can't join this
// leader's launch, or nil. The leader checks the member's version line
// against its own pin: the member's own LlamaMatch only says it matches the
// pin of the Caravan it runs, which may be older.
func memberLlamaProblem(st protocol.Status) error {
	name := st.Machine.Hostname
	if st.Llama == "" {
		return fmt.Errorf("%s has no llama.cpp yet (it downloads when \"caravan join\" starts)", name)
	}
	if !llamacpp.Matches(st.Llama) {
		return fmt.Errorf("%s runs llama.cpp %q, but this leader needs %s; update Caravan there and restart \"caravan join\" (it downloads the matching llama.cpp)",
			name, firstLine(st.Llama), llamacpp.Version)
	}
	return nil
}

// speculation is how a launch guesses ahead: MTP, a draft model, or neither.
type speculation struct {
	MTP   int    // MTP draft tokens; 0 = none
	Draft string // draft model file
	Note  string // why speculation was left out, for the user
}

// chooseSpeculation picks the speculation for a launch: MTP when the model
// has a head, else Ollama's draft model when there is one, else none.
// noDraft (--no-draft) turns it all off.
func chooseSpeculation(hasMTP bool, draft string, draftSharesContext bool, machines int, noDraft bool) speculation {
	switch {
	case noDraft:
		if hasMTP || draft != "" {
			return speculation{Note: "Speculation off (--no-draft)."}
		}
		return speculation{}
	case hasMTP:
		return speculation{MTP: config.DefaultMTPDrafts}
	case draft == "":
		return speculation{}
	case draftSharesContext && machines > 1:
		// A draft that shares the main model's context cache (Gemma 4
		// assistants) reads that cache for every draft token. Split across
		// machines, that's a network round trip each time: measured 1 tok/s
		// with it, so leave it out.
		return speculation{Note: "Not using the draft model: it shares the context with the main model, which is split across machines; that made it ~1 tok/s."}
	}
	return speculation{Draft: draft}
}

// registerPi adds or updates the model in pi agent's models.json, so pi
// knows its context, and says what it did. Failing here doesn't stop the
// launch: the API works without it.
func registerPi(m pi.Model) {
	dir, err := pi.Dir()
	if err != nil {
		return
	}
	res, err := pi.Register(dir, "http://"+apiAddr()+"/v1", m)
	switch {
	case err != nil:
		fmt.Printf("  pi: couldn't register the model: %v\n", err)
	case res == pi.Updated:
		fmt.Printf("  pi: registered as %s/%s with %s context (open /model in pi to pick it up; backup: %s)\n",
			pi.Provider, m.ID, tokens(m.ContextWindow), filepath.Join(dir, pi.BackupName))
	case res == pi.Unchanged:
		fmt.Printf("  pi: use %s/%s (already registered with %s context)\n", pi.Provider, m.ID, tokens(m.ContextWindow))
	}
}

// registerOpenCode adds or updates the model in OpenCode's opencode.json.
// At a launch (create false) it only updates a config that "caravan setup
// opencode" has set up; it returns whether it did anything.
func registerOpenCode(m opencode.Model, create bool) error {
	dir, err := opencode.Dir()
	if err != nil {
		return err
	}
	res, err := opencode.Register(dir, "http://"+apiAddr()+"/v1", m, create)
	if err != nil {
		fmt.Printf("  OpenCode: couldn't add the model: %v\n", err)
		return err
	}
	ctx := "its context once it's launched"
	if m.Context > 0 {
		ctx = tokens(m.Context) + " context"
	}
	switch res {
	case opencode.Updated:
		backup := ""
		if _, err := os.Stat(filepath.Join(dir, opencode.BackupName)); err == nil {
			backup = "; backup: " + filepath.Join(dir, opencode.BackupName)
		}
		fmt.Printf("  OpenCode: added as %s/%s with %s (pick it with /models%s)\n", opencode.Provider, m.ID, ctx, backup)
	case opencode.Unchanged:
		fmt.Printf("  OpenCode: use %s/%s (already added with %s)\n", opencode.Provider, m.ID, ctx)
	}
	return nil
}

// localDevices lists this machine's llama.cpp devices.
func localDevices(in llamacpp.Install) ([]launch.Device, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, in.Exe("llama-server"), "--list-devices")
	cmd.Env = in.Env()
	out, err := cmd.CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("llama-server --list-devices: %v\n%s", err, out)
	}
	return launch.ParseDevices(string(out)), nil
}

func stopMembers(client *leader.Client, ms []launch.Member) {
	for _, m := range ms {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		client.StopRPC(ctx, m.Addr, m.ID)
		cancel()
	}
}

// The PID file lets "caravan stop" find the running leader.
func pidPath() (string, error) {
	base, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(base, "caravan", "leader.pid"), nil
}

func writePID() error {
	p, err := pidPath()
	if err != nil {
		return err
	}
	if b, err := os.ReadFile(p); err == nil {
		if pid, _ := strconv.Atoi(strings.TrimSpace(string(b))); pid > 0 && processAlive(pid) {
			return fmt.Errorf("a model is already running (process %d); run \"caravan stop\" first", pid)
		}
	}
	os.MkdirAll(filepath.Dir(p), 0o755)
	return os.WriteFile(p, []byte(strconv.Itoa(os.Getpid())), 0o644)
}

func removePID() {
	if p, err := pidPath(); err == nil {
		os.Remove(p)
	}
}

func runStop(args []string) error {
	fs := flag.NewFlagSet("stop", flag.ExitOnError)
	withOllama := fs.Bool("ollama", false, "also unload Ollama's models, to free this PC's GPU from them too")
	fs.Usage = func() {
		fmt.Println("Usage: caravan stop [--ollama]\n\nStops the running model and everything Caravan started for it: llama-server here\n(also one an earlier Caravan left running) and the members' RPC servers. Then\nshows each machine's free GPU memory.")
		fs.PrintDefaults()
	}
	fs.Parse(args)

	if err := stopLeader(); err != nil {
		return err
	}
	stopLeftover()

	state, err := config.LoadLeader()
	if err != nil {
		return err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	if *withOllama {
		freeOllamaGPU(ctx)
	}
	self := hw.Detect()
	client := newClient(self, state)
	members := pairedMembers(ctx, state, client)
	stopped := false
	for _, m := range members {
		if m.Status.RPCRunning {
			if err := client.StopRPC(ctx, m.Addr, m.Status.ID); err != nil {
				fmt.Printf("%s: couldn't stop its RPC server: %v (it stops on its own within a minute)\n", m.Status.Machine.Hostname, err)
				continue
			}
			fmt.Printf("Stopped the RPC server on %s.\n", m.Status.Machine.Hostname)
			stopped = true
		}
	}
	if stopped {
		time.Sleep(time.Second) // let the members release their GPU memory
		members = pairedMembers(ctx, state, client)
	}

	// What's free now, everywhere.
	fmt.Printf("\nFree GPU memory: this PC %s", gb(self.TotalGPUFree()))
	for _, m := range members {
		fmt.Printf(" · %s %s", m.Status.Machine.Hostname, gb(m.Status.Machine.TotalGPUFree()))
	}
	fmt.Println()
	notes := []string{self.InUseNote("This PC")}
	for _, m := range members {
		notes = append(notes, m.Status.Machine.InUseNote(m.Status.Machine.Hostname))
	}
	printNotes(notes)
	if !*withOllama {
		if loaded, _ := ollama.Running(ctx); len(loaded) > 0 {
			var names []string
			for _, m := range loaded {
				names = append(names, m.Name)
			}
			fmt.Printf("  Ollama has %s loaded; \"caravan stop --ollama\" unloads it.\n", strings.Join(names, ", "))
		}
	}
	return nil
}

// stopLeader stops the "caravan" running a model, if any; it stops its
// llama-server and members on the way out.
func stopLeader() error {
	p, err := pidPath()
	if err != nil {
		return err
	}
	b, err := os.ReadFile(p)
	pid, _ := strconv.Atoi(strings.TrimSpace(string(b)))
	if err != nil || pid <= 0 || !processAlive(pid) {
		os.Remove(p)
		fmt.Println("No model is running.")
		return nil
	}
	if err := stopProcess(pid); err != nil {
		return err
	}
	for i := 0; i < 40 && processAlive(pid); i++ {
		time.Sleep(500 * time.Millisecond)
	}
	if processAlive(pid) {
		return fmt.Errorf("process %d is still stopping", pid)
	}
	fmt.Println("Stopped the model.")
	return nil
}

// pairedMembers finds this leader's paired members where they were last
// seen (and by broadcast; no sweep, so stopping stays quick), with their details.
func pairedMembers(ctx context.Context, state *config.Leader, client *leader.Client) []discovery.Member {
	var addrs []netip.Addr
	for _, pm := range state.Members {
		if a, err := netip.ParseAddr(pm.LastAddr); err == nil {
			addrs = append(addrs, a)
		}
	}
	if len(addrs) == 0 {
		return nil
	}
	found, err := discovery.Scan(ctx, discovery.Options{Port: protocol.Port, Timeout: 1500 * time.Millisecond, MaxHosts: 0, Extra: addrs, Sign: client.Sign})
	if err != nil {
		return nil
	}
	var out []discovery.Member
	for _, m := range found {
		if _, ok := state.Members[m.Status.ID]; ok && m.Status.Details {
			out = append(out, m)
		}
	}
	return out
}

// layerRange describes a part's GPU layers, e.g. "layers 0–23".
func layerRange(p planner.Part) string {
	switch p.Layers {
	case 0:
		return "no layers"
	case 1:
		return fmt.Sprintf("layer %d", p.FirstLayer)
	}
	return fmt.Sprintf("layers %d–%d", p.FirstLayer, p.FirstLayer+p.Layers-1)
}

// printNotes prints the non-empty notes, e.g. about GPUs other programs are
// using.
func printNotes(notes []string) {
	for _, n := range notes {
		if n != "" {
			fmt.Println("  " + n)
		}
	}
}
