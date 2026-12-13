package ui

import (
	"errors"
	"fmt"
	"strings"

	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"

	"github.com/ACooperDev/caravan/internal/config"
	"github.com/ACooperDev/caravan/internal/ollama"
	"github.com/ACooperDev/caravan/internal/planner"
)

// Candidate is a model the user can pick.
type Candidate struct {
	Name string
	// WeightsID names the model's weights, which its variants share: MTP
	// tuning is saved for it.
	WeightsID string
	Model     planner.Model
	Err       error // the model couldn't be read
	// SetContext is the context its Ollama Modelfile sets (num_ctx); 0 if
	// it sets none. Ollama is false for files added with "caravan add".
	SetContext uint64
	Ollama     bool
	// Drafts is the model's MTP draft_num_predict (from the Modelfile or
	// Ollama); -1 if it sets none.
	Drafts int
}

// mtpID is what the model's MTP tuning is saved under.
func (c Candidate) mtpID() string {
	if c.WeightsID != "" {
		return c.WeightsID
	}
	return c.Name
}

// ModelLoader lists the models to choose from.
type ModelLoader func() ([]Candidate, error)

// ModelRow is one model with its fit on the selected machines.
type ModelRow struct {
	Candidate
	Fit planner.Fit
	// Context and Plan are what a launch would use: the Modelfile's set
	// context if it fits, else the suggested one (planner.ChooseContext).
	Context uint64
	Plan    planner.Plan
	Note    string // why that context
	// On is the member to run the whole model on ("" = automatic), chosen
	// with o.
	On string
}

// planRow works out a row's fit and the plan a launch would use.
func planRow(r *ModelRow, machines []planner.Machine, bits int) {
	r.Fit = planner.FitContextOn(r.Model, machines, 1, bits, r.On)
	r.Context, r.Plan, r.Note = r.Fit.Suggested, r.Fit.Plan, ""
	if r.Fit.Err != nil {
		return
	}
	ctx, note, err := planner.ChooseContext(r.Fit, r.SetContext, 0)
	if err != nil {
		return
	}
	r.Context, r.Note = ctx, note
	if ctx != r.Fit.Suggested {
		if p, err := planner.Best(r.Model, machines, planner.Options{Context: ctx, CacheBits: r.Fit.Bits, Seqs: 1, On: r.On}); err == nil {
			r.Plan = p
		}
	}
}

type modelsDoneMsg struct {
	rows []ModelRow
	err  error
}

// planMachines is the leader plus the selected members, for the planner.
func (m Model) planMachines() []planner.Machine {
	ms := []planner.Machine{planner.FromInfo(m.self, true)}
	for _, r := range m.result.Selected {
		ms = append(ms, planner.FromInfo(r.Member.Status.Machine, false))
	}
	planner.SortMembers(ms)
	return ms
}

// cacheBits is the context cache a model is set to (16 unless set to 8).
func (m Model) cacheBits(name string) int {
	if m.client == nil || m.client.State == nil {
		return 16
	}
	return m.client.State.CacheBits(name)
}

func (m Model) loadModelsCmd() tea.Cmd {
	load, machines := m.loadModels, m.planMachines()
	bitsFor := m.cacheBits
	return func() tea.Msg {
		cands, err := load()
		if err != nil {
			return modelsDoneMsg{err: err}
		}
		rows := make([]ModelRow, len(cands))
		for i, c := range cands {
			rows[i] = ModelRow{Candidate: c}
			if c.Err == nil {
				planRow(&rows[i], machines, bitsFor(c.Name))
			}
		}
		return modelsDoneMsg{rows: rows}
	}
}

func (m Model) updateModels(k tea.KeyPressMsg) (tea.Model, tea.Cmd) {
	switch k.String() {
	case "q", "ctrl+c":
		m.finished = true
		m.result.Confirmed = false
		return m, tea.Quit
	case "esc":
		m.mode = modeList
		m.message = ""
	case "up", "k":
		if m.modelCursor > 0 {
			m.modelCursor--
		}
	case "down", "j":
		if m.modelCursor < len(m.modelRows)-1 {
			m.modelCursor++
		}
	case "s":
		// MTP for the highlighted model: the model's own draft_num_predict,
		// or tuned by Caravan (it tries a few draft counts over several
		// launches and keeps the fastest). Remembered.
		if m.loadingModels || len(m.modelRows) == 0 || m.client == nil || m.client.State == nil {
			break
		}
		r := m.modelRows[m.modelCursor]
		if r.Model.Profile == nil || !r.Model.Profile.HasMTP {
			m.setNotice(r.Name + " has no MTP head, so there's nothing to tune.")
			break
		}
		auto := !m.client.State.IsMTPAuto(r.mtpID())
		m.client.State.SetMTPAuto(r.mtpID(), auto)
		name := r.Name
		for i, o := range m.modelRows {
			if i != m.modelCursor && o.mtpID() == r.mtpID() {
				name += " and its variants"
				break
			}
		}
		if err := m.client.SaveState(); err != nil {
			m.setError("Couldn't save the setting: " + err.Error())
			break
		}
		if auto {
			m.setNotice("MTP for " + name + ": tuned. Over the next few launches Caravan tries a few draft counts and keeps the fastest.")
		} else {
			m.setNotice("MTP for " + name + ": the model's own setting (draft_num_predict).")
		}
	case "c":
		// Switch the highlighted model between the 16-bit and 8-bit context
		// cache, and remember it.
		if m.loadingModels || len(m.modelRows) == 0 {
			break
		}
		r := &m.modelRows[m.modelCursor]
		if r.Err != nil || r.Model.Profile == nil {
			break
		}
		bits := 8
		if r.Fit.Bits == 8 {
			bits = 16
		}
		planRow(r, m.planMachines(), bits)
		if m.client != nil && m.client.State != nil {
			m.client.State.SetCacheBits(r.Name, bits)
			if err := m.client.SaveState(); err != nil {
				m.setError("Couldn't save the setting: " + err.Error())
				break
			}
		}
		m.setNotice(fmt.Sprintf("%s now uses the %d-bit context cache.", r.Name, bits))
	case "o":
		// Cycle where the highlighted model runs: automatic, then the whole
		// model on each selected member.
		if m.loadingModels || len(m.modelRows) == 0 {
			break
		}
		r := &m.modelRows[m.modelCursor]
		if r.Err != nil || r.Model.Profile == nil {
			break
		}
		if len(m.result.Selected) == 0 {
			m.setError("No members selected: to run a model on one, select it first (esc).")
			break
		}
		choices := []string{""}
		for _, s := range m.result.Selected {
			choices = append(choices, name(s))
		}
		next := 0
		for i, c := range choices {
			if c == r.On {
				next = (i + 1) % len(choices)
			}
		}
		r.On = choices[next]
		planRow(r, m.planMachines(), r.Fit.Bits)
		if r.On == "" {
			m.setNotice(r.Name + ": placed automatically.")
		} else if r.Fit.Err != nil {
			m.setError(r.Name + " on " + r.On + ": " + r.Fit.Err.Error() + ".")
		} else {
			m.setNotice(r.Name + ": the whole model on " + r.On + "; this PC serves the API.")
		}
	case "enter":
		if m.loadingModels || len(m.modelRows) == 0 {
			break
		}
		r := m.modelRows[m.modelCursor]
		switch {
		case errors.Is(r.Err, ollama.ErrNotGGUF):
			m.setError(r.Name + " can't run with Caravan: " + r.Err.Error() + ".")
		case r.Err != nil:
			m.setError(r.Name + " can't be read: " + r.Err.Error())
		case !r.Model.Profile.Supported:
			m.setError(r.Name + " can't run with Caravan: " + r.Model.Profile.Problem() + ".")
		case r.Fit.Err != nil:
			m.setError(r.Name + " won't fit: " + r.Fit.Err.Error() + ". Select more machines (esc).")
		default:
			m.finished = true
			m.result.Confirmed = true
			m.result.Model = r
			return m, tea.Quit
		}
	}
	return m, nil
}

func (m Model) viewModels(b *strings.Builder) {
	names := []string{m.self.Hostname}
	for _, r := range m.result.Selected {
		names = append(names, name(r))
	}
	fmt.Fprintf(b, "Models for %s\n", strings.Join(names, " + "))
	writeNotes(b, m.gpuInUse(true))
	b.WriteString("\n")
	if m.loadingModels {
		b.WriteString("  Reading models…\n")
		return
	}
	cols := []string{"Model", "Params", "Size", "Runs on", "Max context", "Set context", "Suggested context", "Cache", "MTP"}
	lines := [][]string{}
	for _, r := range m.modelRows {
		lines = append(lines, append(modelLine(r), m.mtpLabel(r)))
	}
	widths := make([]int, len(cols))
	for _, l := range append([][]string{cols}, lines...) {
		for i, c := range l {
			widths[i] = max(widths[i], lipgloss.Width(c))
		}
	}
	format := func(l []string) string {
		var s strings.Builder
		for i, c := range l {
			s.WriteString(c + strings.Repeat(" ", widths[i]-lipgloss.Width(c)))
			if i < len(l)-1 {
				s.WriteString("   ")
			}
		}
		return s.String()
	}
	b.WriteString("  " + headStyle.Render(format(cols)) + "\n")
	for i, l := range lines {
		line := format(l)
		r := m.modelRows[i]
		switch {
		case i == m.modelCursor:
			line = cursorStyle.Render(line)
		case r.Err != nil || r.Fit.Err != nil || (r.Model.Profile != nil && !r.Model.Profile.Supported):
			line = dimStyle.Render(line)
		}
		b.WriteString("  " + line + "\n")
	}
	b.WriteString("\n  " + dimStyle.Render("Runs on: the leader's GPU, members' GPUs, and the leader's RAM when the GPUs are full.") + "\n")
	b.WriteString("  " + dimStyle.Render("Max context: the most the model can use. Set context: its Modelfile's num_ctx. Suggested context: what fits here for agent work. k = 1024 tokens.") + "\n")
	if len(m.modelRows) > 0 {
		r := m.modelRows[m.modelCursor]
		if r.Err == nil && r.Fit.Err == nil && r.Model.Profile != nil && r.Model.Profile.Supported {
			b.WriteString("\n" + planDetail(r) + "\n")
		}
	}
}

func modelLine(r ModelRow) []string {
	params, size, supported := "—", "—", "—"
	if r.Model.Profile != nil {
		params = r.Model.Profile.ParamsLabel()
		size = gb(r.Model.Profile.Weights() + r.Model.Vision + r.Model.Draft)
		supported = ctxLabel(r.Model.Profile.MaxContext)
	}
	set := setLabel(r)
	switch {
	case r.Err != nil:
		label := "can't read"
		if errors.Is(r.Err, ollama.ErrNotGGUF) {
			label = "Ollama only"
		}
		return []string{r.Name, params, size, label, supported, set, "—", "—"}
	case !r.Model.Profile.Supported:
		return []string{r.Name, params, size, r.Model.Profile.ProblemLabel(), supported, set, "—", "—"}
	case r.Fit.Err != nil:
		return []string{r.Name, params, size, "won't fit", supported, set, "—", cacheLabel(r.Fit.Bits)}
	}
	return []string{r.Name, params, size, runsOn(r.Plan), supported, set, ctxLabel(r.Fit.Suggested), cacheLabel(r.Fit.Bits)}
}

// runsOn says where a plan puts the model: the leader's GPU, plus members,
// plus the leader's RAM.
func runsOn(p planner.Plan) string {
	if p.OnMember() {
		if p.Machines == 2 {
			return "on " + p.Parts[1].Machine
		}
		return fmt.Sprintf("%d members", p.Machines-1)
	}
	s := "leader"
	switch members := p.Machines - 1; {
	case members == 1:
		s += " + 1 member"
	case members > 1:
		s += fmt.Sprintf(" + %d members", members)
	}
	if p.ExpertsInRAM > 0 || p.CPULayers > 0 {
		s += " + RAM"
	}
	return s
}

// setLabel shows the Modelfile's context, and whether it fits here.
func setLabel(r ModelRow) string {
	if r.SetContext == 0 {
		if r.Ollama {
			return "Ollama default"
		}
		return "—"
	}
	s := ctxLabel(r.SetContext)
	if r.Err != nil || r.Fit.Err != nil || r.Model.Profile == nil {
		return s
	}
	switch {
	case r.SetContext <= r.Fit.Max():
	case r.Fit.Bits == 16 && r.SetContext <= r.Fit.MaxContextQ8:
		s += " (needs 8-bit)"
	default:
		s += " (too big here)"
	}
	return s
}

func cacheLabel(bits int) string {
	if bits == 8 {
		return "8-bit"
	}
	return "16-bit"
}

// ctxLabel writes a context in thousands of tokens (k = 1024, as
// llama.cpp counts: 65536 is 64k).
func ctxLabel(n uint64) string {
	if n == 0 {
		return "—"
	}
	if n%1024 == 0 {
		return fmt.Sprintf("%dk", n/1024)
	}
	return fmt.Sprintf("%d", n)
}

// planDetail says where the highlighted model would go.
func planDetail(r ModelRow) string {
	var b strings.Builder
	fmt.Fprintf(&b, "  Launches with %s context (%s):\n", ctxLabel(r.Context), r.Note)
	for _, p := range r.Plan.Parts {
		if p.Layers == 0 {
			continue
		}
		ram := ""
		if p.RAM > 0 {
			ram = " + " + gb(p.RAM) + " RAM"
		}
		layers := fmt.Sprintf("layers %d–%d", p.FirstLayer, p.FirstLayer+p.Layers-1)
		if p.Layers == 1 {
			layers = fmt.Sprintf("layer %d", p.FirstLayer)
		}
		fmt.Fprintf(&b, "  %s: %s, %s GPU%s\n", p.Machine, layers, gb(p.GPU), ram)
	}
	if r.Plan.OnMember() {
		fmt.Fprintf(&b, "  This PC serves the API")
		if r.Plan.SideOnCPU && r.Model.Vision > 0 {
			fmt.Fprintf(&b, " and runs the vision model on its CPU")
		}
		b.WriteString(".\n")
	}
	max := fmt.Sprintf("  Largest context that fits here: %s with the 16-bit cache, %s with 8-bit; the model supports %s.",
		ctxLabel(r.Fit.MaxContext), ctxLabel(r.Fit.MaxContextQ8), ctxLabel(r.Model.Profile.MaxContext))
	if r.Model.Profile.HasMTP {
		max += " MTP speculation on."
	}
	b.WriteString(dimStyle.Render(max))
	return b.String()
}

// mtpLabel shows a model's MTP draft count: "—" without an MTP head; the
// model's draft_num_predict ("off" for 0); or, when Caravan tunes it,
// "auto", then the count it found for where the model would run
// ("auto: 2", "auto: off").
func (m Model) mtpLabel(r ModelRow) string {
	if r.Model.Profile == nil || !r.Model.Profile.HasMTP {
		return "—"
	}
	count := func(n int) string {
		if n == 0 {
			return "off"
		}
		return fmt.Sprint(n)
	}
	st := (*config.Leader)(nil)
	if m.client != nil {
		st = m.client.State
	}
	if st == nil || !st.IsMTPAuto(r.mtpID()) {
		if r.Drafts < 0 {
			return count(config.DefaultMTPDrafts)
		}
		return count(r.Drafts)
	}
	if n, done := config.TuneMTP(st.MTPSpeeds[config.MTPKey(r.mtpID(), r.Plan.Machines > 1)]); done {
		return "auto: " + count(n)
	}
	return "auto"
}
