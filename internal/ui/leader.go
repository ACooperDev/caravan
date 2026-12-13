// Package ui is the leader's terminal screen.
package ui

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"

	"github.com/ACooperDev/caravan/internal/discovery"
	"github.com/ACooperDev/caravan/internal/hw"
	"github.com/ACooperDev/caravan/internal/leader"
	"github.com/ACooperDev/caravan/internal/llamacpp"
	"github.com/ACooperDev/caravan/internal/protocol"
)

// Scanner finds members; the real one is discovery.Scan.
type Scanner func(ctx context.Context) ([]discovery.Member, error)

// Row is one member on the screen.
type Row struct {
	Member   discovery.Member
	State    leader.PairState
	Selected bool
	// Outdated: the member runs a different Caravan (another protocol) or
	// a different llama.cpp release, so it can't be used until it's
	// updated. Why says which, for the user.
	Outdated bool
	Why      string
}

// Outdated says why a member can't be used until Caravan is updated there,
// or "".
func Outdated(st protocol.Status) string {
	if st.Protocol != protocol.Version {
		return fmt.Sprintf("runs a different version of Caravan (protocol %d, this one %d)", st.Protocol, protocol.Version)
	}
	if llamacpp.Mismatch(st.Llama) {
		have := llamacpp.BuildOf(st.Llama)
		if have == "" {
			have = "another release"
		}
		return fmt.Sprintf("runs llama.cpp %s, this leader %s", have, llamacpp.Version)
	}
	return ""
}

// Result is what the user chose.
type Result struct {
	Confirmed bool     // false if the user quit
	Selected  []Row    // members selected (the leader is always included)
	Model     ModelRow // the model, with its plan
}

type mode int

const (
	modeList   mode = iota
	modeCode        // typing a pairing code
	modeModels      // choosing a model
)

// Model is the leader screen.
type Model struct {
	client *leader.Client
	scan   Scanner
	self   hw.Info
	// netNotes, if set, gives notes about the network to show under the
	// machines (a cable with no address, a member on another network).
	netNotes func() []string

	rows     []Row
	cursor   int
	scanning bool
	message  string // last notice or error, shown under the table
	isError  bool

	mode     mode
	pairing  *leader.Pairing
	pairRow  int
	code     string
	finished bool
	result   Result

	loadModels    ModelLoader
	lastModel     string
	modelRows     []ModelRow
	modelCursor   int
	loadingModels bool

	// LeaderLlama names the leader's own llama.cpp build ("own build",
	// "cuda13"…), shown in the machine list.
	LeaderLlama string
}

// New makes the leader screen. lastModel is highlighted in the model list.
// WithNetNotes sets where the screen gets its network notes from.
func (m Model) WithNetNotes(f func() []string) Model {
	m.netNotes = f
	return m
}

func New(client *leader.Client, scan Scanner, self hw.Info, models ModelLoader, lastModel string) Model {
	return Model{client: client, scan: scan, self: self, scanning: true, loadModels: models, lastModel: lastModel}
}

// Result returns the user's choice once the program has ended.
func (m Model) Result() Result { return m.result }

type scanDoneMsg struct {
	rows []Row
	err  error
}

type pairStartedMsg struct {
	row int
	p   *leader.Pairing
	err error
}

type pairFinishedMsg struct {
	row int
	err error
}

func (m Model) Init() tea.Cmd { return m.scanCmd() }

func (m Model) scanCmd() tea.Cmd {
	client, scan := m.client, m.scan
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		defer cancel()
		members, err := scan(ctx)
		if err != nil {
			return scanDoneMsg{err: err}
		}
		rows := make([]Row, len(members))
		for i, mem := range members {
			if why := Outdated(mem.Status); why != "" {
				rows[i] = Row{Member: mem, Outdated: true, Why: why}
				continue
			}
			st := client.PairState(ctx, mem.Addr, mem.Status.ID, mem.Status.Paired)
			rows[i] = Row{
				Member:   mem,
				State:    st,
				Selected: st == leader.Paired && client.State.IsSelected(mem.Status.ID) && !noLlama(mem.Status),
			}
		}
		return scanDoneMsg{rows: rows}
	}
}

func (m Model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case scanDoneMsg:
		m.scanning = false
		if msg.err != nil {
			m.setError("Scan failed: " + msg.err.Error())
			return m, nil
		}
		// Keep selections the user made before a rescan.
		was := map[string]bool{}
		for _, r := range m.rows {
			was[r.Member.Status.ID] = r.Selected
		}
		for i := range msg.rows {
			if sel, ok := was[msg.rows[i].Member.Status.ID]; ok && msg.rows[i].State == leader.Paired {
				msg.rows[i].Selected = sel
			}
		}
		m.rows = msg.rows
		m.cursor = min(m.cursor, max(len(m.rows)-1, 0))
		if len(m.rows) == 0 {
			m.setNotice("No members found. On each member, run \"caravan join\". Press r to scan again.")
		} else {
			m.message = ""
		}
		return m, nil

	case pairStartedMsg:
		if msg.err != nil {
			m.setError("Couldn't start pairing: " + msg.err.Error())
			return m, nil
		}
		m.mode, m.pairing, m.pairRow, m.code = modeCode, msg.p, msg.row, ""
		m.message = ""
		return m, nil

	case pairFinishedMsg:
		var wrong leader.ErrWrongCode
		switch {
		case msg.err == nil:
			m.mode, m.pairing = modeList, nil
			if msg.row < len(m.rows) {
				m.rows[msg.row].State = leader.Paired
				m.rows[msg.row].Selected = true
				m.setNotice("Paired with " + name(m.rows[msg.row]) + ".")
				if !m.rows[msg.row].Member.Status.Details && !m.scanning {
					// It shows its details to this leader now: look again.
					m.scanning = true
					return m, m.scanCmd()
				}
			}
		case errors.As(msg.err, &wrong) && wrong.TriesLeft > 0:
			m.code = ""
			m.setError(msg.err.Error())
		default:
			m.mode, m.pairing = modeList, nil
			m.setError("Pairing failed: " + msg.err.Error())
		}
		return m, nil

	case modelsDoneMsg:
		m.loadingModels = false
		if msg.err != nil {
			m.mode = modeList
			m.setError("Couldn't read models: " + msg.err.Error())
			return m, nil
		}
		m.modelRows = msg.rows
		m.modelCursor = 0
		for i, r := range m.modelRows {
			if r.Name == m.lastModel {
				m.modelCursor = i
			}
		}
		if len(m.modelRows) == 0 {
			m.setNotice("Ollama has no models. Download one with \"ollama pull\", then come back.")
		}
		return m, nil

	case tea.KeyPressMsg:
		switch m.mode {
		case modeCode:
			return m.updateCode(msg)
		case modeModels:
			return m.updateModels(msg)
		}
		return m.updateList(msg)
	}
	return m, nil
}

func (m Model) updateList(k tea.KeyPressMsg) (tea.Model, tea.Cmd) {
	switch k.String() {
	case "q", "esc", "ctrl+c":
		m.finished = true
		return m, tea.Quit
	case "up", "k":
		if m.cursor > 0 {
			m.cursor--
		}
	case "down", "j":
		if m.cursor < len(m.rows)-1 {
			m.cursor++
		}
	case "r":
		if !m.scanning {
			m.scanning = true
			m.message = ""
			return m, m.scanCmd()
		}
	case "space":
		if len(m.rows) == 0 || m.scanning {
			break // rows are about to be replaced
		}
		r := &m.rows[m.cursor]
		if r.Outdated {
			m.setError(fmt.Sprintf("%s %s. Update Caravan there and restart \"caravan join\".", name(*r), r.Why))
			break
		}
		if !r.Selected && noLlama(r.Member.Status) {
			m.setError(fmt.Sprintf("%s has no llama.cpp: \"caravan join\" there couldn't download it (its window says why). Restart \"caravan join\" once it's online.", name(*r)))
			break
		}
		switch r.State {
		case leader.Paired:
			r.Selected = !r.Selected
		case leader.NoAnswer:
			m.setError(name(*r) + " is paired but didn't answer just now (is a model loading over the network?). Press r to look again.")
		case leader.Unpaired, leader.PairedOther:
			// A member paired with another leader refuses and says so. One
			// this leader forgot ("caravan forget") pairs again.
			m.setNotice("Asking " + name(*r) + " for a pairing code…")
			return m, m.startPairingCmd(m.cursor)
		}
	case "enter":
		if m.scanning {
			break
		}
		m.result.Selected = nil
		for _, r := range m.rows {
			if r.Selected {
				m.result.Selected = append(m.result.Selected, r)
			}
		}
		m.mode, m.loadingModels, m.message = modeModels, true, ""
		return m, m.loadModelsCmd()
	}
	return m, nil
}

func (m Model) updateCode(k tea.KeyPressMsg) (tea.Model, tea.Cmd) {
	switch s := k.String(); s {
	case "esc", "ctrl+c":
		m.mode, m.pairing = modeList, nil
		m.setNotice("Pairing cancelled.")
	case "backspace":
		if m.code != "" {
			m.code = m.code[:len(m.code)-1]
		}
	case "enter":
		if len(m.code) == 4 {
			return m, m.finishPairingCmd(m.pairRow, m.pairing, m.code)
		}
	default:
		if len(s) == 1 && s[0] >= '0' && s[0] <= '9' && len(m.code) < 4 {
			m.code += s
			if len(m.code) == 4 {
				return m, m.finishPairingCmd(m.pairRow, m.pairing, m.code)
			}
		}
	}
	return m, nil
}

func (m Model) startPairingCmd(row int) tea.Cmd {
	client, mem := m.client, m.rows[row].Member
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		p, err := client.StartPairing(ctx, mem.Addr, mem.Status.Machine.Hostname)
		return pairStartedMsg{row: row, p: p, err: err}
	}
}

func (m Model) finishPairingCmd(row int, p *leader.Pairing, code string) tea.Cmd {
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		return pairFinishedMsg{row: row, err: p.Finish(ctx, code)}
	}
}

func (m *Model) setNotice(s string) { m.message, m.isError = s, false }
func (m *Model) setError(s string)  { m.message, m.isError = s, true }

func pairingLabel(r Row) string {
	if r.Outdated {
		return "update Caravan"
	}
	return r.State.String()
}

// LlamaLabel names a member's llama.cpp build, and its release when it
// isn't this leader's (e.g. "cuda13 b12774").
func LlamaLabel(st protocol.Status) string {
	if noLlama(st) {
		return "missing"
	}
	label := orDash(st.LlamaBuild)
	if llamacpp.Mismatch(st.Llama) {
		if b := llamacpp.BuildOf(st.Llama); b != "" {
			label += " " + b
		}
	}
	return label
}

func name(r Row) string { return r.Member.Status.Machine.Hostname }

var (
	titleStyle  = lipgloss.NewStyle().Bold(true)
	headStyle   = lipgloss.NewStyle().Faint(true)
	cursorStyle = lipgloss.NewStyle().Reverse(true)
	dimStyle    = lipgloss.NewStyle().Faint(true)
	errStyle    = lipgloss.NewStyle().Foreground(lipgloss.Color("1"))
	codeStyle   = lipgloss.NewStyle().Bold(true)
)

func (m Model) View() tea.View {
	if m.finished {
		return tea.NewView("")
	}
	var b strings.Builder
	b.WriteString(titleStyle.Render("Caravan") + "\n\n")
	if m.mode == modeModels {
		m.viewModels(&b)
		if m.message != "" {
			msg := m.message
			if m.isError {
				msg = errStyle.Render(msg)
			}
			b.WriteString("\n  " + msg + "\n")
		}
		b.WriteString("\n  " + dimStyle.Render("enter use this model   c 16/8-bit cache   s tune MTP   o run on a member   esc back to machines   q quit") + "\n")
		return tea.NewView(b.String())
	}

	cols := []string{"", "Machine", "GPU", "Free GPU", "Free RAM", "llama.cpp", "Link", "Ping", "Pairing"}
	lines := [][]string{{"[x]", m.self.Hostname + " (leader)", gpuNames(m.self), gb(m.self.TotalGPUFree()), gb(m.self.RAMFree), orDash(m.LeaderLlama), "—", "—", "—"}}
	for _, r := range m.rows {
		box := "[ ]"
		if r.Selected {
			box = "[x]"
		}
		mi := r.Member.Status.Machine
		ping := fmt.Sprintf("%.1f ms", float64(r.Member.Ping.Microseconds())/1000)
		if !r.Member.Status.Details {
			// Only its paired leader sees a member's details.
			lines = append(lines, []string{box, mi.Hostname, "—", "—", "—", "—", "—", ping, pairingLabel(r)})
			continue
		}
		lines = append(lines, []string{box, mi.Hostname, gpuNames(mi), gb(mi.TotalGPUFree()), gb(mi.RAMFree),
			LlamaLabel(r.Member.Status), link(r.Member), ping, pairingLabel(r)})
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
	b.WriteString("  " + format(lines[0]) + "\n")
	for i, l := range lines[1:] {
		line := format(l)
		switch {
		case m.mode == modeList && i == m.cursor:
			line = cursorStyle.Render(line)
		case m.rows[i].State == leader.PairedOther || m.rows[i].State == leader.NoAnswer || m.rows[i].Outdated:
			line = dimStyle.Render(line)
		}
		b.WriteString("  " + line + "\n")
	}
	if m.scanning {
		b.WriteString("\n  Looking for members…\n")
	}
	writeNotes(&b, m.gpuInUse(false))
	if m.netNotes != nil {
		writeNotes(&b, m.netNotes())
	}

	if m.mode == modeCode {
		code := m.code + strings.Repeat("_", 4-len(m.code))
		fmt.Fprintf(&b, "\n  Pairing with %s. Type the code it shows: %s\n", name(m.rows[m.pairRow]), codeStyle.Render(code))
	}
	if m.message != "" {
		msg := m.message
		if m.isError {
			msg = errStyle.Render(msg)
		}
		b.WriteString("\n  " + msg + "\n")
	}

	help := "space select   enter choose a model   r rescan   q quit"
	if m.mode == modeCode {
		help = "type the 4-digit code   esc cancel"
	}
	b.WriteString("\n  " + dimStyle.Render(help) + "\n")
	return tea.NewView(b.String())
}

func gb(b uint64) string { return fmt.Sprintf("%.1f GB", float64(b)/(1<<30)) }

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

func link(m discovery.Member) string {
	l := m.Status.Link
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

func orDash(s string) string {
	if s == "" {
		return "—"
	}
	return s
}

// gpuInUse explains the GPUs other programs are using, on this PC and the
// members shown (only the selected ones when onlySelected is set).
func (m Model) gpuInUse(onlySelected bool) []string {
	var notes []string
	if n := m.self.InUseNote("This PC"); n != "" {
		notes = append(notes, n)
	}
	rows := m.rows
	if onlySelected {
		rows = m.result.Selected
	}
	for _, r := range rows {
		if !r.Member.Status.Details || r.Outdated {
			continue
		}
		if n := r.Member.Status.Machine.InUseNote(name(r)); n != "" {
			notes = append(notes, n)
		}
	}
	return notes
}

func writeNotes(b *strings.Builder, notes []string) {
	for _, n := range notes {
		b.WriteString("\n  " + errStyle.Render(n) + "\n")
	}
}

// noLlama: the member said it has no llama.cpp ("caravan join" couldn't
// download it), so it can't take part in a model.
func noLlama(st protocol.Status) bool { return st.Details && st.Llama == "" }
