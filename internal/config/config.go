// Package config stores what Caravan remembers between runs, as JSON files
// in the user's config folder (~/.config/caravan on Linux,
// ~/Library/Application Support/caravan on macOS, %AppData%\caravan on
// Windows). The files hold pairing keys, so only the user can read them.
package config

import (
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// Dir is where the files live. Tests may change it.
var Dir = func() (string, error) {
	base, err := os.UserConfigDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(base, "caravan"), nil
}

// PairedLeader is the leader a member has paired with.
type PairedLeader struct {
	ID   string `json:"id"`
	Name string `json:"name"`
	Key  []byte `json:"key"`
}

// Member is a member's saved state.
type Member struct {
	ID     string        `json:"id"`
	Leader *PairedLeader `json:"leader,omitempty"`
}

// PairedMember is a member a leader has paired with.
type PairedMember struct {
	Name     string `json:"name"`
	Key      []byte `json:"key"`
	LastAddr string `json:"last_addr,omitempty"`
}

// Leader is a leader's saved state.
type Leader struct {
	ID      string                  `json:"id"`
	Members map[string]PairedMember `json:"members"` // by member ID
	// Selected holds the member IDs chosen last time.
	Selected []string `json:"selected"`
	// LastModel is the model chosen last time.
	LastModel string `json:"last_model,omitempty"`
	// Files are plain GGUF models added with "caravan add".
	Files []ModelFile `json:"files,omitempty"`
	// Cache8 lists the models set to the 8-bit context cache (the default is
	// 16-bit).
	Cache8 []string `json:"cache8,omitempty"`
	// NoPi turns off registering the launched model with pi agent.
	NoPi bool `json:"no_pi,omitempty"`
	// NoOpenCode turns off updating OpenCode's config at each launch (once
	// "caravan setup opencode" has added Caravan to it).
	NoOpenCode bool `json:"no_opencode,omitempty"`
	// APIPort is the port of Caravan's API on this PC, which AI clients use
	// (set with --port; 0 = DefaultAPIPort).
	APIPort int `json:"api_port,omitempty"`
	// MTPAuto lists the models whose MTP draft count Caravan tunes: it
	// tries a few counts over several launches and keeps the fastest.
	// Other models use their draft_num_predict (from the Modelfile or
	// Ollama). Models are named by their weights (ollama.Model.WeightsID),
	// so variants of a model, which share its weights, share its tuning.
	MTPAuto []string `json:"mtp_auto,omitempty"`
	// MTPSpeeds is the generation speed measured per draft count (0 = MTP
	// off), per model and setup (MTPKey), for tuning.
	MTPSpeeds map[string]map[int]*Speed `json:"mtp_speeds,omitempty"`
}

// IsMTPAuto reports whether Caravan tunes the model's MTP draft count.
func (l *Leader) IsMTPAuto(model string) bool { return slices.Contains(l.MTPAuto, model) }

// SetMTPAuto turns MTP tuning on or off for a model.
func (l *Leader) SetMTPAuto(model string, on bool) {
	l.MTPAuto = slices.DeleteFunc(l.MTPAuto, func(m string) bool { return m == model })
	if on {
		l.MTPAuto = append(l.MTPAuto, model)
	}
}

// MTPKey names a model on one machine ("alone") or split across several:
// the best draft count differs a lot between the two, since each pass is a
// network round trip when split.
func MTPKey(model string, split bool) string {
	if split {
		return model + "|split"
	}
	return model + "|alone"
}

// MTPSpeedsFor returns the speeds measured for a model and setup, by draft
// count, creating the map.
func (l *Leader) MTPSpeedsFor(model string, split bool) map[int]*Speed {
	if l.MTPSpeeds == nil {
		l.MTPSpeeds = map[string]map[int]*Speed{}
	}
	k := MTPKey(model, split)
	if l.MTPSpeeds[k] == nil {
		l.MTPSpeeds[k] = map[int]*Speed{}
	}
	return l.MTPSpeeds[k]
}

// MigrateMTP moves tuning saved under a model's name (by older Caravans) to
// its weights ID, and reports whether there was any. Tuning already saved
// for those weights is kept.
func (l *Leader) MigrateMTP(name, id string) bool {
	if name == id {
		return false
	}
	changed := false
	if l.IsMTPAuto(name) {
		l.SetMTPAuto(name, false)
		l.SetMTPAuto(id, true)
		changed = true
	}
	for _, split := range []bool{false, true} {
		from, to := MTPKey(name, split), MTPKey(id, split)
		if speeds, ok := l.MTPSpeeds[from]; ok {
			if len(l.MTPSpeeds[to]) == 0 {
				l.MTPSpeeds[to] = speeds
			}
			delete(l.MTPSpeeds, from)
			changed = true
		}
	}
	return changed
}

// Speed adds up replies' generation: tokens and the time they took.
type Speed struct {
	Replies int     `json:"replies"`
	Tokens  int     `json:"tokens"`
	Seconds float64 `json:"seconds"`
}

// Replies shorter than MinReplyTokens aren't counted: their speed is mostly
// noise. A speed is Measured after MeasuredReplies replies and
// MeasuredTokens tokens.
const (
	MinReplyTokens  = 64
	MeasuredReplies = 3
	MeasuredTokens  = 1000
	keepTokens      = 20000 // older replies count less past this
)

// Add counts one reply.
func (s *Speed) Add(tokens int, tokS float64) {
	if tokens < MinReplyTokens || tokS <= 0 {
		return
	}
	s.Replies++
	s.Tokens += tokens
	s.Seconds += float64(tokens) / tokS
	if s.Tokens > keepTokens {
		// Halve the history, so the speed follows recent use.
		s.Replies = max(1, s.Replies/2)
		s.Tokens /= 2
		s.Seconds /= 2
	}
}

// Measured reports whether there's enough to compare.
func (s *Speed) Measured() bool {
	return s != nil && s.Replies >= MeasuredReplies && s.Tokens >= MeasuredTokens
}

// TokS is the average generation speed.
func (s *Speed) TokS() float64 {
	if s == nil || s.Seconds == 0 {
		return 0
	}
	return float64(s.Tokens) / s.Seconds
}

// CacheBits is the context cache a model is set to: 16 or 8.
func (l *Leader) CacheBits(model string) int {
	if slices.Contains(l.Cache8, model) {
		return 8
	}
	return 16
}

// SetCacheBits sets a model's context cache to 16 or 8.
func (l *Leader) SetCacheBits(model string, bits int) {
	l.Cache8 = slices.DeleteFunc(l.Cache8, func(m string) bool { return m == model })
	if bits == 8 {
		l.Cache8 = append(l.Cache8, model)
	}
}

// ModelFile is a GGUF model outside Ollama.
type ModelFile struct {
	Name   string `json:"name"`
	Path   string `json:"path"`
	Vision string `json:"vision,omitempty"` // projector GGUF, if any
}

// FindMember finds a paired member by ID or name (case ignored; "macbook"
// also matches "macbook.local"). It fails when nothing or more than one
// member matches.
func (l *Leader) FindMember(query string) (string, error) {
	if _, ok := l.Members[query]; ok {
		return query, nil
	}
	q := strings.ToLower(strings.TrimSpace(query))
	var exact, prefix []string
	for id, m := range l.Members {
		name := strings.ToLower(m.Name)
		switch {
		case name == q:
			exact = append(exact, id)
		case q != "" && strings.HasPrefix(name, q):
			prefix = append(prefix, id)
		}
	}
	found := exact
	if len(found) == 0 {
		found = prefix
	}
	switch len(found) {
	case 1:
		return found[0], nil
	case 0:
		return "", fmt.Errorf("no paired member called %q", query)
	}
	slices.Sort(found)
	return "", fmt.Errorf("%q matches more than one member (%s); use the ID", query, strings.Join(found, ", "))
}

// Forget removes a paired member: its key, and its place in the selection.
func (l *Leader) Forget(id string) {
	delete(l.Members, id)
	l.Selected = slices.DeleteFunc(l.Selected, func(s string) bool { return s == id })
}

// IsSelected reports whether the member was selected last time.
func (l *Leader) IsSelected(id string) bool { return slices.Contains(l.Selected, id) }

// LoadMember reads the member's state, creating an ID on first use.
func LoadMember() (*Member, error) {
	var m Member
	if err := load("member.json", &m); err != nil {
		return nil, err
	}
	if m.ID == "" {
		m.ID = rand.Text()
		if err := SaveMember(&m); err != nil {
			return nil, err
		}
	}
	return &m, nil
}

// SaveMember writes the member's state.
func SaveMember(m *Member) error { return save("member.json", m) }

// LoadLeader reads the leader's state, creating an ID on first use.
func LoadLeader() (*Leader, error) {
	var l Leader
	if err := load("leader.json", &l); err != nil {
		return nil, err
	}
	if l.Members == nil {
		l.Members = map[string]PairedMember{}
	}
	if l.ID == "" {
		l.ID = rand.Text()
		if err := SaveLeader(&l); err != nil {
			return nil, err
		}
	}
	return &l, nil
}

// SaveLeader writes the leader's state.
func SaveLeader(l *Leader) error { return save("leader.json", l) }

func load(name string, v any) error {
	dir, err := Dir()
	if err != nil {
		return err
	}
	b, err := os.ReadFile(filepath.Join(dir, name))
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	return json.Unmarshal(b, v)
}

// save writes atomically: a crash can't leave a half-written file.
func save(name string, v any) error {
	dir, err := Dir()
	if err != nil {
		return err
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, name+".*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	if err := tmp.Chmod(0o600); err != nil && !errors.Is(err, errors.ErrUnsupported) {
		tmp.Close()
		return err
	}
	if _, err := tmp.Write(b); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), filepath.Join(dir, name))
}

// Llama records a user's own llama.cpp build ("caravan llama use <dir>").
// Empty means Caravan downloads the pinned build.
type Llama struct {
	Dir string `json:"dir,omitempty"`
}

// LoadLlama reads the llama.cpp setting.
func LoadLlama() (*Llama, error) {
	var l Llama
	return &l, load("llama.json", &l)
}

// SaveLlama writes the llama.cpp setting.
func SaveLlama(l *Llama) error { return save("llama.json", l) }

// DefaultMTPDrafts is the MTP draft count for a model that sets no
// draft_num_predict: never far from the best in what we measured.
const DefaultMTPDrafts = 2

// mtpOffMargin: a draft count has to be this much faster than MTP off to
// be kept. With MTP off, prompts read a little faster and the head's cache
// isn't needed.
const mtpOffMargin = 1.05

// TuneMTP is the next MTP draft count to measure (0 = off), or the best
// once done. It tries 2, then off, then 4 if 2 beat off (more may be
// better still) or 1 if it didn't (fewer may still help): three launches.
func TuneMTP(speeds map[int]*Speed) (drafts int, done bool) {
	next := 1
	if speeds[2].TokS() > speeds[0].TokS() {
		next = 4
	}
	for _, n := range []int{2, 0, next} {
		if !speeds[n].Measured() {
			return n, false
		}
	}
	best := 0
	for _, n := range []int{1, 2, 3, 4} {
		s := speeds[n]
		if s.Measured() && s.TokS() >= speeds[0].TokS()*mtpOffMargin && s.TokS() > speeds[best].TokS() {
			best = n
		}
	}
	return best, true
}

// DefaultAPIPort is the API's port unless the user sets another.
const DefaultAPIPort = 8080

// Port is the port of Caravan's API on this PC.
func (l *Leader) Port() int {
	if l.APIPort > 0 {
		return l.APIPort
	}
	return DefaultAPIPort
}
