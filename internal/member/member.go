// Package member runs the member side of Caravan: it answers discovery
// queries, serves the machine's status, and pairs with a leader.
package member

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/netip"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/ACooperDev/caravan/internal/config"
	"github.com/ACooperDev/caravan/internal/hw"
	"github.com/ACooperDev/caravan/internal/llamacpp"
	"github.com/ACooperDev/caravan/internal/netinfo"
	"github.com/ACooperDev/caravan/internal/pairing"
	"github.com/ACooperDev/caravan/internal/protocol"
)

const (
	pairTries   = 3               // wrong codes allowed per pairing attempt
	pairTimeout = 2 * time.Minute // how long a code stays valid
)

// Server is a running member.
type Server struct {
	Port    int
	Version string         // Caravan version
	Log     io.Writer      // progress messages for the user
	State   *config.Member // saved ID and paired leader
	// Save stores State after pairing. Defaults to config.SaveMember.
	Save func(*config.Member) error
	// Llama is this machine's llama.cpp (nil if not installed), and
	// LlamaVersion its version line.
	Llama        *llamacpp.Install
	LlamaVersion string
	RPCPort      int // LAN port for ggml-rpc-server; protocol.RPCPort by default

	logger *log.Logger
	mu     sync.Mutex
	seen   map[netip.Addr]bool // leaders we've already told the user about
	// lastAnnounce is when this member last sent its mDNS announcement.
	lastAnnounce time.Time
	pending      *pendingPair
	rpc          rpcRunner
	// used holds auth headers already accepted, so a recorded request
	// can't be replayed while its timestamp is still valid.
	used map[string]time.Time
}

// pendingPair is a pairing waiting for the user to type the code.
type pendingPair struct {
	leaderID, leaderName string
	key                  []byte
	code                 string
	tries                int
	expires              time.Time
}

// Run serves until ctx is cancelled.
func (s *Server) Run(ctx context.Context) error {
	s.seen = map[netip.Addr]bool{}
	s.logger = log.New(s.Log, "", log.Ltime)
	if s.Save == nil {
		s.Save = config.SaveMember
	}

	udp, err := net.ListenPacket("udp4", fmt.Sprintf(":%d", s.Port))
	if err != nil {
		return fmt.Errorf("discovery port %d/udp: %w", s.Port, err)
	}
	ln, err := net.Listen("tcp4", fmt.Sprintf(":%d", s.Port))
	if err != nil {
		udp.Close()
		return fmt.Errorf("status port %d/tcp: %w", s.Port, err)
	}
	srv := &http.Server{
		Handler:           lanOnly(s.Handler()),
		ReadHeaderTimeout: 5 * time.Second,
	}

	go s.answerDiscovery(udp)
	go func() {
		<-ctx.Done()
		udp.Close()
		shutdown, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		srv.Shutdown(shutdown)
	}()

	if l := s.State.Leader; l != nil {
		s.logger.Printf("Paired with leader %s. Waiting for it… (port %d, Ctrl-C to stop)", l.Name, s.Port)
	} else {
		s.logger.Printf("Waiting for a leader… (port %d, Ctrl-C to stop)", s.Port)
	}
	if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}

// SetLogger sets where user messages go (tests use it to read the code).
func (s *Server) SetLogger(l *log.Logger) { s.logger = l }

// Handler serves the member's HTTP API (exported for tests).
func (s *Server) Handler() http.Handler {
	if s.seen == nil {
		s.seen = map[netip.Addr]bool{}
	}
	if s.logger == nil {
		s.logger = log.New(io.Discard, "", 0)
	}
	if s.Save == nil {
		s.Save = config.SaveMember
	}
	if s.RPCPort == 0 {
		s.RPCPort = protocol.RPCPort
	}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /ping", func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, "pong")
	})
	mux.HandleFunc("GET /status", func(w http.ResponseWriter, r *http.Request) {
		s.noteLeader(r.RemoteAddr)
		// The details only for the paired leader; anyone else on the LAN
		// gets what's needed to find and pair with this member.
		if r.Header.Get(pairing.Header) != "" {
			if _, err := s.authorize(r); err == nil {
				writeJSON(w, http.StatusOK, s.status(r))
				return
			}
		}
		writeJSON(w, http.StatusOK, s.basics())
	})
	mux.HandleFunc("POST /rpc/start", s.rpcStart)
	mux.HandleFunc("POST /rpc/stop", s.rpcStop)
	mux.HandleFunc("POST /rpc/keepalive", s.rpcKeepalive)
	mux.HandleFunc("POST /pair/start", s.pairStart)
	mux.HandleFunc("POST /pair/finish", s.pairFinish)
	mux.HandleFunc("GET /whoami", func(w http.ResponseWriter, r *http.Request) {
		l, err := s.authorize(r)
		if err != nil {
			writeJSON(w, http.StatusUnauthorized, protocol.Error{Error: err.Error()})
			return
		}
		writeJSON(w, http.StatusOK, map[string]string{"leader": l.Name})
	})
	return mux
}

// authorize checks that the request is signed by the paired leader, and
// that this exact signature hasn't been used before.
func (s *Server) authorize(r *http.Request) (*config.PairedLeader, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	l := s.State.Leader
	if l == nil {
		return nil, errors.New("this member isn't paired")
	}
	h := r.Header.Get(pairing.Header)
	now := time.Now()
	if err := pairing.Verify(h, l.Key, l.ID, r.Method, r.URL.Path, now); err != nil {
		return nil, err
	}
	if s.used == nil {
		s.used = map[string]time.Time{}
	}
	for k, exp := range s.used {
		if now.After(exp) {
			delete(s.used, k)
		}
	}
	if _, seen := s.used[h]; seen {
		return nil, errors.New("request already used (replayed?)")
	}
	s.used[h] = now.Add(2 * pairing.MaxSkew)
	return l, nil
}

func (s *Server) pairStart(w http.ResponseWriter, r *http.Request) {
	var req protocol.PairStart
	if err := json.NewDecoder(io.LimitReader(r.Body, 4096)).Decode(&req); err != nil || req.LeaderID == "" {
		writeJSON(w, http.StatusBadRequest, protocol.Error{Error: "bad pairing request"})
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if l := s.State.Leader; l != nil && l.ID != req.LeaderID {
		writeJSON(w, http.StatusConflict, protocol.Error{Error: fmt.Sprintf(
			"already paired with leader %s; to pair with another, run \"caravan join --unpair\" on this member", l.Name)})
		return
	}
	priv, err := pairing.NewKeyPair()
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, protocol.Error{Error: err.Error()})
		return
	}
	memberPub := priv.PublicKey().Bytes()
	key, err := pairing.DeriveKey(priv, req.LeaderPub, req.LeaderID, s.State.ID, req.LeaderPub, memberPub)
	if err != nil {
		writeJSON(w, http.StatusBadRequest, protocol.Error{Error: err.Error()})
		return
	}
	name := cleanName(req.LeaderName)
	s.pending = &pendingPair{
		leaderID: req.LeaderID, leaderName: name, key: key,
		code: pairing.NewCode(), expires: time.Now().Add(pairTimeout),
	}
	s.logger.Printf("Leader %s wants to pair. Type this code on the leader:\n\n        %s\n", name, s.pending.code)
	writeJSON(w, http.StatusOK, protocol.PairStartReply{MemberID: s.State.ID, MemberPub: memberPub})
}

func (s *Server) pairFinish(w http.ResponseWriter, r *http.Request) {
	var req protocol.PairFinish
	if err := json.NewDecoder(io.LimitReader(r.Body, 4096)).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, protocol.Error{Error: "bad pairing request"})
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	p := s.pending
	if p == nil || p.leaderID != req.LeaderID || time.Now().After(p.expires) {
		s.pending = nil
		writeJSON(w, http.StatusGone, protocol.Error{Error: "no pairing in progress (it may have timed out); select the member again"})
		return
	}
	if !pairing.Equal(req.Proof, pairing.LeaderProof(p.key, p.code)) {
		p.tries++
		left := pairTries - p.tries
		if left <= 0 {
			s.pending = nil
			s.logger.Printf("Pairing with %s cancelled after %d wrong codes.", p.leaderName, pairTries)
		}
		writeJSON(w, http.StatusForbidden, protocol.Error{Error: "wrong code", TriesLeft: max(left, 0)})
		return
	}
	prev := s.State.Leader
	s.State.Leader = &config.PairedLeader{ID: p.leaderID, Name: p.leaderName, Key: p.key}
	if err := s.Save(s.State); err != nil {
		s.State.Leader = prev
		writeJSON(w, http.StatusInternalServerError, protocol.Error{Error: "couldn't save pairing: " + err.Error()})
		return
	}
	s.pending = nil
	s.logger.Printf("Paired with leader %s. From now on this member accepts only that leader.", p.leaderName)
	writeJSON(w, http.StatusOK, protocol.PairFinishReply{Proof: pairing.MemberProof(p.key, p.code)})
}

// basics is the status anyone on the LAN gets: no hardware, llama.cpp,
// link or RPC state.
func (s *Server) basics() protocol.Status {
	s.mu.Lock()
	paired := s.State.Leader != nil
	s.mu.Unlock()
	st := protocol.Status{Protocol: protocol.Version, ID: s.State.ID, Paired: paired, Caravan: s.Version}
	st.Machine.Hostname, _ = os.Hostname()
	return st
}

// status builds this machine's status. The link is the interface the
// request arrived on, which is the one the leader reaches us through.
func (s *Server) status(r *http.Request) protocol.Status {
	s.mu.Lock()
	paired := s.State.Leader != nil
	s.mu.Unlock()
	st := protocol.Status{
		Protocol:   protocol.Version,
		ID:         s.State.ID,
		Paired:     paired,
		Caravan:    s.Version,
		Machine:    hw.Detect(),
		Llama:      s.LlamaVersion,
		LlamaMatch: llamacpp.Matches(s.LlamaVersion),
		LlamaBuild: s.llamaBuild(),
		RPCRunning: s.rpc.running(),
		Details:    true,
	}
	if la, ok := r.Context().Value(http.LocalAddrContextKey).(net.Addr); ok {
		if ap, err := netip.ParseAddrPort(la.String()); err == nil {
			st.Link.IP = ap.Addr().Unmap().String()
			if ifc, ok := netinfo.InterfaceFor(ap.Addr()); ok {
				st.Link.Interface = ifc.Name
				st.Link.Kind, st.Link.SpeedMbps = netinfo.LinkInfo(ifc.Name)
			}
		}
	}
	return st
}

// answerDiscovery replies to the leader's broadcast queries.
func (s *Server) answerDiscovery(conn net.PacketConn) {
	buf := make([]byte, 512)
	for {
		n, from, err := conn.ReadFrom(buf)
		if err != nil {
			return // closed
		}
		ua, ok := from.(*net.UDPAddr)
		if !ok {
			continue
		}
		ap := ua.AddrPort()
		if !netinfo.IsLAN(ap.Addr()) || strings.TrimSpace(string(buf[:n])) != protocol.Query {
			continue
		}
		conn.WriteTo([]byte(protocol.Reply), from)
		go s.announce()
	}
}

func (s *Server) noteLeader(remote string) {
	ap, err := netip.ParseAddrPort(remote)
	if err != nil {
		return
	}
	addr := ap.Addr().Unmap()
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.seen[addr] {
		s.seen[addr] = true
		s.logger.Printf("Found by a leader at %s", addr)
	}
}

// cleanName keeps a leader's name printable and short, since it's shown on
// the member's screen.
func cleanName(s string) string {
	s = strings.Map(func(r rune) rune {
		if r < ' ' || r == 0x7f {
			return -1
		}
		return r
	}, s)
	if r := []rune(s); len(r) > 64 {
		s = string(r[:64])
	}
	if s == "" {
		s = "(unnamed)"
	}
	return s
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(v)
}

// lanOnly refuses requests that don't come from this machine or a private
// or link-local address.
func lanOnly(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ap, err := netip.ParseAddrPort(r.RemoteAddr)
		if err != nil || !(netinfo.IsLAN(ap.Addr()) || ap.Addr().Unmap().IsLoopback()) {
			http.Error(w, "LAN only", http.StatusForbidden)
			return
		}
		next.ServeHTTP(w, r)
	})
}

// llamaBuild names this member's llama.cpp build, if it has one.
func (s *Server) llamaBuild() string {
	if s.Llama == nil {
		return ""
	}
	return s.Llama.Label()
}
