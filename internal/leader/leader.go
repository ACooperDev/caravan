// Package leader is the leader's side of talking to members: pairing and
// signed requests.
package leader

import (
	"bytes"
	"context"
	"crypto/ecdh"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/netip"
	"time"

	"github.com/ACooperDev/caravan/internal/config"
	"github.com/ACooperDev/caravan/internal/pairing"
	"github.com/ACooperDev/caravan/internal/protocol"
)

// PairState is how a member relates to this leader.
type PairState int

const (
	Unpaired    PairState = iota // never paired, or paired with nobody now
	Paired                       // paired with this leader
	PairedOther                  // paired with a different leader
	NoAnswer                     // paired, but didn't answer the check (busy network?)
)

func (p PairState) String() string {
	return [...]string{"new", "paired", "paired elsewhere", "no answer"}[p]
}

// Client talks to members on behalf of this leader.
type Client struct {
	Name  string         // this leader's name, shown on members
	State *config.Leader // saved ID and paired members
	Port  int
	HTTP  *http.Client
	// Save stores State after a change. Defaults to config.SaveLeader.
	Save func(*config.Leader) error
}

// SaveState stores the leader's state (pairings, selection, settings).
func (c *Client) SaveState() error { return c.save() }

func (c *Client) save() error {
	if c.Save != nil {
		return c.Save(c.State)
	}
	return config.SaveLeader(c.State)
}

func (c *Client) url(addr netip.Addr, path string) string {
	return "http://" + netip.AddrPortFrom(addr, uint16(c.Port)).String() + path
}

// Sign signs a GET of path for a member this leader is paired with ("" if
// it isn't): for discovery.Options.Sign.
func (c *Client) Sign(memberID, path string) string {
	pm, ok := c.State.Members[memberID]
	if !ok {
		return ""
	}
	return pairing.Sign(pm.Key, c.State.ID, "GET", path, time.Now())
}

// PairState works out a member's pairing with this leader. memberPaired is the
// member's own Paired flag from its status.
func (c *Client) PairState(ctx context.Context, addr netip.Addr, memberID string, memberPaired bool) PairState {
	if !memberPaired {
		return Unpaired
	}
	pm, ok := c.State.Members[memberID]
	if !ok {
		return PairedOther
	}
	req, _ := http.NewRequestWithContext(ctx, "GET", c.url(addr, "/whoami"), nil)
	req.Header.Set(pairing.Header, pairing.Sign(pm.Key, c.State.ID, "GET", "/whoami", time.Now()))
	resp, err := c.HTTP.Do(req)
	if err != nil {
		// Not an answer about pairing: e.g. a timeout while a model's
		// weights fill the network.
		return NoAnswer
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		// The member was reset and paired with someone else since.
		return PairedOther
	}
	if pm.LastAddr != addr.String() {
		pm.LastAddr = addr.String()
		c.State.Members[memberID] = pm
		c.save()
	}
	return Paired
}

// Pairing is a pairing in progress: the member is showing a code.
type Pairing struct {
	c          *Client
	addr       netip.Addr
	memberName string
	memberID   string
	key        []byte
}

// ErrWrongCode means the code was wrong; TriesLeft says how many remain.
type ErrWrongCode struct{ TriesLeft int }

func (e ErrWrongCode) Error() string {
	if e.TriesLeft == 0 {
		return "wrong code; pairing cancelled, select the member to try again"
	}
	return fmt.Sprintf("wrong code (%d tries left)", e.TriesLeft)
}

// StartPairing asks the member at addr to show a pairing code.
func (c *Client) StartPairing(ctx context.Context, addr netip.Addr, memberName string) (*Pairing, error) {
	priv, err := pairing.NewKeyPair()
	if err != nil {
		return nil, err
	}
	leaderPub := priv.PublicKey().Bytes()
	var reply protocol.PairStartReply
	err = c.post(ctx, addr, "/pair/start", protocol.PairStart{
		LeaderID: c.State.ID, LeaderName: c.Name, LeaderPub: leaderPub,
	}, &reply)
	if err != nil {
		return nil, err
	}
	key, err := deriveLeaderKey(priv, reply, c.State.ID, leaderPub)
	if err != nil {
		return nil, err
	}
	return &Pairing{c: c, addr: addr, memberName: memberName, memberID: reply.MemberID, key: key}, nil
}

func deriveLeaderKey(priv *ecdh.PrivateKey, reply protocol.PairStartReply, leaderID string, leaderPub []byte) ([]byte, error) {
	return pairing.DeriveKey(priv, reply.MemberPub, leaderID, reply.MemberID, leaderPub, reply.MemberPub)
}

// MemberID is the ID of the member being paired.
func (p *Pairing) MemberID() string { return p.memberID }

// Finish sends the code the user typed. On success the member is saved as
// paired. A wrong code returns ErrWrongCode.
func (p *Pairing) Finish(ctx context.Context, code string) error {
	var reply protocol.PairFinishReply
	err := p.c.post(ctx, p.addr, "/pair/finish", protocol.PairFinish{
		LeaderID: p.c.State.ID, Proof: pairing.LeaderProof(p.key, code),
	}, &reply)
	if err != nil {
		return err
	}
	if !pairing.Equal(reply.Proof, pairing.MemberProof(p.key, code)) {
		return errors.New("the member's reply didn't match the code; not paired")
	}
	p.c.State.Members[p.memberID] = config.PairedMember{Name: p.memberName, Key: p.key, LastAddr: p.addr.String()}
	return p.c.save()
}

// post sends JSON and decodes the reply, turning error replies into errors.
func (c *Client) post(ctx context.Context, addr netip.Addr, path string, body, out any) error {
	b, err := json.Marshal(body)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, "POST", c.url(addr, path), bytes.NewReader(b))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 1<<16))
	if err != nil {
		return err
	}
	if resp.StatusCode != http.StatusOK {
		var e protocol.Error
		if json.Unmarshal(data, &e) != nil || e.Error == "" {
			return fmt.Errorf("%s: %s", path, resp.Status)
		}
		if resp.StatusCode == http.StatusForbidden && e.Error == "wrong code" {
			return ErrWrongCode{TriesLeft: e.TriesLeft}
		}
		return errors.New(e.Error)
	}
	return json.Unmarshal(data, out)
}

// signedPost sends a signed POST to a paired member.
func (c *Client) signedPost(ctx context.Context, addr netip.Addr, memberID, path string, out any) error {
	pm, ok := c.State.Members[memberID]
	if !ok {
		return fmt.Errorf("member %s isn't paired", memberID)
	}
	req, err := http.NewRequestWithContext(ctx, "POST", c.url(addr, path), nil)
	if err != nil {
		return err
	}
	req.Header.Set(pairing.Header, pairing.Sign(pm.Key, c.State.ID, "POST", path, time.Now()))
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	data, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<16))
	if resp.StatusCode != http.StatusOK {
		var e protocol.Error
		if json.Unmarshal(data, &e) == nil && e.Error != "" {
			return fmt.Errorf("%s: %s", pm.Name, e.Error)
		}
		return fmt.Errorf("%s: %s %s", pm.Name, path, resp.Status)
	}
	if out != nil {
		return json.Unmarshal(data, out)
	}
	return nil
}

// StartRPC asks a member to start ggml-rpc-server for this leader and
// returns the address llama-server should use ("host:port").
func (c *Client) StartRPC(ctx context.Context, addr netip.Addr, memberID string) (string, error) {
	var r protocol.RPCReply
	if err := c.signedPost(ctx, addr, memberID, "/rpc/start", &r); err != nil {
		return "", err
	}
	return netip.AddrPortFrom(addr, uint16(r.Port)).String(), nil
}

// StopRPC asks a member to stop its ggml-rpc-server.
func (c *Client) StopRPC(ctx context.Context, addr netip.Addr, memberID string) error {
	return c.signedPost(ctx, addr, memberID, "/rpc/stop", nil)
}

// Keepalive tells a member the leader is still using it, and returns how
// its RPC server is doing. Members stop their RPC server after a minute
// without one.
func (c *Client) Keepalive(ctx context.Context, addr netip.Addr, memberID string) (protocol.RPCReply, error) {
	var r protocol.RPCReply
	err := c.signedPost(ctx, addr, memberID, "/rpc/keepalive", &r)
	return r, err
}
