// Package protocol holds what the leader and members agree on: ports,
// discovery messages and the status a member reports.
package protocol

import (
	"time"

	"github.com/ACooperDev/caravan/internal/hw"
)

// Port is used for both discovery (UDP) and the status API (TCP/HTTP).
// llama.cpp's ggml-rpc-server uses 50052.
const Port = 50051

// Version of this protocol. A leader refuses members with a different one.
// Bump it whenever requests or replies change shape.
//
//	1: discovery, status, pairing
//	2: signatures carry a nonce; /rpc/* endpoints
//	3: /status gives the details only to the paired leader
const Version = 3

// Discovery messages, sent over UDP. The leader broadcasts Query; each member
// answers with Reply directly to the sender.
const (
	Query = "CARAVAN?1"
	Reply = "CARAVAN!1"
)

// Link describes the network interface a member uses to reach the leader.
type Link struct {
	Interface string `json:"interface"`
	IP        string `json:"ip"`
	Kind      string `json:"kind"`       // ethernet, wifi, thunderbolt or unknown
	SpeedMbps int    `json:"speed_mbps"` // 0 if unknown
}

// Status is what GET /status returns. Anyone on the LAN gets the basics
// a leader needs to find a member and pair with it: Protocol, ID, Paired,
// Caravan and the machine's hostname. A request signed by the paired
// leader also gets the details (Details is then true): hardware,
// llama.cpp, link and whether the RPC server runs.
type Status struct {
	Protocol int `json:"protocol"`
	// ID identifies the member. It's created on first run and kept, so a
	// leader recognises it after a restart, and lists it once when it
	// answers at two addresses (say ethernet and wifi).
	ID string `json:"id"`
	// Paired is true when the member has paired with a leader (any leader;
	// GET /whoami tells a leader whether it's this one).
	Paired  bool   `json:"paired"`
	Caravan string `json:"caravan"` // Caravan version
	// Llama is the member's llama.cpp: its version line, and whether it's
	// the pinned commit every machine must run. Empty if not installed.
	Llama      string `json:"llama,omitempty"`
	LlamaMatch bool   `json:"llama_match"`
	// LlamaBuild is which build it is: "cuda13", "cuda12", "vulkan",
	// "cpu", "metal" or "own build" (empty from older members).
	LlamaBuild string `json:"llama_build,omitempty"`
	// RPCRunning is true while ggml-rpc-server is running for the leader.
	RPCRunning bool    `json:"rpc_running"`
	Machine    hw.Info `json:"machine"`
	Link       Link    `json:"link"`
	// Details is true when the status has everything above, not just the
	// basics.
	Details bool `json:"details,omitempty"`
}

// PairStart is POST /pair/start from the leader.
type PairStart struct {
	LeaderID   string `json:"leader_id"`
	LeaderName string `json:"leader_name"`
	LeaderPub  []byte `json:"leader_pub"` // X25519 public key
}

// PairStartReply is the member's answer. The member shows the code to the
// user; it isn't sent.
type PairStartReply struct {
	MemberID  string `json:"member_id"`
	MemberPub []byte `json:"member_pub"`
}

// PairFinish is POST /pair/finish: the leader's proof that it knows the code.
type PairFinish struct {
	LeaderID string `json:"leader_id"`
	Proof    []byte `json:"proof"`
}

// PairFinishReply is the member's proof that it showed that code.
type PairFinishReply struct {
	Proof []byte `json:"proof"`
}

// Error is the body of an error response.
type Error struct {
	Error string `json:"error"`
	// TriesLeft is set when a pairing code was wrong.
	TriesLeft int `json:"tries_left,omitempty"`
}

// RPCReply answers the /rpc/* requests: the LAN port ggml-rpc-server is
// reachable on.
type RPCReply struct {
	Port int `json:"port,omitempty"`
	// Conns, in a keepalive's answer, is how many connections the leader's
	// llama-server has open to the RPC server; nil from older members.
	Conns *int `json:"conns,omitempty"`
	// Closed says how the last connection ended, if one has.
	Closed string `json:"closed,omitempty"`
	// Waiting is how long, in seconds, the leader's llama-server has been
	// waiting for the RPC server to answer (0: it isn't, or an older member).
	Waiting int `json:"waiting,omitempty"`
}

// RPCStuckAfter is how long an RPC server may leave the leader waiting
// before it counts as frozen. llama.cpp answers within a fraction of a
// second, even while loading, and sends nothing when idle.
const RPCStuckAfter = 90 * time.Second

// RPCPort is the members' LAN port for ggml-rpc-server.
const RPCPort = 50052
