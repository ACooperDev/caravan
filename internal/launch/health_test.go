package launch

import (
	"errors"
	"strings"
	"testing"

	"github.com/ACooperDev/caravan/internal/protocol"
)

// A member that can't serve the loaded model any more is noticed, even when
// llama-server itself waits forever; a hiccup isn't enough.
func TestMemberHealth(t *testing.T) {
	n := func(i int) protocol.RPCReply { return protocol.RPCReply{Conns: &i, Closed: "reset"} }
	old := protocol.RPCReply{} // an older member doesn't say
	one := 1
	away, stopped := errors.New("timeout"), errors.New("dell: the RPC server isn't running")
	type step struct {
		reply  protocol.RPCReply
		err    error
		loaded bool
	}
	ok := step{n(1), nil, true}
	for _, c := range []struct {
		name  string
		steps []step
		gone  string // after the last step; "" = still fine
	}{
		{"fine", []step{ok, ok, ok}, ""},
		{"connection broke", []step{ok, {n(0), nil, true}, {n(0), nil, true}}, "broke: reset"},
		{"one check without it", []step{ok, {n(0), nil, true}, ok, {n(0), nil, true}}, ""},
		{"still loading", []step{{n(0), nil, false}, {n(0), nil, false}, {n(0), nil, false}, {n(0), nil, true}}, ""},
		{"older member", []step{{old, nil, true}, {old, nil, true}, {old, nil, true}}, ""},
		{"RPC server stopped", []step{ok, {old, stopped, true}, {old, stopped, true}}, "RPC server stopped"},
		{"away a little", []step{ok, {old, away, true}, {old, away, true}, {old, away, true}, {old, away, true}, ok}, ""},
		{"away too long", []step{ok, {old, away, true}, {old, away, true}, {old, away, true}, {old, away, true}, {old, away, true}}, "not reachable"},
		{"RPC server frozen", []step{ok, {protocol.RPCReply{Conns: &one, Waiting: 30}, nil, true}, {protocol.RPCReply{Conns: &one, Waiting: 90}, nil, true}}, "stopped answering, 90 s ago"},
		{"slow answer", []step{ok, {protocol.RPCReply{Conns: &one, Waiting: 89}, nil, true}, ok}, ""},
		{"frozen while loading", []step{{protocol.RPCReply{Conns: &one, Waiting: 200}, nil, false}}, ""},
		{"away while loading", []step{{old, away, false}, {old, away, false}, {old, away, false}, {old, away, false}, {old, away, false}, {old, away, false}}, ""},
	} {
		var h memberHealth
		gone := ""
		for i, s := range c.steps {
			_, gone = h.check(s.reply, s.err, s.loaded)
			if gone != "" && i < len(c.steps)-1 {
				t.Errorf("%s: gone too early, at step %d: %s", c.name, i, gone)
			}
		}
		if (c.gone == "") != (gone == "") || !strings.Contains(gone, c.gone) {
			t.Errorf("%s: gone = %q, want %q", c.name, gone, c.gone)
		}
	}
}
