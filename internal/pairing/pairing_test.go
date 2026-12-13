package pairing

import (
	"strings"
	"testing"
	"time"
)

func TestPairingFlow(t *testing.T) {
	leaderPriv, _ := NewKeyPair()
	memberPriv, _ := NewKeyPair()
	lp, mp := leaderPriv.PublicKey().Bytes(), memberPriv.PublicKey().Bytes()

	leaderKey, err := DeriveKey(leaderPriv, mp, "L", "M", lp, mp)
	if err != nil {
		t.Fatal(err)
	}
	memberKey, err := DeriveKey(memberPriv, lp, "L", "M", lp, mp)
	if err != nil {
		t.Fatal(err)
	}
	if !Equal(leaderKey, memberKey) {
		t.Fatal("both sides should derive the same key")
	}

	code := NewCode()
	if len(code) != 4 || strings.Trim(code, "0123456789") != "" {
		t.Fatalf("bad code %q", code)
	}
	if !Equal(LeaderProof(leaderKey, code), LeaderProof(memberKey, code)) {
		t.Error("leader proof should verify with the right code")
	}
	wrong := "0000"
	if code == wrong {
		wrong = "1111"
	}
	if Equal(LeaderProof(leaderKey, wrong), LeaderProof(memberKey, code)) {
		t.Error("leader proof must not verify with a wrong code")
	}
	if Equal(LeaderProof(memberKey, code), MemberProof(memberKey, code)) {
		t.Error("leader and member proofs must differ, so one can't be replayed as the other")
	}

	// A different exchange gives a different key.
	otherPriv, _ := NewKeyPair()
	otherKey, _ := DeriveKey(otherPriv, mp, "L", "M", otherPriv.PublicKey().Bytes(), mp)
	if Equal(otherKey, leaderKey) {
		t.Error("keys from different exchanges must differ")
	}
}

func TestSignVerify(t *testing.T) {
	key := []byte("0123456789abcdef0123456789abcdef")
	now := time.Unix(1_800_000_000, 0)
	h := Sign(key, "L", "GET", "/whoami", now)

	if err := Verify(h, key, "L", "GET", "/whoami", now.Add(time.Minute)); err != nil {
		t.Errorf("valid request rejected: %v", err)
	}
	if h2 := Sign(key, "L", "GET", "/whoami", now); h2 == h {
		t.Error("two signatures in the same second must differ")
	}
	for name, err := range map[string]error{
		"wrong key":    Verify(h, []byte("another key, same length........"), "L", "GET", "/whoami", now),
		"wrong leader": Verify(h, key, "X", "GET", "/whoami", now),
		"wrong path":   Verify(h, key, "L", "GET", "/status", now),
		"wrong method": Verify(h, key, "L", "POST", "/whoami", now),
		"too old":      Verify(h, key, "L", "GET", "/whoami", now.Add(10*time.Minute)),
		"malformed":    Verify("garbage", key, "L", "GET", "/whoami", now),
	} {
		if err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}
