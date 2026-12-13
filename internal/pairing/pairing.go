// Package pairing pairs a leader with a member using a 4-digit code, and
// then authenticates the leader's requests.
//
// How pairing works:
//  1. The leader sends a new X25519 public key. The member answers with its
//     own and shows a random 4-digit code to the user. Both sides derive the
//     same key from the X25519 exchange, so the key never crosses the
//     network: someone watching the LAN can't learn it.
//  2. The user types the code on the leader. The leader proves it knows the
//     code with HMAC(key, code); the member checks it (3 tries at most) and
//     answers with its own proof, so the leader knows it reached the machine
//     the user is looking at.
//
// Limit: an attacker who actively sits between the two machines during
// pairing could guess the code offline from the leader's proof. That needs
// control of the LAN at the moment of pairing, which is outside what a
// home-network tool protects against; the code mainly stops pairing with
// the wrong machine and casual misuse.
package pairing

import (
	"crypto/ecdh"
	"crypto/hkdf"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"errors"
	"fmt"
	"math/big"
	"strconv"
	"strings"
	"time"
)

// Header carries a leader's signed request.
const Header = "X-Caravan-Auth"

// MaxSkew is how far a request's timestamp may be from the member's clock.
const MaxSkew = 5 * time.Minute

// NewCode returns a random 4-digit code, such as "0427".
func NewCode() string {
	n, err := rand.Int(rand.Reader, big.NewInt(10000))
	if err != nil {
		panic(err) // crypto/rand doesn't fail on supported systems
	}
	return fmt.Sprintf("%04d", n.Int64())
}

// NewKeyPair makes a one-time X25519 key pair.
func NewKeyPair() (*ecdh.PrivateKey, error) {
	return ecdh.X25519().GenerateKey(rand.Reader)
}

// DeriveKey turns the X25519 exchange into the shared pairing key. Both
// sides call it with the same IDs and public keys.
func DeriveKey(own *ecdh.PrivateKey, peerPub []byte, leaderID, memberID string, leaderPub, memberPub []byte) ([]byte, error) {
	pub, err := ecdh.X25519().NewPublicKey(peerPub)
	if err != nil {
		return nil, fmt.Errorf("bad public key: %w", err)
	}
	shared, err := own.ECDH(pub)
	if err != nil {
		return nil, err
	}
	info := fmt.Sprintf("caravan pairing v1|%s|%s|%x|%x", leaderID, memberID, leaderPub, memberPub)
	return hkdf.Key(sha256.New, shared, nil, info, 32)
}

// LeaderProof is what the leader sends to show it knows the code.
func LeaderProof(key []byte, code string) []byte { return mac(key, "leader|"+code) }

// MemberProof is what the member sends back to show it showed that code.
func MemberProof(key []byte, code string) []byte { return mac(key, "member|"+code) }

// Equal compares two proofs in constant time.
func Equal(a, b []byte) bool { return subtle.ConstantTimeCompare(a, b) == 1 }

func mac(key []byte, msg string) []byte {
	h := hmac.New(sha256.New, key)
	h.Write([]byte(msg))
	return h.Sum(nil)
}

// Sign makes the Header value for a request from leaderID. Each value is
// unique (a random nonce), so members can refuse any value seen before.
func Sign(key []byte, leaderID, method, path string, now time.Time) string {
	ts := strconv.FormatInt(now.Unix(), 10)
	nonce := make([]byte, 12)
	rand.Read(nonce)
	n := hex.EncodeToString(nonce)
	sig := mac(key, method+"\n"+path+"\n"+ts+"\n"+n)
	return leaderID + " " + ts + " " + n + " " + hex.EncodeToString(sig)
}

// Verify checks a Header value against the paired leader's ID and key.
func Verify(header string, key []byte, leaderID, method, path string, now time.Time) error {
	f := strings.Fields(header)
	if len(f) != 4 {
		return errors.New("malformed auth header")
	}
	if f[0] != leaderID {
		return errors.New("not the paired leader")
	}
	ts, err := strconv.ParseInt(f[1], 10, 64)
	if err != nil {
		return errors.New("malformed timestamp")
	}
	if d := now.Sub(time.Unix(ts, 0)); d > MaxSkew || d < -MaxSkew {
		return fmt.Errorf("clocks differ by %s; check the date and time on both machines", d.Round(time.Second))
	}
	sig, err := hex.DecodeString(f[3])
	if err != nil {
		return errors.New("malformed signature")
	}
	if !Equal(sig, mac(key, method+"\n"+path+"\n"+f[1]+"\n"+f[2])) {
		return errors.New("bad signature")
	}
	return nil
}
