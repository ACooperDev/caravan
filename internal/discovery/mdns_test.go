package discovery

import (
	"encoding/binary"
	"testing"
)

func TestAnnouncement(t *testing.T) {
	a := Announcement("Y6EL724OVZUZPAII4YNLVYTCYA")
	if !IsAnnouncement(a) {
		t.Fatal("a member's announcement isn't recognised")
	}
	// Header: a response with one answer and no questions.
	if a[2]&0x80 == 0 || binary.BigEndian.Uint16(a[4:]) != 0 || binary.BigEndian.Uint16(a[6:]) != 1 {
		t.Errorf("header % x", a[:12])
	}
	// Other mDNS traffic on the group is ignored.
	query := append([]byte(nil), a...)
	query[2] = 0 // a question, not a response
	other := Announcement("x")
	copy(other[15:], "_airplay") // same length as "_caravan"
	for name, b := range map[string][]byte{
		"query": query, "another service": other, "too short": a[:10], "truncated name": a[:20], "empty": nil,
	} {
		if IsAnnouncement(b) {
			t.Errorf("%s accepted", name)
		}
	}
}
