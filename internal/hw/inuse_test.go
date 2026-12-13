package hw

import (
	"strings"
	"testing"
)

func TestInUse(t *testing.T) {
	const gib = 1 << 30
	cases := []struct {
		name string
		g    GPU
		want bool
	}{
		{"idle", GPU{MemTotal: 16 * gib, MemFree: 15*gib + gib/2}, false},
		{"desktop use", GPU{MemTotal: 16 * gib, MemFree: 14*gib + gib/2}, false},
		{"model left loaded", GPU{MemTotal: 16 * gib, MemFree: gib / 2}, true},
		{"small GPU, 2.5 GB used", GPU{MemTotal: 4 * gib, MemFree: gib + gib/2}, true},
		{"big GPU, 3 GB used", GPU{MemTotal: 48 * gib, MemFree: 45 * gib}, false},
		{"Apple Silicon", GPU{MemTotal: 11 * gib, MemFree: 2 * gib, Shared: true}, false},
		{"unknown total", GPU{MemFree: gib}, false},
	}
	for _, c := range cases {
		if got := c.g.InUse(); got != c.want {
			t.Errorf("%s: InUse() = %v, want %v", c.name, got, c.want)
		}
	}
	busy := Info{GPUs: []GPU{{MemTotal: 16 * gib, MemFree: gib / 2}}}
	if n := busy.InUseNote("This PC"); !strings.Contains(n, "This PC's GPU is in use") || !strings.Contains(n, "0.5 GB of 16.0 GB free") {
		t.Errorf("note = %q", n)
	}
	if n := (Info{GPUs: []GPU{{MemTotal: 16 * gib, MemFree: 15 * gib}}}).InUseNote("This PC"); n != "" {
		t.Errorf("idle GPU note = %q", n)
	}
}
