package hw

import "testing"

func TestParseNvidiaSMI(t *testing.T) {
	gpus, err := parseNvidiaSMI("Quadro RTX 5000, 16384, 15821\nNVIDIA GeForce RTX 4070, 12282, 11400\n")
	if err != nil {
		t.Fatal(err)
	}
	if len(gpus) != 2 {
		t.Fatalf("got %d GPUs, want 2", len(gpus))
	}
	g := gpus[0]
	if g.Name != "Quadro RTX 5000" || g.Backend != "cuda" || g.MemTotal != 16384*miB || g.MemFree != 15821*miB {
		t.Errorf("unexpected GPU: %+v", g)
	}
	if _, err := parseNvidiaSMI("garbage"); err == nil {
		t.Error("expected an error for malformed output")
	}
	if gpus, err := parseNvidiaSMI(""); err != nil || len(gpus) != 0 {
		t.Errorf("empty output: got %v, %v", gpus, err)
	}
}

func TestParseMeminfo(t *testing.T) {
	total, avail, err := parseMeminfo("MemTotal:       32472388 kB\nMemFree:         5000000 kB\nMemAvailable:   25165824 kB\n")
	if err != nil {
		t.Fatal(err)
	}
	if total != 32472388*1024 || avail != 25165824*1024 {
		t.Errorf("got total %d avail %d", total, avail)
	}
	if _, _, err := parseMeminfo("nothing here"); err == nil {
		t.Error("expected an error without MemTotal")
	}
}

func TestParseVMStat(t *testing.T) {
	out := `Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               10000.
Pages active:                            300000.
Pages inactive:                           20000.
Pages speculative:                         3000.
Pages wired down:                        200000.
Pages purgeable:                           1000.
`
	got, err := parseVMStat(out)
	if err != nil {
		t.Fatal(err)
	}
	if want := uint64(34000 * 16384); got != want {
		t.Errorf("got %d, want %d", got, want)
	}
	if _, err := parseVMStat("Pages free: 1."); err == nil {
		t.Error("expected an error without a page size")
	}
}

func TestAppleGPULimit(t *testing.T) {
	const gib = 1 << 30
	cases := []struct {
		ram, wired, want uint64
	}{
		{16 * gib, 0, 16 * gib * 2 / 3}, // default, small Mac
		{64 * gib, 0, 48 * gib},         // default, big Mac
		{16 * gib, 12288, 12 * gib},     // raised with sysctl
		{16 * gib, 999999, 16 * gib},    // can't exceed RAM
	}
	for _, c := range cases {
		if got := appleGPULimit(c.ram, c.wired); got != c.want {
			t.Errorf("appleGPULimit(%d, %d) = %d, want %d", c.ram, c.wired, got, c.want)
		}
	}
}
