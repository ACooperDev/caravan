package hw

import (
	"bufio"
	"fmt"
	"strconv"
	"strings"
)

const miB = 1 << 20

// parseNvidiaSMI reads the output of
// nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits
// (memory in MiB).
func parseNvidiaSMI(out string) ([]GPU, error) {
	var gpus []GPU
	for _, line := range strings.Split(strings.TrimSpace(out), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		f := strings.Split(line, ",")
		if len(f) != 3 {
			return nil, fmt.Errorf("unexpected nvidia-smi line %q", line)
		}
		total, err1 := strconv.ParseUint(strings.TrimSpace(f[1]), 10, 64)
		free, err2 := strconv.ParseUint(strings.TrimSpace(f[2]), 10, 64)
		if err1 != nil || err2 != nil {
			return nil, fmt.Errorf("unexpected nvidia-smi line %q", line)
		}
		gpus = append(gpus, GPU{
			Name:     strings.TrimSpace(f[0]),
			Backend:  "cuda",
			MemTotal: total * miB,
			MemFree:  free * miB,
		})
	}
	return gpus, nil
}

// parseMeminfo reads Linux /proc/meminfo and returns total and available RAM
// in bytes.
func parseMeminfo(s string) (total, avail uint64, err error) {
	sc := bufio.NewScanner(strings.NewReader(s))
	for sc.Scan() {
		f := strings.Fields(sc.Text())
		if len(f) < 2 {
			continue
		}
		v, perr := strconv.ParseUint(f[1], 10, 64)
		if perr != nil {
			continue
		}
		switch f[0] {
		case "MemTotal:":
			total = v * 1024
		case "MemAvailable:":
			avail = v * 1024
		}
	}
	if total == 0 {
		return 0, 0, fmt.Errorf("MemTotal not found in /proc/meminfo")
	}
	return total, avail, nil
}

// parseVMStat reads macOS vm_stat output and returns the memory that can be
// used without swapping: free, inactive, speculative and purgeable pages.
func parseVMStat(s string) (uint64, error) {
	lines := strings.Split(s, "\n")
	if len(lines) == 0 {
		return 0, fmt.Errorf("empty vm_stat output")
	}
	// First line: "Mach Virtual Memory Statistics: (page size of 16384 bytes)"
	var pageSize uint64
	if i := strings.Index(lines[0], "page size of "); i >= 0 {
		f := strings.Fields(lines[0][i+len("page size of "):])
		if len(f) > 0 {
			pageSize, _ = strconv.ParseUint(f[0], 10, 64)
		}
	}
	if pageSize == 0 {
		return 0, fmt.Errorf("page size not found in vm_stat output")
	}
	var pages uint64
	for _, line := range lines[1:] {
		name, val, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		switch strings.TrimSpace(name) {
		case "Pages free", "Pages inactive", "Pages speculative", "Pages purgeable":
			v, err := strconv.ParseUint(strings.TrimSuffix(strings.TrimSpace(val), "."), 10, 64)
			if err == nil {
				pages += v
			}
		}
	}
	return pages * pageSize, nil
}

// appleGPULimit is how much of a Mac's RAM the GPU may use. wiredLimitMB is
// the iogpu.wired_limit_mb setting (0 means the macOS default). The default
// is about two-thirds of RAM up to 36 GB and three-quarters above that (an
// approximation of Metal's recommendedMaxWorkingSetSize).
func appleGPULimit(ram, wiredLimitMB uint64) uint64 {
	if wiredLimitMB > 0 {
		return min(wiredLimitMB*miB, ram)
	}
	if ram <= 36<<30 {
		return ram * 2 / 3
	}
	return ram * 3 / 4
}
