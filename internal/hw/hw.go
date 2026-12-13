// Package hw detects a machine's GPUs and memory.
package hw

import (
	"fmt"
	"os"
	"runtime"
)

// GPU is one device that can hold model layers.
type GPU struct {
	Name     string `json:"name"`
	Backend  string `json:"backend"`   // cuda, rocm, metal or vulkan
	MemTotal uint64 `json:"mem_total"` // bytes the GPU may use
	MemFree  uint64 `json:"mem_free"`  // bytes free now
	// Shared is true when the GPU uses system RAM (Apple Silicon), so its
	// memory and RAM aren't separate pools.
	Shared bool `json:"shared,omitempty"`
}

// Info describes one machine.
type Info struct {
	Hostname string `json:"hostname"`
	OS       string `json:"os"`
	Arch     string `json:"arch"`
	CPU      string `json:"cpu"`
	RAMTotal uint64 `json:"ram_total"` // bytes
	RAMFree  uint64 `json:"ram_free"`  // bytes available without swapping
	GPUs     []GPU  `json:"gpus"`
	// Notes lists anything detection couldn't do, for the user to see.
	Notes []string `json:"notes,omitempty"`
	// GPUProblem: the machine has a GPU driver that isn't working, e.g.
	// "restart this computer" after a driver update. Its GPU then can't be
	// used, and it isn't counted as a CPU-only machine either.
	GPUProblem string `json:"gpu_problem,omitempty"`
}

// Detect inspects this machine. It returns what it could find; anything it
// couldn't is listed in Info.Notes rather than failing.
func Detect() Info {
	info := Info{OS: runtime.GOOS, Arch: runtime.GOARCH}
	info.Hostname, _ = os.Hostname()
	detect(&info)
	return info
}

// TotalGPUFree is the free memory across all GPUs.
func (i Info) TotalGPUFree() uint64 {
	var n uint64
	for _, g := range i.GPUs {
		n += g.MemFree
	}
	return n
}

// InUse reports whether other programs hold much of a GPU's own memory: a
// model left loaded, a game, another AI app. Normal desktop use takes less
// than 2 GB. GPUs sharing system RAM (Apple Silicon) are left out: their
// free memory moves with every app.
func (g GPU) InUse() bool {
	if g.Shared || g.MemFree >= g.MemTotal {
		return false
	}
	used := g.MemTotal - g.MemFree
	return used > 2<<30 && used > g.MemTotal/4
}

// InUseNote explains a machine's GPUs that other programs are using (or a
// GPU driver that isn't working, GPUProblem), for
// the user to see, or "" if none are. who names the machine, e.g. "This
// PC" or a member's name.
func (i Info) InUseNote(who string) string {
	if i.GPUProblem != "" {
		return who + ": " + i.GPUProblem
	}
	var free, total uint64
	for _, g := range i.GPUs {
		if g.InUse() {
			free += g.MemFree
			total += g.MemTotal
		}
	}
	if total == 0 {
		return ""
	}
	gb := func(b uint64) float64 { return float64(b) / (1 << 30) }
	return fmt.Sprintf("%s's GPU is in use by another program: %.1f GB of %.1f GB free. Models are planned with what's free; close that program for the whole GPU.",
		who, gb(free), gb(total))
}
