package planner

import "github.com/ACooperDev/caravan/internal/hw"

// FromInfo turns a machine's detected hardware into planner input. Only
// the leader's RAM is offered for weights (members' RAM is slow over RPC).
func FromInfo(i hw.Info, isLeader bool) Machine {
	mc := Machine{Name: i.Hostname, GPUFree: i.TotalGPUFree()}
	if isLeader {
		mc.Name += " (leader)"
		mc.RAMFree = i.RAMFree
	}
	for _, g := range i.GPUs {
		// On Apple Silicon the GPU's share is the same memory as RAM: the
		// planner counts the two together (Machine.Shared).
		mc.Shared = mc.Shared || g.Shared
	}
	return mc
}
