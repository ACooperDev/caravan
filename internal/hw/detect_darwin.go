package hw

import (
	"os/exec"
	"strconv"
	"strings"
)

func detect(info *Info) {
	info.RAMTotal = sysctlUint("hw.memsize")
	if out, err := exec.Command("vm_stat").Output(); err != nil {
		info.Notes = append(info.Notes, "vm_stat: "+err.Error())
	} else if free, err := parseVMStat(string(out)); err != nil {
		info.Notes = append(info.Notes, "vm_stat: "+err.Error())
	} else {
		info.RAMFree = free
	}
	info.CPU = sysctl("machdep.cpu.brand_string")

	if info.Arch != "arm64" {
		info.Notes = append(info.Notes, "Intel Macs aren't supported: no Metal GPU offload")
		return
	}
	// Apple Silicon: the GPU shares RAM, up to a limit macOS sets.
	limit := appleGPULimit(info.RAMTotal, sysctlUint("iogpu.wired_limit_mb"))
	free := min(limit, info.RAMFree)
	info.GPUs = []GPU{{
		Name:     info.CPU + " GPU",
		Backend:  "metal",
		MemTotal: limit,
		MemFree:  free,
		Shared:   true,
	}}
}

func sysctl(name string) string {
	out, err := exec.Command("sysctl", "-n", name).Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

func sysctlUint(name string) uint64 {
	v, _ := strconv.ParseUint(sysctl(name), 10, 64)
	return v
}
