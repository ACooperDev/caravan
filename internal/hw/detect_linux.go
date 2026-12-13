package hw

import (
	"bufio"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

func detect(info *Info) {
	if b, err := os.ReadFile("/proc/meminfo"); err != nil {
		info.Notes = append(info.Notes, "RAM: "+err.Error())
	} else if t, a, err := parseMeminfo(string(b)); err != nil {
		info.Notes = append(info.Notes, "RAM: "+err.Error())
	} else {
		info.RAMTotal, info.RAMFree = t, a
	}
	info.CPU = linuxCPUName()

	nv, err := nvidiaGPUs()
	if err != nil {
		info.Notes = append(info.Notes, "nvidia-smi: "+err.Error())
		info.GPUProblem = gpuProblem(err)
	}
	info.GPUs = append(info.GPUs, nv...)
	info.GPUs = append(info.GPUs, amdGPUs()...)
}

func linuxCPUName() string {
	f, err := os.Open("/proc/cpuinfo")
	if err != nil {
		return ""
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		if name, val, ok := strings.Cut(sc.Text(), ":"); ok && strings.TrimSpace(name) == "model name" {
			return strings.TrimSpace(val)
		}
	}
	return ""
}

// amdGPUs reads AMD GPUs from the amdgpu driver's sysfs files. Each card
// shows up as /sys/class/drm/cardN/device with mem_info_vram_total.
func amdGPUs() []GPU {
	cards, _ := filepath.Glob("/sys/class/drm/card[0-9]*/device")
	var gpus []GPU
	seen := map[string]bool{}
	for _, dev := range cards {
		real, err := filepath.EvalSymlinks(dev)
		if err != nil || seen[real] {
			continue
		}
		seen[real] = true
		if readTrim(filepath.Join(dev, "vendor")) != "0x1002" {
			continue
		}
		total := readUint(filepath.Join(dev, "mem_info_vram_total"))
		if total == 0 {
			continue
		}
		used := readUint(filepath.Join(dev, "mem_info_vram_used"))
		name := readTrim(filepath.Join(dev, "product_name"))
		if name == "" {
			name = fmt.Sprintf("AMD GPU %s", readTrim(filepath.Join(dev, "device")))
		}
		free := uint64(0)
		if total > used {
			free = total - used
		}
		// ROCm or Vulkan both work; the llama.cpp build chosen in phase 5
		// decides. Vulkan is the one that needs no extra install.
		gpus = append(gpus, GPU{Name: name, Backend: "vulkan", MemTotal: total, MemFree: free})
	}
	return gpus
}

func readTrim(path string) string {
	b, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

func readUint(path string) uint64 {
	v, _ := strconv.ParseUint(readTrim(path), 10, 64)
	return v
}
