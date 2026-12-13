//go:build !darwin

package hw

import (
	"context"
	"errors"
	"os/exec"
	"strings"
	"time"
)

// ErrDriverRestart: the NVIDIA driver was updated, but the old one is
// still loaded until the computer restarts. nvidia-smi and CUDA both fail
// ("Driver/library version mismatch").
var ErrDriverRestart = errors.New("the NVIDIA driver was updated, but the old one is still running until this computer restarts, so its GPU can't be used: restart it")

// nvidiaGPUs asks nvidia-smi for NVIDIA GPUs. It returns nil, nil when
// nvidia-smi isn't installed (no NVIDIA GPU or driver).
func nvidiaGPUs() ([]GPU, error) {
	path, err := exec.LookPath("nvidia-smi")
	if err != nil {
		return nil, nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, path,
		"--query-gpu=name,memory.total,memory.free",
		"--format=csv,noheader,nounits")
	var stderr strings.Builder
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		msg := strings.TrimSpace(string(out) + " " + stderr.String())
		if strings.Contains(msg, "version mismatch") {
			return nil, ErrDriverRestart
		}
		if msg != "" {
			return nil, errors.New(msg)
		}
		return nil, err
	}
	return parseNvidiaSMI(string(out))
}

// gpuProblem says why an installed NVIDIA driver didn't report its GPUs.
func gpuProblem(err error) string {
	if errors.Is(err, ErrDriverRestart) {
		return "The NVIDIA driver was updated, but the old one is still running: restart this computer to use its GPU."
	}
	return "The NVIDIA driver isn't working (nvidia-smi: " + err.Error() + "), so its GPU can't be used."
}
