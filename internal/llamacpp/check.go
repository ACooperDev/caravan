package llamacpp

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

// CheckLoad asks llama.cpp itself whether it can load a model: it starts
// llama-server with the weights (and vision file, if any) on the CPU only,
// with a tiny context, and waits for "model loaded" or an error. With
// memory-mapped files and repacking off this takes a second or two, even
// for big models, and uses no GPU memory. --jinja is passed, as for a real
// launch, so the chat template is checked too.
//
// ok reports whether it loaded; reason is llama.cpp's error when it didn't.
// err is for failures of the check itself (llama-server missing, timeout).
func CheckLoad(ctx context.Context, in Install, weights, vision string) (ok bool, reason string, err error) {
	port, err := freePort()
	if err != nil {
		return false, "", err
	}
	args := []string{"-m", weights, "-dev", "none", "-c", "256", "-np", "1",
		"--no-warmup", "--no-repack", "--jinja", "--host", "127.0.0.1", "--port", strconv.Itoa(port)}
	if vision != "" {
		args = append(args, "--mmproj", vision, "--no-mmproj-offload")
	}
	ctx, cancel := context.WithTimeout(ctx, 3*time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, in.Exe("llama-server"), args...)
	cmd.Env = in.Env()
	pr, pw := io.Pipe()
	cmd.Stdout, cmd.Stderr = pw, pw
	if err := cmd.Start(); err != nil {
		return false, "", err
	}
	exited := make(chan error, 1)
	go func() {
		exited <- cmd.Wait()
		pw.Close()
	}()
	defer func() {
		cmd.Process.Kill()
		<-exited
	}()

	var errLines []string
	sc := bufio.NewScanner(pr)
	sc.Buffer(make([]byte, 64*1024), 1024*1024)
	for sc.Scan() {
		line := sc.Text()
		if strings.Contains(line, "model loaded") || strings.Contains(line, "listening on") {
			go io.Copy(io.Discard, pr) // let it finish writing while we stop it
			return true, "", nil
		}
		if isErrorLine(line) {
			errLines = append(errLines, cleanLogLine(line))
		}
	}
	if ctx.Err() != nil {
		return false, "", errors.New("timed out waiting for llama-server to load the model")
	}
	return false, loadReason(errLines), nil
}

// isErrorLine picks llama.cpp's error lines ("... E llama_model_load: ...").
func isErrorLine(line string) bool {
	f := strings.Fields(line)
	if len(f) >= 2 && f[1] == "E" {
		return true
	}
	l := strings.ToLower(line)
	return strings.Contains(l, "error") || strings.Contains(l, "failed")
}

// cleanLogLine drops the timestamp and level from a llama.cpp log line.
func cleanLogLine(line string) string {
	f := strings.Fields(line)
	if len(f) >= 3 && f[1] == "E" {
		return strings.Join(f[2:], " ")
	}
	return strings.TrimSpace(line)
}

// loadReason picks the most telling error: the first that says what's
// wrong, not the generic "failed to load model" lines that follow it.
func loadReason(lines []string) string {
	for _, l := range lines {
		if strings.Contains(l, "error loading model") || strings.Contains(l, "not found") ||
			strings.Contains(l, "unknown model architecture") || strings.Contains(l, "wrong") {
			if _, after, ok := strings.Cut(l, "error loading model: "); ok {
				return after
			}
			return l
		}
	}
	if len(lines) > 0 {
		return lines[0]
	}
	return "llama-server stopped without loading the model"
}

func freePort() (int, error) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, fmt.Errorf("finding a free port: %w", err)
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port, nil
}
