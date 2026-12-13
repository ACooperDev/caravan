package launch

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestFollowSpeeds(t *testing.T) {
	path := filepath.Join(t.TempDir(), "llama-server.log")
	os.WriteFile(path, []byte("old line before Caravan started following\n"), 0o644)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	out := make(chan Reply, 4)
	go followSpeeds(ctx, path, out)
	time.Sleep(200 * time.Millisecond)

	// Real lines from a phase 1 run.
	f, _ := os.OpenFile(path, os.O_APPEND|os.O_WRONLY, 0)
	f.WriteString("1.52.493.253 I slot print_timing: id  0 | task 0 | prompt eval time =    3963.17 ms /  2853 tokens (    1.39 ms per token,   719.88 tokens per second)\n")
	f.WriteString("1.52.493.256 I slot print_timing: id  0 | task 0 |        eval time =    6977.40 ms /   256 tokens (   27.36 ms per token,    36.55 tokens per second)\n")
	f.WriteString("1.52.493.318 I slot      release: id  0 | task 0 | stop processing: n_tokens = 3108, truncated = 0\n")
	f.Close()

	select {
	case r := <-out:
		if r.Tokens != 256 || r.TokS != 36.55 || r.PromptTokens != 2853 || r.Context != 3108 {
			t.Errorf("got %+v", r)
		}
		if s := r.String(); !strings.Contains(s, "reply: 256 tokens at 36.5 tok/s") || !strings.Contains(s, "prompt 2853 tokens at 719.9 tok/s") {
			t.Errorf("got %q", s)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("no speed reported")
	}
}

// llama-server dying at load with a failed GPU allocation is reported as
// ErrLoadOutOfMemory, so the launch can retry with a fresh plan; any other
// failure isn't.
func TestLoadOutOfMemory(t *testing.T) {
	cases := map[string]bool{
		"ggml_backend_cuda_buffer_type_alloc_buffer: allocating 860.98 MiB on device 0: cudaMalloc failed: out of memory\n": true,
		"llama_model_load: error loading model: unknown model architecture\n":                                               false,
	}
	for logText, want := range cases {
		logPath := filepath.Join(t.TempDir(), "llama-server.log")
		os.WriteFile(logPath, []byte(logText), 0o644)
		exited := make(chan struct{})
		close(exited)
		waitErr := errors.New("signal: aborted")
		r := &Runner{Config: Config{Port: 1}, LoadTimeout: time.Minute}
		err := r.waitHealthy(context.Background(), exited, &waitErr, logPath)
		if errors.Is(err, ErrLoadOutOfMemory) != want {
			t.Errorf("%q: got %v", logText, err)
		}
	}
}
