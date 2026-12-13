package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/ACooperDev/caravan/internal/config"
	"github.com/ACooperDev/caravan/internal/ollama"
)

// tuneDrafts are the MTP draft counts "caravan tune" compares (0 = MTP off).
// 3 was never the best in our measurements, so it's left
// out to save a launch.
var tuneDrafts = []int{0, 1, 2, 4}

// tuneClient limits each test request, so one that's stuck (e.g. a member
// dropped out) can't hang the run.
var tuneClient = &http.Client{Timeout: 5 * time.Minute}

// tuneResult is one draft count's speeds on the fixed test.
type tuneResult struct {
	Drafts        int
	Explain, Edit float64 // tok/s generating
	Tokens        int
	Seconds       float64
	Err           error
}

func (r tuneResult) overall() float64 {
	if r.Seconds == 0 {
		return 0
	}
	return float64(r.Tokens) / r.Seconds
}

func runTune(args []string) error {
	fs := flag.NewFlagSet("tune", flag.ExitOnError)
	ctxFlag := fs.Int("context", 0, "context in tokens (default: as \"caravan launch\" would)")
	cache := fs.Int("cache", 0, "context cache: 16 or 8 bits (default: the model's setting)")
	fs.Usage = func() {
		fmt.Println("Usage: caravan tune [model] [--context N] [--cache 8]\n\n" +
			"Finds the fastest MTP setting for a model on the selected machines: launches it\n" +
			"with MTP off and with 1, 2 and 4 draft tokens, runs the same short test each time\n" +
			"(explaining code, and a code edit), and keeps the fastest for later launches.\n" +
			"Takes a few minutes, mostly loading the model four times.")
		fs.PrintDefaults()
	}
	var name string
	if len(args) > 0 && !strings.HasPrefix(args[0], "-") {
		name, args = args[0], args[1:]
	}
	fs.Parse(args)

	ctx, stop := stopContext()
	defer stop()
	state, err := config.LoadLeader()
	if err != nil {
		return err
	}
	if err := migrateMTP(state); err != nil {
		return err
	}
	if name == "" {
		name = state.LastModel
	}
	if name == "" {
		return errors.New("which model?")
	}
	om, err := findModel(name)
	if err != nil {
		return err
	}
	p, err := loadProfile(om)
	if err != nil {
		return err
	}
	if !p.Supported {
		return fmt.Errorf("%s can't run with Caravan: %s", om.Name, p.Problem())
	}
	if !p.HasMTP {
		return fmt.Errorf("%s has no MTP head, so there's nothing to tune", om.Name)
	}

	out := os.Stdout
	fmt.Fprintf(out, "Tuning MTP for %s: %d launches, the same short test each time.\n", om.Name, len(tuneDrafts))
	var results []tuneResult
	split := false
	for _, n := range tuneDrafts {
		if ctx.Err() != nil {
			return nil
		}
		fmt.Fprintf(out, "  %-24s ", draftsLabel(n)+"…")
		opt := launchOptions{Context: uint64(*ctxFlag), Cache: *cache, NoDraft: n == 0, Draft: n, NoRecord: true}
		res := tuneOne(ctx, state, om, opt, &split)
		if res.Err != nil && ctx.Err() == nil {
			// Once more: a hiccup (a member slow to free memory, another app
			// taking the GPU) shouldn't spoil the comparison.
			fmt.Fprintf(out, "failed (%v), trying again… ", shortErr(res.Err))
			res = tuneOne(ctx, state, om, opt, &split)
		}
		res.Drafts = n
		if res.Err != nil {
			fmt.Fprintf(out, "failed: %v\n", shortErr(res.Err))
		} else {
			fmt.Fprintf(out, "explain %5.1f tok/s, code edit %5.1f tok/s\n", res.Explain, res.Edit)
		}
		results = append(results, res)
	}
	if ctx.Err() != nil {
		return nil
	}
	return saveTune(out, state, om.Name, om.WeightsID(), split, results)
}

// tuneOne launches the model with one setting, runs the test once it's up,
// and stops it. The launch's own output is hidden.
func tuneOne(ctx context.Context, state *config.Leader, om ollama.Model, opt launchOptions, split *bool) tuneResult {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	var res tuneResult
	done := make(chan struct{})
	opt.Ready = func(s bool) {
		*split = s
		res = runTuneTest(ctx)
		close(done)
		if res.Err != nil {
			// If llama-server stopped (e.g. a member dropped out), give the
			// launch a moment to notice: its reason beats the test's
			// ("502 Bad Gateway").
			time.Sleep(2 * time.Second)
		}
		cancel() // stop the model: llama-server and the members
	}
	realOut := os.Stdout
	if null, err := os.Open(os.DevNull); err == nil {
		os.Stdout = null
		defer func() { os.Stdout = realOut; null.Close() }()
	}
	err := launchFresh(ctx, state, om, opt)
	select {
	case <-done:
		if res.Err != nil && err != nil {
			res.Err = err // why the model stopped, e.g. which member dropped out
		}
		return res
	default:
	}
	if err == nil {
		err = errors.New("stopped before the test ran")
	}
	return tuneResult{Err: err}
}

// The fixed test: code the model explains, and a file it edits. The same
// for every setting, thinking off, temperature 0.
func runTuneTest(ctx context.Context) tuneResult {
	var res tuneResult
	send := func(prompt string, maxTokens int) (int, float64, error) {
		body, _ := json.Marshal(map[string]any{
			"messages":    []map[string]string{{"role": "user", "content": prompt}},
			"max_tokens":  maxTokens,
			"temperature": 0,
			// Each run reads the prompt afresh, so runs are alike.
			"cache_prompt":         false,
			"chat_template_kwargs": map[string]any{"enable_thinking": false},
		})
		req, _ := http.NewRequestWithContext(ctx, "POST", "http://"+apiAddr()+"/v1/chat/completions", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		resp, err := tuneClient.Do(req)
		if err != nil {
			return 0, 0, err
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		if resp.StatusCode != http.StatusOK {
			return 0, 0, fmt.Errorf("%s: %s", resp.Status, strings.TrimSpace(string(b)))
		}
		var r struct {
			Timings struct {
				N   int     `json:"predicted_n"`
				TPS float64 `json:"predicted_per_second"`
			} `json:"timings"`
		}
		if err := json.Unmarshal(b, &r); err != nil || r.Timings.TPS == 0 {
			return 0, 0, fmt.Errorf("no timings in the reply")
		}
		return r.Timings.N, r.Timings.TPS, nil
	}
	add := func(n int, tps float64) {
		res.Tokens += n
		res.Seconds += float64(n) / tps
	}
	if _, _, err := send("Say hello.", 8); err != nil { // warm-up
		res.Err = err
		return res
	}
	code := tuneCode()
	var explainTok int
	var explainSec float64
	for i := 0; i < 2; i++ {
		n, tps, err := send(fmt.Sprintf("Run %d.\n%s\n\nExplain what this code does, function by function.", i, code), 256)
		if err != nil {
			res.Err = err
			return res
		}
		add(n, tps)
		explainTok += n
		explainSec += float64(n) / tps
	}
	res.Explain = float64(explainTok) / explainSec
	n, tps, err := send("Rename the key \"user_id\" to \"account_id\" everywhere in this file. Return the whole file, nothing else, in one code block.\n\n```python\n"+code+"```", 2048)
	if err != nil {
		res.Err = err
		return res
	}
	add(n, tps)
	res.Edit = tps
	return res
}

// tuneCode is the test's source file: six small Python functions.
func tuneCode() string {
	var b strings.Builder
	for i := 0; i < 6; i++ {
		fmt.Fprintf(&b, `def handler_%d(request, config):
    """Handle request type %d and return a response dict."""
    user = request.get("user_id")
    if user is None:
        return {"status": "error", "message": "missing user", "code": %d}
    limit = config.get("max_items", %d)
    items = [x for x in request.get("items", []) if x.get("enabled")]
    total = sum(x.get("price", 0) * x.get("qty", 1) for x in items[:limit])
    return {"status": "ok", "user_id": user, "total": total, "count": len(items)}

`, i, i, 400+i, 10+i)
	}
	return b.String()
}

// saveTune prints the results, keeps the fastest for later launches of this
// model (by its weights, id) on this setup, and turns tuning on for it so launches use it.
func saveTune(out io.Writer, state *config.Leader, model, id string, split bool, results []tuneResult) error {
	speeds := map[int]*config.Speed{}
	for _, r := range results {
		if r.Err == nil {
			// Enough to count as measured (config.Speed.Measured): 3 replies.
			speeds[r.Drafts] = &config.Speed{Replies: 3, Tokens: r.Tokens, Seconds: r.Seconds}
		} else {
			// A setting that failed counts as measured and slowest, so
			// tuning neither picks it nor tries it again.
			speeds[r.Drafts] = &config.Speed{Replies: 3, Tokens: config.MeasuredTokens, Seconds: 1e9}
		}
	}
	if r := speeds[0]; r == nil || r.Seconds >= 1e9 {
		return errors.New("the test with MTP off failed, so there's nothing to compare against")
	}
	best, done := config.TuneMTP(speeds)
	if !done {
		return errors.New("too few settings could be tested")
	}
	fmt.Fprintf(out, "\n%-24s %10s %10s %10s\n", "Setting", "Explain", "Code edit", "Overall")
	for _, r := range results {
		if r.Err != nil {
			continue
		}
		mark := ""
		if r.Drafts == best {
			mark = "  ← fastest"
		}
		fmt.Fprintf(out, "%-24s %10.1f %10.1f %10.1f%s\n", draftsLabel(r.Drafts), r.Explain, r.Edit, r.overall(), mark)
	}
	fmt.Fprintln(out, "(tok/s generating; overall = all the test's tokens over its time)")

	all := state.MTPSpeedsFor(id, split)
	for n := range all {
		delete(all, n)
	}
	for n, s := range speeds {
		all[n] = s
	}
	state.SetMTPAuto(id, true)
	if err := config.SaveLeader(state); err != nil {
		return err
	}
	fmt.Fprintf(out, "\nSaved: launches of %s %s now use %s (MTP column: auto). Press s in the model list to go back to the model's own setting.\n",
		model, where(split), draftsLabel(best))
	return nil
}

// shortErr is an error's first line, for the progress lines.
func shortErr(err error) string {
	first, _, _ := strings.Cut(err.Error(), "\n")
	return first
}
