package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"net/http"
	"os"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/ACooperDev/caravan/internal/config"
)

// envVar is one environment variable for a client.
type envVar struct{ Name, Value string }

// claudeEnv is what Claude Code needs to use Caravan's API with model. Every
// model alias goes to the one model Caravan runs, so subagents and
// background tasks use it too. contextTokens (0 if unknown) tells Claude
// Code when to compact: it assumes 1M tokens for a model it doesn't know.
func claudeEnv(model string, contextTokens uint64) []envVar {
	vars := []envVar{
		{"ANTHROPIC_BASE_URL", "http://" + apiAddr()},
		{"ANTHROPIC_AUTH_TOKEN", "caravan"}, // llama-server checks no key; Claude Code wants one
		{"ANTHROPIC_MODEL", model},
		{"ANTHROPIC_DEFAULT_FABLE_MODEL", model},
		{"ANTHROPIC_DEFAULT_OPUS_MODEL", model},
		{"ANTHROPIC_DEFAULT_SONNET_MODEL", model},
		{"ANTHROPIC_DEFAULT_HAIKU_MODEL", model},
		{"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"},
	}
	if contextTokens > 0 {
		vars = append(vars, envVar{"CLAUDE_CODE_MAX_CONTEXT_TOKENS", strconv.FormatUint(contextTokens, 10)})
	}
	return vars
}

// openaiEnv is what tools with an OpenAI-compatible option read: the
// OpenAI SDKs (OPENAI_BASE_URL) and older tools such as LiteLLM and Aider
// (OPENAI_API_BASE). llama-server checks no key, but many tools want one.
func openaiEnv() []envVar {
	base := "http://" + apiAddr() + "/v1"
	return []envVar{
		{"OPENAI_BASE_URL", base},
		{"OPENAI_API_BASE", base},
		{"OPENAI_API_KEY", "caravan"},
	}
}

// formatEnv writes vars as commands for a shell: sh (bash, zsh), fish or
// powershell.
func formatEnv(vars []envVar, shell string) (string, error) {
	var b strings.Builder
	for _, v := range vars {
		switch shell {
		case "sh":
			fmt.Fprintf(&b, "export %s=%s\n", v.Name, shQuote(v.Value))
		case "fish":
			fmt.Fprintf(&b, "set -gx %s %s\n", v.Name, shQuote(v.Value))
		case "powershell":
			fmt.Fprintf(&b, "$env:%s = '%s'\n", v.Name, strings.ReplaceAll(v.Value, "'", "''"))
		default:
			return "", fmt.Errorf("unknown shell %q (sh, fish or powershell)", shell)
		}
	}
	return b.String(), nil
}

// shQuote quotes s for sh and fish.
func shQuote(s string) string {
	if s != "" && strings.Trim(s, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.:/") == "" {
		return s
	}
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}

// running is the model Caravan's API serves and its context.
type running struct {
	Model   string // "" if nothing runs
	Context uint64 // tokens; 0 if unknown
}

// runningModel asks Caravan's API which model runs, and llama-server's
// /props for its context.
func runningModel(ctx context.Context) running {
	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	var list struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if getJSON(ctx, "/v1/models", &list) != nil || len(list.Data) == 0 {
		return running{}
	}
	var props struct {
		Settings struct {
			NCtx uint64 `json:"n_ctx"`
		} `json:"default_generation_settings"`
	}
	getJSON(ctx, "/props", &props)
	return running{Model: list.Data[0].ID, Context: props.Settings.NCtx}
}

// getJSON reads a JSON answer from Caravan's API.
func getJSON(ctx context.Context, path string, v any) error {
	req, _ := http.NewRequestWithContext(ctx, "GET", "http://"+apiAddr()+path, nil)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return errors.New(resp.Status)
	}
	return json.NewDecoder(resp.Body).Decode(v)
}

func runEnv(args []string) error {
	fs := flag.NewFlagSet("env", flag.ExitOnError)
	defShell := "sh"
	if runtime.GOOS == "windows" {
		defShell = "powershell"
	}
	shell := fs.String("shell", defShell, "sh (bash, zsh), fish or powershell")
	model := fs.String("model", "", "model name (default: the running model, else the last one launched)")
	fs.Usage = func() {
		fmt.Print(`Usage: caravan env claude|openai [--model NAME] [--shell sh|fish|powershell]

Prints the environment variables that point a client at Caravan's API:
claude for Claude Code, openai for tools with an OpenAI-compatible option
(the OpenAI SDKs, Aider, LiteLLM and others). Use them in the shell you
start the client from:

  eval "$(caravan env claude)"                       # bash, zsh
  caravan env claude --shell fish | source           # fish
  caravan env claude | Out-String | Invoke-Expression   # PowerShell

`)
		fs.PrintDefaults()
	}
	if len(args) == 0 || strings.HasPrefix(args[0], "-") {
		fs.Usage()
		return errors.New("which client? (claude or openai)")
	}
	client, rest := args[0], args[1:]
	fs.Parse(rest)
	if client != "claude" && client != "openai" {
		return fmt.Errorf("unknown client %q (claude or openai)", client)
	}

	run := runningModel(context.Background())
	name, ctxTokens := *model, uint64(0)
	if name == "" || name == run.Model {
		name, ctxTokens = run.Model, run.Context
	}
	if name == "" {
		state, err := config.LoadLeader()
		if err != nil {
			return err
		}
		name = state.LastModel
		if name != "" && client == "claude" {
			// stderr, so eval only sees the variables.
			fmt.Fprintf(os.Stderr, "# No model is running; using the last one launched, %s. Run this again once it runs, to tell Claude Code its context.\n", name)
		}
	}
	if name == "" && client == "claude" {
		return errors.New(`no model running and none launched yet; use --model NAME`)
	}
	vars := claudeEnv(name, ctxTokens)
	if client == "openai" {
		vars = openaiEnv()
		if name != "" {
			// There's no common variable for the model: tools take it as
			// an option. stderr, so eval only sees the variables.
			fmt.Fprintf(os.Stderr, "# Model name for the tool: %s\n", name)
		}
	}
	out, err := formatEnv(vars, *shell)
	if err != nil {
		return err
	}
	fmt.Print(out)
	return nil
}
