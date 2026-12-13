// Command caravan pools the GPUs of the computers on your network.
package main

import (
	"fmt"
	"os"
	"strings"
)

// version is set at build time with -ldflags "-X main.version=...".
var version = "0.0.0-dev"

const usage = `Caravan pools the GPUs of the computers on your network.

Usage:
  caravan                 leader: find members, pair and select them
  caravan --port N        the same, with Caravan's API on port N (default 8080; remembered)
  caravan join            make this machine a member and wait for a leader
  caravan join --unpair   forget the paired leader, so another can pair
  caravan launch [model]  run a model on the machines selected last time
  caravan stop            stop the model and free the GPUs everywhere (--ollama: Ollama's too)
  caravan chat            chat with the running model in this terminal
  caravan tune [model]    find the fastest MTP setting for a model (a few minutes)
  caravan llama           llama.cpp on this machine: status, install, use <dir>
  caravan models          list Ollama's models: size, context cost, support
  caravan fit <model>     will it fit? largest context, placement
  caravan add <file.gguf> use a model file that isn't in Ollama
  caravan variant <model> save an Ollama variant: --context N, --cpu (CPU only)
  caravan scan            find members on the network (leader)
  caravan forget [member] forget a paired member (no member: list them)
  caravan env claude      print the variables that point Claude Code at Caravan
  caravan env openai      the same for tools with an OpenAI-compatible option
  caravan setup opencode  add Caravan to OpenCode (then each launch updates it)
  caravan info            show this machine's GPUs and memory
  caravan version         show the version

Run "caravan <command> -h" for a command's options.
`

func main() {
	if len(os.Args) < 2 {
		if err := runLeader(nil); err != nil {
			fmt.Fprintln(os.Stderr, "caravan:", err)
			os.Exit(1)
		}
		return
	}
	// "caravan --port 9000": options for the screen.
	if a := os.Args[1]; strings.HasPrefix(a, "-") && a != "-h" && a != "--help" && a != "-v" && a != "--version" {
		if err := runLeader(os.Args[1:]); err != nil {
			fmt.Fprintln(os.Stderr, "caravan:", err)
			os.Exit(1)
		}
		return
	}
	cmd, args := os.Args[1], os.Args[2:]
	var err error
	switch cmd {
	case "join":
		err = runJoin(args)
	case "scan":
		err = runScan(args)
	case "models":
		err = runModels(args)
	case "fit":
		err = runFit(args)
	case "add":
		err = runAdd(args)
	case "llama":
		err = runLlama(args)
	case "launch":
		err = runLaunch(args)
	case "stop":
		err = runStop(args)
	case "tune":
		err = runTune(args)
	case "variant":
		err = runVariant(args)
	case "chat":
		err = runChat(args)
	case "forget":
		err = runForget(args)
	case "setup":
		err = runSetup(args)
	case "env":
		err = runEnv(args)
	case "info":
		err = runInfo(args)
	case "version", "-v", "--version":
		fmt.Println("caravan", version)
	case "help", "-h", "--help":
		fmt.Print(usage)
	default:
		fmt.Fprintf(os.Stderr, "caravan: unknown command %q\n\n%s", cmd, usage)
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "caravan:", err)
		os.Exit(1)
	}
}
