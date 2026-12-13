package main

import (
	"bufio"
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"strings"

	"github.com/ACooperDev/caravan/internal/chat"
)

// runChat is a simple terminal chat with the running model.
func runChat(args []string) error {
	fs := flag.NewFlagSet("chat", flag.ExitOnError)
	system := fs.String("system", "", "system prompt (default: the model's own, from its Modelfile)")
	hide := fs.Bool("hide-thinking", false, "don't print the model's thinking")
	fs.Usage = func() {
		fmt.Print(`Usage: caravan chat [--system TEXT] [--hide-thinking]

Chat with the model Caravan is running, in this terminal. Type a message
and press enter. Ctrl-C stops a reply; /reset starts over; /exit or
Ctrl-D quits.

`)
		fs.PrintDefaults()
	}
	fs.Parse(args)

	run := runningModel(context.Background())
	if run.Model == "" {
		return errors.New(`no model is running; start one with "caravan" or "caravan launch"`)
	}
	tty := isTerminal(os.Stdout)
	s := &chat.Session{
		BaseURL: "http://" + apiAddr(), Model: run.Model, System: *system,
		Out: os.Stdout, ShowThinking: !*hide, Faint: tty,
	}
	fmt.Printf("Chatting with %s", run.Model)
	if run.Context > 0 {
		fmt.Printf(" (%s context)", tokens(run.Context))
	}
	fmt.Println(". Ctrl-C stops a reply, /reset starts over, /exit quits.")

	// Ctrl-C stops the reply in progress; at the prompt, it quits.
	sigs := make(chan os.Signal, 1)
	signal.Notify(sigs, os.Interrupt)
	defer signal.Stop(sigs)
	lines := make(chan string)
	go func() {
		sc := bufio.NewScanner(os.Stdin)
		sc.Buffer(make([]byte, 64*1024), 1<<20)
		for sc.Scan() {
			lines <- sc.Text()
		}
		close(lines)
	}()

	for {
		if tty {
			fmt.Print("\n> ")
		}
		var line string
		select {
		case l, ok := <-lines:
			if !ok {
				fmt.Println()
				return nil
			}
			line = strings.TrimSpace(l)
		case <-sigs:
			fmt.Println()
			return nil
		}
		switch line {
		case "":
			continue
		case "/exit", "/quit":
			return nil
		case "/reset":
			s.Reset()
			fmt.Println("Started over.")
			continue
		}
		if !tty {
			fmt.Printf("\n> %s\n", line)
		}
		fmt.Println()
		ctx, cancel := context.WithCancel(context.Background())
		done := make(chan struct{})
		go func() {
			select {
			case <-sigs:
				cancel()
			case <-done:
			}
		}()
		st, err := s.Send(ctx, line)
		close(done)
		cancel()
		if err != nil {
			fmt.Fprintln(os.Stderr, "caravan:", err)
			if run := runningModel(context.Background()); run.Model == "" {
				return errors.New("the model stopped")
			}
			continue
		}
		if info := st.String(); info != "" {
			if tty {
				info = "\x1b[2m(" + info + ")\x1b[22m"
			} else {
				info = "(" + info + ")"
			}
			fmt.Println(info)
		}
	}
}

// isTerminal reports whether f is a terminal (not a pipe or file).
func isTerminal(f *os.File) bool {
	fi, err := f.Stat()
	return err == nil && fi.Mode()&os.ModeCharDevice != 0
}
