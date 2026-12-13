package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"strings"

	"github.com/ACooperDev/caravan/internal/config"
	"github.com/ACooperDev/caravan/internal/opencode"
)

// runSetup adds Caravan to a client's own config: today OpenCode.
func runSetup(args []string) error {
	fs := flag.NewFlagSet("setup", flag.ExitOnError)
	fs.Usage = func() {
		fmt.Print(`Usage: caravan setup opencode

Adds Caravan as a provider in OpenCode's global config
(~/.config/opencode/opencode.json), with the running model (else the last
one launched) and its context. After that, each "caravan launch" adds or
updates the model it runs there. The rest of the file is kept, and a backup
is made before each change. To stop the updates, set "no_opencode": true
in Caravan's leader.json.
`)
	}
	if len(args) == 0 || strings.HasPrefix(args[0], "-") {
		fs.Usage()
		return errors.New("which client? (opencode)")
	}
	if args[0] != "opencode" {
		return fmt.Errorf("unknown client %q (opencode)", args[0])
	}
	fs.Parse(args[1:])

	run := runningModel(context.Background())
	m := opencode.Model{ID: run.Model, Context: run.Context}
	if m.ID == "" {
		state, err := config.LoadLeader()
		if err != nil {
			return err
		}
		if m.ID = state.LastModel; m.ID == "" {
			return errors.New(`no model running and none launched yet: launch one first`)
		}
		fmt.Printf("No model is running; adding the last one launched, %s. Its next launch fills in its context.\n", m.ID)
	}
	if om, err := findModel(m.ID); err == nil {
		m.Vision = om.Vision != ""
		if p, err := loadProfile(om); err == nil {
			m.Thinking = p.Thinking
		}
	}
	return registerOpenCode(m, true)
}
