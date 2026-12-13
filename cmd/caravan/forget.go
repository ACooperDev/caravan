package main

import (
	"flag"
	"fmt"
	"os"
	"sort"
	"text/tabwriter"

	"github.com/ACooperDev/caravan/internal/config"
)

// runForget removes a paired member from the leader, or lists the paired
// members when given none.
func runForget(args []string) error {
	fs := flag.NewFlagSet("forget", flag.ExitOnError)
	fs.Usage = func() {
		fmt.Print(`Usage: caravan forget [member]

Forgets a paired member on this leader: its key and its place in the
selection. Name it by its name (or the start of it) or its ID. With no
member, lists the paired members.

The member itself still holds this leader's key until it pairs again.
Selecting it in "caravan" pairs it again with a new code; to pair it with
a different leader, run "caravan join --unpair" on it.
`)
	}
	fs.Parse(args)
	state, err := config.LoadLeader()
	if err != nil {
		return err
	}
	if fs.NArg() == 0 {
		return listPaired(state)
	}
	if fs.NArg() > 1 {
		return fmt.Errorf("one member at a time")
	}
	id, err := state.FindMember(fs.Arg(0))
	if err != nil {
		return err
	}
	name := state.Members[id].Name
	state.Forget(id)
	if err := config.SaveLeader(state); err != nil {
		return err
	}
	fmt.Printf("Forgot %s (%s). Select it in \"caravan\" to pair it again.\n", name, id)
	return nil
}

func listPaired(state *config.Leader) error {
	if len(state.Members) == 0 {
		fmt.Println("No paired members.")
		return nil
	}
	ids := make([]string, 0, len(state.Members))
	for id := range state.Members {
		ids = append(ids, id)
	}
	sort.Slice(ids, func(i, j int) bool { return state.Members[ids[i]].Name < state.Members[ids[j]].Name })
	w := tabwriter.NewWriter(os.Stdout, 0, 0, 3, ' ', 0)
	fmt.Fprintln(w, "Member\tID\tLast address\tSelected")
	for _, id := range ids {
		m := state.Members[id]
		sel := ""
		if state.IsSelected(id) {
			sel = "yes"
		}
		fmt.Fprintf(w, "%s\t%s\t%s\t%s\n", m.Name, id, orDash(m.LastAddr), sel)
	}
	return w.Flush()
}
