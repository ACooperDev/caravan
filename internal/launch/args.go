// Package launch starts a planned model: llama-server on the leader, using
// the members' RPC servers, behind a small proxy that applies the
// Modelfile's settings.
package launch

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/ACooperDev/caravan/internal/planner"
)

// Device is one llama.cpp device and its free memory.
type Device struct {
	Name    string // e.g. CUDA0, MTL0, RPC1
	FreeMiB uint64
}

// Config is everything llama-server needs.
type Config struct {
	Weights, Vision, Draft string
	Context                uint64
	CacheBits              int // 16 or 8
	Plan                   planner.Plan
	// Devices per plan part, in plan order: the leader's own GPUs first,
	// then each member's GPUs as RPC devices.
	Devices [][]Device
	RPC     []string // members' "host:port", in plan order
	// MTP is how many tokens the model's MTP head drafts per pass; 0 = no
	// MTP speculation.
	MTP    int
	Params map[string]any // Modelfile PARAMETERs
	Port   int            // llama-server's own port (the proxy sits in front)
	Alias  string         // model name clients see, e.g. qwen3.6:35b-a3b-coding
	// DraftSpec is the speculation type for the separate draft model, when
	// llama.cpp can't tell from the file (e.g. "draft-mtp" for Gemma 4
	// assistants). Empty lets llama.cpp decide.
	DraftSpec string
}

// DraftTokens is how many tokens a separate draft model drafts per pass.
const DraftTokens = 4

// Args builds llama-server's arguments.
func (c Config) Args() ([]string, error) {
	if len(c.Devices) != len(c.Plan.Parts) {
		return nil, fmt.Errorf("devices for %d machines, plan has %d", len(c.Devices), len(c.Plan.Parts))
	}
	a := []string{"-m", c.Weights}
	if c.Vision != "" {
		a = append(a, "--mmproj", c.Vision)
		switch {
		case c.Plan.SideOnCPU:
			a = append(a, "--no-mmproj-offload") // no room on the leader's GPU
		case c.Plan.OnMember() && len(c.Devices) > 0 && len(c.Devices[0]) > 0:
			// The vision model follows --device, which here lists only the
			// members: pin it to the leader's GPU. On a member, it shared
			// the RPC connection with the model and the member failed
			// ("graph with uid N not found").
			a = append(a, "--mmproj-device", c.Devices[0][0].Name)
		}
	}
	a = append(a, "-c", strconv.FormatUint(c.Context, 10))
	if c.CacheBits == 8 {
		a = append(a, "-ctk", "q8_0", "-ctv", "q8_0")
	}
	// --rpc must come before -dev, or the RPC devices aren't known yet.
	if len(c.RPC) > 0 {
		a = append(a, "--rpc", strings.Join(c.RPC, ","))
	}

	var names, split []string
	for i, part := range c.Plan.Parts {
		devs := c.Devices[i]
		if len(devs) == 0 || part.Layers == 0 && len(c.Plan.Parts) > 1 {
			if part.Layers > 0 {
				return nil, fmt.Errorf("%s has layers but no devices", part.Machine)
			}
			continue // no layers here (whole on a member): not a device for the model
		}
		for j, n := range shareLayers(part.Layers, devs) {
			names = append(names, devs[j].Name)
			split = append(split, strconv.Itoa(n))
		}
	}
	if len(names) > 0 {
		a = append(a, "-dev", strings.Join(names, ","), "-ts", strings.Join(split, ","))
	}

	// Layers on the CPU: llama.cpp offloads the last -ngl layers, so the
	// first ones stay in RAM, as the plan has it.
	ngl := "999"
	if c.Plan.CPULayers > 0 {
		var total int
		for _, p := range c.Plan.Parts {
			total += p.Layers
		}
		ngl = strconv.Itoa(total)
	}
	a = append(a, "-ngl", ngl)
	if c.Plan.ExpertsInRAM > 0 {
		a = append(a, "--n-cpu-moe", strconv.Itoa(c.Plan.ExpertsInRAM))
	}
	// The plan is already sized; don't let llama.cpp re-fit it.
	a = append(a, "--fit", "off")

	switch {
	case c.MTP > 0:
		a = append(a, "--spec-type", "draft-mtp", "--spec-draft-n-max", strconv.Itoa(c.MTP))
	case c.Draft != "":
		a = append(a, "-md", c.Draft, "-ngld", "999")
		if len(c.Devices) > 0 && len(c.Devices[0]) > 0 {
			a = append(a, "-devd", c.Devices[0][0].Name)
		}
		if c.DraftSpec != "" {
			a = append(a, "--spec-type", c.DraftSpec, "--spec-draft-n-max", strconv.Itoa(DraftTokens))
		}
	}

	a = append(a, modelfileParams(c.Params)...)
	if c.Alias != "" {
		a = append(a, "--alias", c.Alias)
	}
	a = append(a,
		"-np", "1", // one conversation at a time: the context is planned for one
		"--jinja",                        // the model's chat template; needed for tool calls
		"--reasoning-format", "deepseek", // thinking kept apart from the answer
		"--host", "127.0.0.1", "--port", strconv.Itoa(c.Port),
	)
	return a, nil
}

// shareLayers splits a machine's layers over its devices in proportion to
// their free memory.
func shareLayers(layers int, devs []Device) []int {
	out := make([]int, len(devs))
	if len(devs) == 1 {
		out[0] = layers
		return out
	}
	var total uint64
	for _, d := range devs {
		total += d.FreeMiB
	}
	given := 0
	for i, d := range devs {
		if total == 0 {
			out[i] = layers / len(devs)
		} else {
			out[i] = int(uint64(layers) * d.FreeMiB / total)
		}
		given += out[i]
	}
	out[0] += layers - given // rounding
	return out
}

// modelfileParams maps Ollama PARAMETERs to llama-server flags. stop and
// SYSTEM are handled by the proxy; num_ctx is replaced by the planned
// context.
func modelfileParams(p map[string]any) []string {
	flags := []struct{ param, flag string }{
		{"temperature", "--temp"},
		{"top_k", "--top-k"},
		{"top_p", "--top-p"},
		{"min_p", "--min-p"},
		{"repeat_penalty", "--repeat-penalty"},
		{"repeat_last_n", "--repeat-last-n"},
		{"presence_penalty", "--presence-penalty"},
		{"num_predict", "-n"},
		{"seed", "--seed"},
	}
	var a []string
	for _, f := range flags {
		v, ok := p[f.param].(float64)
		if !ok {
			continue
		}
		a = append(a, f.flag, strconv.FormatFloat(v, 'f', -1, 64))
	}
	return a
}

// ParseDevices reads llama-server --list-devices output:
//
//	Available devices:
//	  CUDA0: Quadro RTX 5000 (15943 MiB, 15821 MiB free)
func ParseDevices(out string) []Device {
	var devs []Device
	for _, line := range strings.Split(out, "\n") {
		name, rest, ok := strings.Cut(strings.TrimSpace(line), ": ")
		if !ok || strings.Contains(name, " ") || !strings.HasSuffix(rest, "MiB free)") {
			continue
		}
		d := Device{Name: name}
		if i := strings.LastIndex(rest, ", "); i >= 0 {
			f := strings.Fields(rest[i+2:])
			if len(f) > 0 {
				d.FreeMiB, _ = strconv.ParseUint(f[0], 10, 64)
			}
		}
		devs = append(devs, d)
	}
	return devs
}
