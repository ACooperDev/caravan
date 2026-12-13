package launch

import (
	"slices"
	"strings"
	"testing"

	"github.com/ACooperDev/caravan/internal/planner"
)

func indexOf(a []string, s string) int { return slices.Index(a, s) }

func value(t *testing.T, a []string, flag string) string {
	t.Helper()
	i := indexOf(a, flag)
	if i < 0 || i+1 >= len(a) {
		t.Fatalf("%s missing in %v", flag, a)
	}
	return a[i+1]
}

func TestSplitWithMTP(t *testing.T) {
	// (A normal split: the vision model follows --device, the leader's GPU
	// first, so it isn't pinned; see TestWholeOnMember.)
	c := Config{
		Weights: "/w.gguf", Vision: "/v.gguf", Context: 131072, CacheBits: 16,
		Plan: planner.Plan{Machines: 2, Parts: []planner.Part{
			{Machine: "leader", Layers: 26}, {Machine: "mac", FirstLayer: 26, Layers: 15},
		}},
		Devices: [][]Device{{{"CUDA0", 15821}}, {{"RPC0", 12287}}},
		RPC:     []string{"192.168.1.20:50052"},
		MTP:     4,
		Params:  map[string]any{"temperature": 0.6, "top_k": 20.0, "seed": 42.0, "num_ctx": 65536.0, "stop": []any{"<|im_end|>"}},
		Port:    8081,
	}
	a, err := c.Args()
	if err != nil {
		t.Fatal(err)
	}
	if indexOf(a, "--rpc") > indexOf(a, "-dev") {
		t.Error("--rpc must come before -dev")
	}
	for flag, want := range map[string]string{
		"--rpc": "192.168.1.20:50052", "-dev": "CUDA0,RPC0", "-ts": "26,15", "-c": "131072",
		"--mmproj": "/v.gguf", "--spec-type": "draft-mtp", "--spec-draft-n-max": "4",
		"--temp": "0.6", "--seed": "42", "--top-k": "20", "-ngl": "999", "--fit": "off", "-np": "1",
		"--host": "127.0.0.1", "--port": "8081",
	} {
		if got := value(t, a, flag); got != want {
			t.Errorf("%s = %q, want %q", flag, got, want)
		}
	}
	for _, absent := range []string{"--n-cpu-moe", "-ctk", "-md"} {
		if indexOf(a, absent) >= 0 {
			t.Errorf("%s shouldn't be set: %v", absent, a)
		}
	}
	if strings.Contains(strings.Join(a, " "), "65536") {
		t.Error("the Modelfile's num_ctx must not override the planned context")
	}
}

func TestLeaderWithExpertsInRAM(t *testing.T) {
	c := Config{
		Weights: "/w.gguf", Context: 65536, CacheBits: 8,
		Plan:    planner.Plan{Machines: 1, ExpertsInRAM: 22, Parts: []planner.Part{{Machine: "leader", Layers: 41}}},
		Devices: [][]Device{{{"CUDA0", 15821}}},
		Port:    8081,
	}
	a, err := c.Args()
	if err != nil {
		t.Fatal(err)
	}
	if indexOf(a, "--rpc") >= 0 {
		t.Error("no members, no --rpc")
	}
	if value(t, a, "--n-cpu-moe") != "22" || value(t, a, "-ctk") != "q8_0" || value(t, a, "-ctv") != "q8_0" {
		t.Errorf("args: %v", a)
	}
}

func TestDenseLayersOnCPU(t *testing.T) {
	c := Config{
		Weights: "/w.gguf", Context: 8192, CacheBits: 16,
		Plan:    planner.Plan{Machines: 1, CPULayers: 14, Parts: []planner.Part{{Machine: "leader", FirstLayer: 14, Layers: 51}}},
		Devices: [][]Device{{{"CUDA0", 15821}}},
	}
	a, _ := c.Args()
	if value(t, a, "-ngl") != "51" {
		t.Errorf("-ngl should offload the last 51 layers: %v", a)
	}
}

func TestDraftModel(t *testing.T) {
	c := Config{
		Weights: "/w.gguf", Draft: "/d.gguf", Context: 8192, CacheBits: 16,
		Plan:    planner.Plan{Machines: 1, Parts: []planner.Part{{Machine: "leader", Layers: 60}}},
		Devices: [][]Device{{{"CUDA0", 15821}}},
	}
	a, _ := c.Args()
	if value(t, a, "-md") != "/d.gguf" || value(t, a, "-devd") != "CUDA0" {
		t.Errorf("draft model args: %v", a)
	}
}

func TestShareLayers(t *testing.T) {
	got := shareLayers(40, []Device{{"CUDA0", 24000}, {"CUDA1", 8000}})
	if got[0]+got[1] != 40 || got[0] != 30 {
		t.Errorf("shareLayers = %v", got)
	}
}

func TestParseDevices(t *testing.T) {
	out := `ggml_cuda_init: found 1 CUDA devices
Available devices:
  CUDA0: Quadro RTX 5000 (15943 MiB, 15821 MiB free)
  RPC0: 192.168.1.20:50052 (12288 MiB, 12287 MiB free)
`
	d := ParseDevices(out)
	if len(d) != 2 || d[0].Name != "CUDA0" || d[0].FreeMiB != 15821 || d[1].Name != "RPC0" || d[1].FreeMiB != 12287 {
		t.Errorf("ParseDevices = %+v", d)
	}
}

func TestGemmaAssistantDraft(t *testing.T) {
	c := Config{
		Weights: "/w.gguf", Draft: "/assistant.gguf", DraftSpec: "draft-mtp", Context: 65536, CacheBits: 16,
		Plan:    planner.Plan{Machines: 1, Parts: []planner.Part{{Machine: "leader", Layers: 60}}},
		Devices: [][]Device{{{"CUDA0", 15821}}},
	}
	a, _ := c.Args()
	if value(t, a, "-md") != "/assistant.gguf" || value(t, a, "--spec-type") != "draft-mtp" || value(t, a, "--spec-draft-n-max") != "4" {
		t.Errorf("assistant draft args: %v", a)
	}
}

func TestWholeOnMember(t *testing.T) {
	c := Config{
		Weights: "/w.gguf", Vision: "/v.gguf", Context: 32768, CacheBits: 16,
		Plan: planner.Plan{Machines: 2, Parts: []planner.Part{
			{Machine: "leader"}, {Machine: "dell", Layers: 41},
		}},
		Devices: [][]Device{{{"CUDA0", 15821}}, {{"RPC0", 15000}}},
		RPC:     []string{"192.168.1.30:50052"},
		Port:    8081,
	}
	a, err := c.Args()
	if err != nil {
		t.Fatal(err)
	}
	if value(t, a, "-dev") != "RPC0" || value(t, a, "-ts") != "41" {
		t.Errorf("the leader's GPU should hold no layers: %v", a)
	}
	if indexOf(a, "--no-mmproj-offload") >= 0 || value(t, a, "--mmproj-device") != "CUDA0" {
		t.Errorf("vision should be pinned to the leader's GPU: %v", a)
	}
	// A leader without GPU room: the vision model on its CPU.
	c.Plan.SideOnCPU = true
	c.Devices[0] = nil
	a, err = c.Args()
	if err != nil {
		t.Fatal(err)
	}
	if indexOf(a, "--no-mmproj-offload") < 0 || indexOf(a, "--mmproj-device") >= 0 || value(t, a, "-dev") != "RPC0" {
		t.Errorf("want vision on the CPU and only RPC0: %v", a)
	}
}
