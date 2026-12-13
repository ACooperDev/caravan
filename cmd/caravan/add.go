package main

import (
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"github.com/ACooperDev/caravan/internal/config"
	"github.com/ACooperDev/caravan/internal/gguf"
	"github.com/ACooperDev/caravan/internal/ollama"
	"github.com/ACooperDev/caravan/internal/profile"
)

// runAdd remembers a plain GGUF file as a model.
func runAdd(args []string) error {
	fs := flag.NewFlagSet("add", flag.ExitOnError)
	name := fs.String("name", "", "name to show (default: the file name)")
	vision := fs.String("vision", "", "vision projector GGUF (mmproj) that goes with it")
	remove := fs.Bool("remove", false, "forget the model instead")
	fs.Usage = func() {
		fmt.Println("Usage: caravan add <model.gguf> [--name n] [--vision mmproj.gguf]\n       caravan add --remove <name>")
		fs.PrintDefaults()
	}
	var file string
	if len(args) > 0 && !strings.HasPrefix(args[0], "-") {
		file, args = args[0], args[1:]
	}
	fs.Parse(args)
	if file == "" && fs.NArg() > 0 {
		file = fs.Arg(0)
	}
	if file == "" {
		fs.Usage()
		return fmt.Errorf("which file?")
	}
	state, err := config.LoadLeader()
	if err != nil {
		return err
	}
	if *remove {
		for i, f := range state.Files {
			if f.Name == file {
				state.Files = append(state.Files[:i], state.Files[i+1:]...)
				fmt.Printf("Forgot %s (the file is untouched).\n", file)
				return config.SaveLeader(state)
			}
		}
		return fmt.Errorf("no added model called %q", file)
	}

	abs, err := filepath.Abs(file)
	if err != nil {
		return err
	}
	g, err := gguf.Open(abs)
	if err != nil {
		return err
	}
	p, err := profile.FromGGUF(g)
	if err != nil {
		return err
	}
	mf := config.ModelFile{Name: *name, Path: abs}
	if mf.Name == "" {
		mf.Name = strings.TrimSuffix(filepath.Base(abs), filepath.Ext(abs))
	}
	if *vision != "" {
		if mf.Vision, err = filepath.Abs(*vision); err != nil {
			return err
		}
		if _, err := gguf.Open(mf.Vision); err != nil {
			return fmt.Errorf("vision file: %w", err)
		}
	}
	for i, f := range state.Files {
		if f.Name == mf.Name {
			state.Files = append(state.Files[:i], state.Files[i+1:]...)
		}
	}
	state.Files = append(state.Files, mf)
	if err := config.SaveLeader(state); err != nil {
		return err
	}
	fmt.Printf("Added %s (%s, %s). It's now in the model list.\n", mf.Name, p.Arch, gb(p.Weights()))
	if !p.Supported {
		fmt.Printf("Note: it can't run yet: %s.\n", p.Problem())
	}
	return nil
}

// runVariant saves an Ollama variant of a model with a set context.
func runVariant(args []string) error {
	fs := flag.NewFlagSet("variant", flag.ExitOnError)
	ctx := fs.Int("context", 0, "context in tokens, e.g. 131072")
	cpu := fs.Bool("cpu", false, "run on the CPU only (PARAMETER num_gpu 0): for an app's small model, e.g. editor autocomplete, so it never competes with Caravan for the GPU")
	name := fs.String("name", "", "new model name (default: <model>-<context/1024>k, and -cpu with --cpu)")
	fs.Usage = func() {
		fmt.Println("Usage: caravan variant <model> [--context N] [--cpu] [--name new-name]\n\nCreates an Ollama model that uses the same files, with PARAMETER num_ctx N\nand/or num_gpu 0 (CPU only).")
		fs.PrintDefaults()
	}
	var model string
	if len(args) > 0 && !strings.HasPrefix(args[0], "-") {
		model, args = args[0], args[1:]
	}
	fs.Parse(args)
	if model == "" || *ctx <= 0 && !*cpu {
		fs.Usage()
		return fmt.Errorf("a model, and --context or --cpu, are required")
	}
	dir, err := ollama.Dir()
	if err != nil {
		return err
	}
	om, err := ollama.Find(dir, model)
	if err != nil {
		return err
	}
	newName := *name
	if newName == "" {
		newName = variantName(om.Name, *ctx, *cpu)
	}
	modelfile := "FROM " + om.Name + "\n"
	if *ctx > 0 {
		modelfile += fmt.Sprintf("PARAMETER num_ctx %d\n", *ctx)
	}
	if *cpu {
		modelfile += "PARAMETER num_gpu 0\n"
	}
	tmp, err := os.CreateTemp("", "caravan-modelfile-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	if _, err := tmp.WriteString(modelfile); err != nil {
		return err
	}
	tmp.Close()

	fmt.Printf("Creating %s:\n%s\n", newName, modelfile)
	cmd := exec.Command("ollama", "create", newName, "-f", tmp.Name())
	cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("ollama create: %w", err)
	}
	fmt.Printf("Done. %s shares %s's files; it shows up in Ollama, Caravan and pi.\n", newName, om.Name)
	if *cpu {
		fmt.Printf("Point the app at %s instead of %s: Ollama then runs it on the CPU only.\n", newName, om.Name)
	}
	return nil
}

// variantName names a variant: model-128k, model-cpu or model-128k-cpu.
func variantName(model string, ctx int, cpu bool) string {
	name := model
	if ctx > 0 {
		name += fmt.Sprintf("-%dk", ctx/1024)
	}
	if cpu {
		name += "-cpu"
	}
	return name
}
