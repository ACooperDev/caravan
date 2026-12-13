package main

import (
	"context"
	"fmt"
	"os"
	"os/signal"
	"runtime"
	"strings"
	"time"

	"github.com/ACooperDev/caravan/internal/config"
	"github.com/ACooperDev/caravan/internal/hw"
	"github.com/ACooperDev/caravan/internal/llamacpp"
)

// llamaInstall returns this machine's llama.cpp: the user's own build if
// set, otherwise the downloaded pinned build. With download set, a missing
// build is downloaded (with progress on stdout).
func llamaInstall(ctx context.Context, download bool) (llamacpp.Install, error) {
	cfg, err := config.LoadLlama()
	if err != nil {
		return llamacpp.Install{}, err
	}
	if cfg.Dir != "" {
		return llamacpp.Use(cfg.Dir)
	}
	b, err := llamacpp.Choose(runtime.GOOS, runtime.GOARCH, hw.Detect(), llamacpp.DriverCUDA())
	if err != nil {
		return llamacpp.Install{}, err
	}
	if in, ok := llamacpp.Find(b); ok {
		return in, nil
	}
	if !download {
		return llamacpp.Install{}, fmt.Errorf("llama.cpp %s (%s) isn't installed yet", llamacpp.Version, b.Variant)
	}
	fmt.Printf("Downloading llama.cpp %s for %s…\n", llamacpp.Version, b.Variant)
	last := time.Time{}
	in, err := llamacpp.Download(ctx, b, func(done, total int64) {
		if time.Since(last) > 2*time.Second || done == total {
			last = time.Now()
			fmt.Printf("  %.0f%% of %.0f MB\n", 100*float64(done)/float64(total), float64(total)/1e6)
		}
	})
	if err != nil {
		return llamacpp.Install{}, err
	}
	fmt.Printf("Installed in %s\n", in.Dir)
	return in, nil
}

func runLlama(args []string) error {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	sub := ""
	if len(args) > 0 {
		sub = args[0]
	}
	switch sub {
	case "", "status":
		in, err := llamaInstall(ctx, false)
		if err != nil {
			fmt.Println(err)
			fmt.Println(`Run "caravan llama install" to download it, or "caravan llama use <folder>" to use your own build.`)
			return nil
		}
		return describeLlama(in)
	case "install":
		in, err := llamaInstall(ctx, true)
		if err != nil {
			return err
		}
		return describeLlama(in)
	case "use":
		if len(args) < 2 {
			return fmt.Errorf(`usage: caravan llama use <folder with llama-server>   or   caravan llama use --download`)
		}
		cfg := &config.Llama{}
		if args[1] != "--download" {
			in, err := llamacpp.Use(args[1])
			if err != nil {
				return err
			}
			cfg.Dir = in.Dir
			if err := describeLlama(in); err != nil {
				return err
			}
		}
		if err := config.SaveLlama(cfg); err != nil {
			return err
		}
		if cfg.Dir == "" {
			fmt.Println("Caravan will use the downloaded build.")
		} else {
			fmt.Println("Caravan will use this build.")
		}
		return nil
	}
	return fmt.Errorf("unknown: caravan llama %s (try status, install, use)", sub)
}

func describeLlama(in llamacpp.Install) error {
	kind := "downloaded"
	if in.Own {
		kind = "your own build"
	}
	fmt.Printf("llama.cpp: %s (%s)\n", in.Dir, kind)
	v, err := llamacpp.VersionOf(in)
	if err != nil {
		return fmt.Errorf("llama-server --version failed: %v\n%s", err, v)
	}
	fmt.Println("  " + firstLine(v))
	if llamacpp.Matches(v) {
		fmt.Printf("  Matches the pinned version %s (commit %s).\n", llamacpp.Version, llamacpp.Commit)
	} else {
		fmt.Printf("  Warning: not the pinned version %s (commit %s). Every machine must run the same version.\n", llamacpp.Version, llamacpp.Commit)
	}
	return nil
}

// firstLine is the first line of s, without Windows' trailing \r.
func firstLine(s string) string {
	line, _, _ := strings.Cut(s, "\n")
	return strings.TrimSpace(line)
}

// localLlamaLabel names this machine's llama.cpp build without
// downloading one ("" if there's none yet).
func localLlamaLabel() string {
	in, err := llamaInstall(context.Background(), false)
	if err != nil {
		return ""
	}
	return in.Label()
}
