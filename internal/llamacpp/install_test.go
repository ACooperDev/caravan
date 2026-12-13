package llamacpp

import (
	"archive/tar"
	"compress/gzip"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/ACooperDev/caravan/internal/hw"
)

func TestParseCUDA(t *testing.T) {
	for in, want := range map[string]CUDA{
		"| NVIDIA-SMI 615.78.08   KMD Version: 615.78.08   CUDA UMD Version: 13.4 |": {13, 4},
		"| NVIDIA-SMI 550.54   Driver Version: 550.54   CUDA Version: 12.4 |":        {12, 4},
		"no GPU": {},
	} {
		if got := parseCUDA(in); got != want {
			t.Errorf("parseCUDA(%q) = %v, want %v", in, got, want)
		}
	}
}

func TestChoose(t *testing.T) {
	nvidia := hw.Info{GPUs: []hw.GPU{{Backend: "cuda"}}}
	amd := hw.Info{GPUs: []hw.GPU{{Backend: "vulkan"}}}
	apple := hw.Info{GPUs: []hw.GPU{{Backend: "metal"}}}
	for _, c := range []struct {
		goos, arch string
		info       hw.Info
		cuda       CUDA
		want       string
	}{
		{"linux", "amd64", nvidia, CUDA{13, 5}, "linux-cuda13"},
		{"linux", "amd64", nvidia, CUDA{13, 6}, "linux-cuda13"},
		// A 13.4 driver can't run the 13.5 build's PTX (seen on a Windows member).
		{"linux", "amd64", nvidia, CUDA{13, 4}, "linux-cuda12"},
		{"linux", "amd64", nvidia, CUDA{12, 8}, "linux-cuda12"},
		{"linux", "amd64", nvidia, CUDA{12, 4}, "linux-vulkan"}, // too old for the 12.8 build
		{"linux", "amd64", amd, CUDA{}, "linux-vulkan"},
		{"linux", "amd64", hw.Info{}, CUDA{}, "linux-cpu"},
		{"windows", "amd64", nvidia, CUDA{13, 5}, "windows-cuda13"},
		{"windows", "amd64", nvidia, CUDA{13, 4}, "windows-cuda12"},
		{"windows", "amd64", nvidia, CUDA{12, 4}, "windows-cuda12"},
		{"windows", "amd64", amd, CUDA{}, "windows-vulkan"},
		{"darwin", "arm64", apple, CUDA{}, "macos-arm64"},
	} {
		b, err := Choose(c.goos, c.arch, c.info, c.cuda)
		if err != nil || b.Variant != c.want {
			t.Errorf("%s/%s CUDA %v: got %q, %v; want %q", c.goos, c.arch, c.cuda, b.Variant, err, c.want)
		}
		for _, a := range b.Assets {
			if len(a.SHA256) != 64 || a.Size == 0 {
				t.Errorf("%s: asset %s has no checksum or size", b.Variant, a.Name)
			}
		}
	}
	if _, err := Choose("darwin", "amd64", hw.Info{}, CUDA{}); err == nil {
		t.Error("Intel Macs have no build")
	}
}

// tarGz writes a .tar.gz with the given entries.
func tarGz(t *testing.T, path string, entries []tar.Header, content string) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	gz := gzip.NewWriter(f)
	tw := tar.NewWriter(gz)
	for _, h := range entries {
		if h.Typeflag == tar.TypeReg {
			h.Size = int64(len(content))
		}
		if err := tw.WriteHeader(&h); err != nil {
			t.Fatal(err)
		}
		if h.Typeflag == tar.TypeReg {
			tw.Write([]byte(content))
		}
	}
	tw.Close()
	gz.Close()
	f.Close()
}

func TestExtractAndLocate(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("symlinks")
	}
	dir := t.TempDir()
	archive := filepath.Join(dir, "build.tar.gz")
	tarGz(t, archive, []tar.Header{
		{Name: "llama-b1/", Typeflag: tar.TypeDir, Mode: 0o755},
		{Name: "llama-b1/llama-server", Typeflag: tar.TypeReg, Mode: 0o755},
		{Name: "llama-b1/ggml-rpc-server", Typeflag: tar.TypeReg, Mode: 0o755},
		{Name: "llama-b1/libggml.1.so", Typeflag: tar.TypeReg, Mode: 0o644},
		{Name: "llama-b1/libggml.so", Typeflag: tar.TypeSymlink, Linkname: "libggml.1.so"},
	}, "x")
	dest := filepath.Join(dir, "out")
	if err := extract(archive, dest); err != nil {
		t.Fatal(err)
	}
	in, err := locate(dest)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(in.Dir, "llama-b1") || len(in.LibDirs) != 1 {
		t.Errorf("locate = %+v", in)
	}
	if target, err := os.Readlink(filepath.Join(in.Dir, "libggml.so")); err != nil || target != "libggml.1.so" {
		t.Errorf("symlink: %q %v", target, err)
	}
	if !strings.Contains(strings.Join(in.Env(), "\n"), in.LibDirs[0]) {
		t.Error("library folder missing from the environment")
	}
}

func TestExtractRejectsEscapes(t *testing.T) {
	dir := t.TempDir()
	for name, entry := range map[string]tar.Header{
		"path":    {Name: "../evil", Typeflag: tar.TypeReg, Mode: 0o644},
		"symlink": {Name: "lib.so", Typeflag: tar.TypeSymlink, Linkname: "../../etc/passwd"},
	} {
		archive := filepath.Join(dir, name+".tar.gz")
		tarGz(t, archive, []tar.Header{entry}, "x")
		if err := extract(archive, filepath.Join(dir, name)); err == nil {
			t.Errorf("%s escape was allowed", name)
		}
	}
	if _, err := os.Stat(filepath.Join(dir, "evil")); err == nil {
		t.Error("file written outside the folder")
	}
}

func TestMatches(t *testing.T) {
	if !Matches("version: 1.1.1-dev (build 13017, commit f5e106b4e)\nbuilt with clang") || Matches("version: 12000 (abcdef0)") {
		t.Error("version matching")
	}
}

func TestLabel(t *testing.T) {
	for _, c := range []struct {
		in   Install
		want string
	}{
		{Install{Variant: "windows-cuda13"}, "cuda13"},
		{Install{Variant: "linux-cuda12"}, "cuda12"},
		{Install{Variant: "linux-vulkan"}, "vulkan"},
		{Install{Variant: "macos-arm64"}, "metal"},
		{Install{Own: true}, "own build"},
		{Install{}, ""},
	} {
		if got := c.in.Label(); got != c.want {
			t.Errorf("%+v: got %q, want %q", c.in, got, c.want)
		}
	}
}

func TestBuildOfAndMismatch(t *testing.T) {
	old := "version: 1.1.0-dev (build 12774, commit 171527522)\r"
	older := "version: 12774 (1715275)\nbuilt with clang"
	now := "version: 1.1.1-dev (build 13017, commit " + Commit + "4e)"
	for out, want := range map[string]string{old: "b12774", older: "b12774", now: "b13017", "garbage": ""} {
		if got := BuildOf(out); got != want {
			t.Errorf("BuildOf(%q) = %q, want %q", out, got, want)
		}
	}
	if !Mismatch(old) || Mismatch(now) || Mismatch("") {
		t.Error("Mismatch: old should mismatch; current and none shouldn't")
	}
}

// A GPU whose driver isn't working (e.g. updated, not yet restarted) gets
// no build, rather than the CPU one.
func TestChooseGPUProblem(t *testing.T) {
	info := hw.Info{GPUProblem: "restart this computer"}
	if _, err := Choose("linux", "amd64", info, CUDA{}); err == nil || !strings.Contains(err.Error(), "restart") {
		t.Errorf("Choose = %v, want the GPU problem", err)
	}
	if b, err := Choose("linux", "amd64", hw.Info{}, CUDA{}); err != nil || b.Variant != "linux-cpu" {
		t.Errorf("no GPU: %v %v, want linux-cpu", b.Variant, err)
	}
}
