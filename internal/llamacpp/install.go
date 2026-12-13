package llamacpp

import (
	"archive/tar"
	"archive/zip"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/ACooperDev/caravan/internal/hw"
)

// Commit is the pinned release's git commit; builds report it in --version.
const Commit = "f5e106b"

// Asset is a release file with its expected size and SHA-256.
type Asset struct {
	Name   string
	Size   int64
	SHA256 string
}

// Build is a set of release files that together make a working llama.cpp
// for one kind of machine.
type Build struct {
	Variant string // e.g. "linux-cuda13"; also the install folder's name
	Assets  []Asset
}

// The b13017 release files Caravan uses (from the GitHub release API).
var (
	macARM        = Asset{"llama-b13017-bin-macos-arm64.tar.gz", 17088446, "2d1baa64fbb7a51bbe026e89fc1e144821d4d3eba0bf0d39e5ef400b60ed9758"}
	linuxCUDA13   = Asset{"llama-b13017-bin-ubuntu-cuda-13.5-x64.tar.gz", 233873272, "982f7e53b6c95183b76bd3cb59430844b1f2540aca3f8b3f0697df27a190fd65"}
	linuxCUDA13rt = Asset{"cudart-llama-b13017-bin-ubuntu-cuda-13.5-x64.tar.gz", 444080186, "14d358b300184580bf6b0ddeacdcc3358c29c62d1aad9912e348d410d439627c"}
	linuxCUDA12   = Asset{"llama-b13017-bin-ubuntu-cuda-12.8-x64.tar.gz", 229945002, "c321931ea8c9358e62d7f1680e900803c72370b9fc194bb61d879497825793e7"}
	linuxCUDA12rt = Asset{"cudart-llama-b13017-bin-ubuntu-cuda-12.8-x64.tar.gz", 594379595, "92fc1b623bfccbafd360ef5e445d67079741aada3c5539c3594192fa929715e9"}
	linuxVulkan   = Asset{"llama-b13017-bin-ubuntu-vulkan-x64.tar.gz", 36588173, "e7d2f661681f629d55f9fbc4953cab5ca1382eaf8d787a6af858667ad00a87f9"}
	linuxCPU      = Asset{"llama-b13017-bin-ubuntu-x64.tar.gz", 23808951, "1c2206d316a8e4f96f9ec3dd13d58fab5546b32459174c76ebefb4caced50c18"}
	winCUDA13     = Asset{"llama-b13017-bin-win-cuda-13.5-x64.zip", 234978092, "be97bc58273c09b190b13a1c2382a817c7f163b200667dd7abb41bbc79017695"}
	winCUDA13rt   = Asset{"cudart-llama-bin-win-cuda-13.5-x64.zip", 426314199, "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba"}
	winCUDA12     = Asset{"llama-b13017-bin-win-cuda-12.4-x64.zip", 375832838, "93da03abc30e8d10dc3b55d1a24872bd78d7d05e0d18f6a2fd67f8a66c014f9f"}
	winCUDA12rt   = Asset{"cudart-llama-bin-win-cuda-12.4-x64.zip", 391443627, "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6"}
	winVulkan     = Asset{"llama-b13017-bin-win-vulkan-x64.zip", 38677207, "e2886d5e97880ee9e1c628bf28d70978489197d1429dcc9894866adf3d2f690f"}
	winCPU        = Asset{"llama-b13017-bin-win-cpu-x64.zip", 25629396, "ba287b7b7cbe2bc1e065c7ad5c92f66fc86316ae53ea6d1e543796534dbdc746"}
)

// CUDA is a CUDA version, as the NVIDIA driver reports the newest it
// supports (e.g. 13.4).
type CUDA struct{ Major, Minor int }

// AtLeast reports whether c is at least major.minor.
func (c CUDA) AtLeast(major, minor int) bool {
	return c.Major > major || (c.Major == major && c.Minor >= minor)
}

// Choose picks the build for this machine. cuda is the CUDA version the
// NVIDIA driver supports (zero if none).
//
// A CUDA build needs a driver at least as new as the CUDA it was built
// with, to the minor version: the builds ship GPU code as PTX, which the
// driver compiles when it's first used, and a 13.4 driver can't compile
// 13.5 PTX ("the provided PTX was compiled with an unsupported toolchain").
// Older builds run on newer drivers, so CUDA 12 is the fallback.
func Choose(goos, goarch string, info hw.Info, cuda CUDA) (Build, error) {
	if len(info.GPUs) == 0 && info.GPUProblem != "" {
		// Not the CPU build: the GPU is there, its driver just isn't working.
		return Build{}, errors.New(info.GPUProblem)
	}
	backend := ""
	for _, g := range info.GPUs {
		if backend == "" || g.Backend == "cuda" {
			backend = g.Backend
		}
	}
	switch {
	case goos == "darwin" && goarch == "arm64":
		return Build{"macos-arm64", []Asset{macARM}}, nil
	case goos == "linux" && goarch == "amd64":
		switch {
		case backend == "cuda" && cuda.AtLeast(13, 5):
			return Build{"linux-cuda13", []Asset{linuxCUDA13, linuxCUDA13rt}}, nil
		case backend == "cuda" && cuda.AtLeast(12, 8):
			return Build{"linux-cuda12", []Asset{linuxCUDA12, linuxCUDA12rt}}, nil
		case backend != "":
			return Build{"linux-vulkan", []Asset{linuxVulkan}}, nil
		}
		return Build{"linux-cpu", []Asset{linuxCPU}}, nil
	case goos == "windows" && goarch == "amd64":
		switch {
		case backend == "cuda" && cuda.AtLeast(13, 5):
			return Build{"windows-cuda13", []Asset{winCUDA13, winCUDA13rt}}, nil
		case backend == "cuda" && cuda.AtLeast(12, 4):
			return Build{"windows-cuda12", []Asset{winCUDA12, winCUDA12rt}}, nil
		case backend != "":
			return Build{"windows-vulkan", []Asset{winVulkan}}, nil
		}
		return Build{"windows-cpu", []Asset{winCPU}}, nil
	}
	return Build{}, fmt.Errorf("no llama.cpp %s build for %s/%s", Version, goos, goarch)
}

var cudaRe = regexp.MustCompile(`CUDA (?:UMD )?Version:?\s*(\d+)\.(\d+)`)

// DriverCUDA asks nvidia-smi which CUDA version the driver supports.
func DriverCUDA() CUDA {
	path, err := exec.LookPath("nvidia-smi")
	if err != nil {
		return CUDA{}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, path).Output()
	if err != nil {
		return CUDA{}
	}
	return parseCUDA(string(out))
}

func parseCUDA(s string) CUDA {
	m := cudaRe.FindStringSubmatch(s)
	if m == nil {
		return CUDA{}
	}
	major, _ := strconv.Atoi(m[1])
	minor, _ := strconv.Atoi(m[2])
	return CUDA{major, minor}
}

// Install is an installed llama.cpp.
type Install struct {
	Dir     string   // where the binaries are
	LibDirs []string // folders with shared libraries, for the loader path
	Own     bool     // the user's own build, set with "caravan llama use"
	Variant string   // the downloaded build, e.g. "linux-cuda13" ("" for the user's own)
}

// Label names the build briefly, for the leader's displays: "cuda13",
// "cuda12", "vulkan", "cpu", "metal", or "own build".
func (in Install) Label() string {
	switch {
	case in.Own:
		return "own build"
	case strings.HasPrefix(in.Variant, "macos-"):
		return "metal"
	}
	if _, kind, ok := strings.Cut(in.Variant, "-"); ok {
		return kind
	}
	return in.Variant
}

// Exe returns the path of a binary, e.g. "llama-server".
func (in Install) Exe(name string) string {
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	return filepath.Join(in.Dir, name)
}

// Env returns the environment for running its binaries: the library
// folders added to the loader's search path.
func (in Install) Env() []string {
	env := os.Environ()
	if len(in.LibDirs) == 0 {
		return env
	}
	key := map[string]string{"linux": "LD_LIBRARY_PATH", "darwin": "DYLD_LIBRARY_PATH", "windows": "PATH"}[runtime.GOOS]
	if key == "" {
		return env
	}
	val := strings.Join(in.LibDirs, string(os.PathListSeparator))
	for i, e := range env {
		if k, old, ok := strings.Cut(e, "="); ok && strings.EqualFold(k, key) {
			env[i] = k + "=" + val + string(os.PathListSeparator) + old
			return env
		}
	}
	return append(env, key+"="+val)
}

// Root is where Caravan keeps downloaded builds.
func Root() (string, error) {
	base, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(base, "caravan", "llama.cpp"), nil
}

// Find returns the build already installed for b, if any.
func Find(b Build) (Install, bool) {
	root, err := Root()
	if err != nil {
		return Install{}, false
	}
	dir := filepath.Join(root, Version+"-"+b.Variant)
	if _, err := os.Stat(filepath.Join(dir, ".complete")); err != nil {
		return Install{}, false
	}
	in, err := locate(dir)
	in.Variant = b.Variant
	return in, err == nil
}

// Download fetches, checks and unpacks b. progress is called with the
// bytes done and the total.
func Download(ctx context.Context, b Build, progress func(done, total int64)) (Install, error) {
	root, err := Root()
	if err != nil {
		return Install{}, err
	}
	if err := os.MkdirAll(root, 0o755); err != nil {
		return Install{}, err
	}
	final := filepath.Join(root, Version+"-"+b.Variant)
	tmp, err := os.MkdirTemp(root, ".download-")
	if err != nil {
		return Install{}, err
	}
	defer os.RemoveAll(tmp)

	var total, done int64
	for _, a := range b.Assets {
		total += a.Size
	}
	for _, a := range b.Assets {
		file := filepath.Join(tmp, a.Name)
		err := fetch(ctx, "https://github.com/ggml-org/llama.cpp/releases/download/"+Version+"/"+a.Name, file, a, func(n int64) {
			if progress != nil {
				progress(done+n, total)
			}
		})
		if err != nil {
			return Install{}, fmt.Errorf("%s: %w", a.Name, err)
		}
		done += a.Size
		if err := extract(file, filepath.Join(tmp, "build")); err != nil {
			return Install{}, fmt.Errorf("unpacking %s: %w", a.Name, err)
		}
		os.Remove(file)
	}
	if _, err := locate(filepath.Join(tmp, "build")); err != nil {
		return Install{}, err
	}
	os.RemoveAll(final)
	if err := os.Rename(filepath.Join(tmp, "build"), final); err != nil {
		return Install{}, err
	}
	if err := os.WriteFile(filepath.Join(final, ".complete"), []byte(Version+"\n"), 0o644); err != nil {
		return Install{}, err
	}
	in, err := locate(final)
	in.Variant = b.Variant
	return in, err
}

// fetch downloads url to path, checking size and SHA-256.
func fetch(ctx context.Context, url, path string, a Asset, progress func(int64)) error {
	req, err := http.NewRequestWithContext(ctx, "GET", url, nil)
	if err != nil {
		return err
	}
	req.Header.Set("User-Agent", "caravan")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("download failed: %s", resp.Status)
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	h := sha256.New()
	var n int64
	buf := make([]byte, 1<<20)
	body := io.LimitReader(resp.Body, a.Size+1)
	for {
		k, rerr := body.Read(buf)
		if k > 0 {
			if _, err := f.Write(buf[:k]); err != nil {
				return err
			}
			h.Write(buf[:k])
			n += int64(k)
			progress(n)
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			return rerr
		}
	}
	if n != a.Size {
		return fmt.Errorf("got %d bytes, expected %d", n, a.Size)
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != a.SHA256 {
		return fmt.Errorf("checksum mismatch (got %s); the download may be corrupt or tampered with", got)
	}
	return f.Close()
}

// extract unpacks a .tar.gz or .zip into dest, refusing paths that would
// land outside it.
func extract(archive, dest string) error {
	if err := os.MkdirAll(dest, 0o755); err != nil {
		return err
	}
	if strings.HasSuffix(archive, ".zip") {
		return extractZip(archive, dest)
	}
	return extractTarGz(archive, dest)
}

func safeJoin(dest, name string) (string, error) {
	p := filepath.Join(dest, filepath.FromSlash(name))
	if p != dest && !strings.HasPrefix(p, dest+string(os.PathSeparator)) {
		return "", fmt.Errorf("archive entry %q points outside the folder", name)
	}
	return p, nil
}

func extractTarGz(archive, dest string) error {
	f, err := os.Open(archive)
	if err != nil {
		return err
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return err
	}
	tr := tar.NewReader(gz)
	for {
		h, err := tr.Next()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		p, err := safeJoin(dest, h.Name)
		if err != nil {
			return err
		}
		switch h.Typeflag {
		case tar.TypeDir:
			if err := os.MkdirAll(p, 0o755); err != nil {
				return err
			}
		case tar.TypeReg:
			if err := writeFile(p, tr, fs.FileMode(h.Mode)&0o755|0o644); err != nil {
				return err
			}
		case tar.TypeSymlink:
			// Shared-library aliases, e.g. libggml.dylib -> libggml.1.dylib.
			// Only allow links to files in the same folder.
			if strings.Contains(h.Linkname, "/") || strings.Contains(h.Linkname, `\`) {
				return fmt.Errorf("archive link %q -> %q leaves its folder", h.Name, h.Linkname)
			}
			if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
				return err
			}
			os.Remove(p)
			if err := os.Symlink(h.Linkname, p); err != nil {
				return err
			}
		}
	}
}

func extractZip(archive, dest string) error {
	zr, err := zip.OpenReader(archive)
	if err != nil {
		return err
	}
	defer zr.Close()
	for _, zf := range zr.File {
		p, err := safeJoin(dest, zf.Name)
		if err != nil {
			return err
		}
		if zf.FileInfo().IsDir() {
			if err := os.MkdirAll(p, 0o755); err != nil {
				return err
			}
			continue
		}
		rc, err := zf.Open()
		if err != nil {
			return err
		}
		err = writeFile(p, rc, 0o755)
		rc.Close()
		if err != nil {
			return err
		}
	}
	return nil
}

func writeFile(p string, r io.Reader, mode fs.FileMode) error {
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return err
	}
	f, err := os.OpenFile(p, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, mode)
	if err != nil {
		return err
	}
	if _, err := io.Copy(f, r); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// binaries every install must have.
var needed = []string{"llama-server", "ggml-rpc-server"}

// locate finds the binaries and library folders under dir.
func locate(dir string) (Install, error) {
	in := Install{}
	libs := map[string]bool{}
	exe := "llama-server"
	if runtime.GOOS == "windows" {
		exe += ".exe"
	}
	filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		name := d.Name()
		if name == exe && in.Dir == "" {
			in.Dir = filepath.Dir(p)
		}
		if strings.Contains(name, ".so") || strings.HasSuffix(name, ".dylib") || strings.HasSuffix(strings.ToLower(name), ".dll") {
			libs[filepath.Dir(p)] = true
		}
		return nil
	})
	if in.Dir == "" {
		return Install{}, errors.New("llama-server not found in the build")
	}
	for _, n := range needed {
		if _, err := os.Stat(in.Exe(n)); err != nil {
			return Install{}, fmt.Errorf("%s not found next to llama-server", n)
		}
	}
	for d := range libs {
		in.LibDirs = append(in.LibDirs, d)
	}
	return in, nil
}

// Use checks a folder holding the user's own llama.cpp build.
func Use(dir string) (Install, error) {
	abs, err := filepath.Abs(dir)
	if err != nil {
		return Install{}, err
	}
	in, err := locate(abs)
	if err != nil {
		return Install{}, err
	}
	in.Own = true
	return in, nil
}

// VersionOf runs llama-server --version and returns its output.
func VersionOf(in Install) (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, in.Exe("llama-server"), "--version")
	cmd.Env = in.Env()
	out, err := cmd.CombinedOutput()
	return strings.TrimSpace(string(out)), err
}

// Matches reports whether version output is from the pinned commit.
func Matches(versionOutput string) bool {
	return strings.Contains(versionOutput, Commit)
}

var (
	buildNumber    = regexp.MustCompile(`\(build (\d+),`)
	oldBuildNumber = regexp.MustCompile(`version: (\d+) \(`)
)

// BuildOf names the release a llama-server --version output comes from,
// e.g. "b12774" ("" if it can't tell). Older builds print
// "version: 12774 (1715275)", newer ones "(build 13017, commit f5e106b4e)".
func BuildOf(versionOutput string) string {
	for _, re := range []*regexp.Regexp{buildNumber, oldBuildNumber} {
		if m := re.FindStringSubmatch(versionOutput); m != nil {
			return "b" + m[1]
		}
	}
	return ""
}

// Mismatch reports whether a member's llama.cpp (its version output) is a
// different release from this machine's pin. A member without llama.cpp
// yet ("") isn't a mismatch: it downloads the right one itself.
func Mismatch(versionOutput string) bool {
	return versionOutput != "" && !Matches(versionOutput)
}
