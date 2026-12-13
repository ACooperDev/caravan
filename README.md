# Caravan

Pool the GPUs of the computers on your network to run local models that are
too big for any one of them, and keep using Ollama the way you do now.

**The full guide is [docs/guide.md](docs/guide.md).** This page is the short
version.

<img src="docs/images/machines.png" width="820" alt="The caravan screen: the leader and two members, each with its GPU, free memory, llama.cpp build, link and ping">

*Why the name: llamas worked in caravans in the Andes, sharing a heavy load.
Caravan shares a model the same way: with llama.cpp, each machine carries
some of its layers.*

---

## What it does

- **The leader** is the computer you work on. It runs Ollama and your AI
  apps, finds your other machines, decides where the model runs, and starts
  everything.
- **Members** are your other computers with a GPU or Apple Silicon. They run
  `caravan join` and lend their memory to the leader. Tested with NVIDIA
  GPUs and Apple Silicon; AMD and Intel GPUs on Windows and Intel GPUs on
  Linux aren't detected yet, and AMD on Linux is untested (see the
  [supported hardware](docs/guide.md#supported-hardware)).
- **Ollama stays your model manager.** Caravan runs the models Ollama already
  downloaded, with your Modelfile settings. Nothing is downloaded twice.
- **Any AI app can use it:** Caravan serves an OpenAI- and
  Anthropic-compatible API at `http://127.0.0.1:8080/v1`, for pi agent,
  Claude Code, OpenCode, Open WebUI, Continue and others.
- **There's a chat page built in:** while a model runs, open
  **http://127.0.0.1:8080** in a browser on the leader.

Under the hood it's llama.cpp's RPC backend: members run `ggml-rpc-server`,
the leader runs `llama-server`, and the model's layers are split across the
machines. Caravan picks the split, downloads the right llama.cpp for each
machine, and keeps them in step.

More: [How it works](docs/guide.md#how-it-works) ·
[Supported hardware](docs/guide.md#supported-hardware)

## What to expect

**Caravan mainly adds memory:** it runs models too big for one GPU. A split
model runs about as fast as one GPU big enough for all of it would, minus a
small delay per extra machine. It doesn't make a model that already fits on
one GPU faster.

Measured: Qwen3.6-35B-A3B (4-bit, 21.7 GB) on a laptop with a 16 GB GPU, and
the same model split with a MacBook Air over gigabit ethernet:

| Setup | Reading the prompt | Generating |
|---|---|---|
| Ollama, laptop alone (a third of the model in RAM) | 435 tok/s | 60 tok/s |
| Caravan, split across both, all on GPUs | 750 tok/s | **80 tok/s** |

Mixture-of-experts models (Qwen 3.6, Qwen 4, gpt-oss…) suit it best.

More: [What to expect](docs/guide.md#what-to-expect) ·
[Making it faster](docs/guide.md#making-it-faster) ·
[Will it fit?](docs/guide.md#will-it-fit-model-size-and-context)

## Quick start

**1. Get Caravan on every machine.** One file per OS, nothing else to
install. Download it from the
[Releases page](https://github.com/ACooperDev/caravan/releases/latest):
`…-linux-amd64.tar.gz`, `…-macos-arm64.tar.gz` or `…-windows-amd64.zip`,
then unpack it. Or build all three with Go:

```bash
git clone https://github.com/ACooperDev/caravan.git && cd caravan
CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -o dist/linux/caravan ./cmd/caravan
GOOS=windows GOARCH=amd64 go build -o dist/windows/caravan.exe ./cmd/caravan
GOOS=darwin  GOARCH=arm64 go build -o dist/macos/caravan ./cmd/caravan
```

Every machine must run the same version.

**2. On each member, run `caravan join`.** The first time, it downloads the
llama.cpp build for its GPU. Allow it through the firewall when asked
(Windows: private networks only). A Linux member's firewall doesn't ask: if
ufw or firewalld is on, open ports 50051 and 50052 to your network
([how](docs/guide.md#2-set-up-each-member)). Caravan isn't signed, so on a Mac,
macOS blocks a downloaded copy the first time: allow it in System Settings →
Privacy & Security → **Open Anyway**, run `xattr -d com.apple.quarantine
./caravan`, or build it yourself on the Mac. On Windows, if "Windows
protected your PC" shows, click **More info** → **Run anyway**.

**3. On the leader, run `caravan`.** Select the members with **space**
(new ones show a 4-digit code to pair with), press **enter**, pick a model,
press **enter** again. Caravan works out where the layers go and starts
everything.

<img src="docs/images/models.png" width="820" alt="The model list: each model's size, where it runs, its context and cache, and the plan for the highlighted model">

**4. Use it:**
- **In a browser:** open **http://127.0.0.1:8080** for the built-in chat.
- **From any AI app:** base URL `http://127.0.0.1:8080/v1`, any API key,
  the model's Ollama name (e.g. `qwen3.6:35b-a3b-coding`). pi agent is set
  up for you; for OpenCode, run `caravan setup opencode` once; for Claude
  Code, run `eval "$(caravan env claude)"` first.
- **In the terminal:** `caravan chat`.

**5. Stop** with Ctrl-C, or `caravan stop` from any terminal.

### What it looks like

`caravan launch` starts a model on the machines you selected:

<img src="docs/images/launch.png" width="720" alt="caravan launch: the layers on each machine, loading, then the API address and each reply's speed">

The built-in web chat at http://127.0.0.1:8080:

<img src="docs/images/web-chat.png" width="720" alt="The web chat answering a coding question">

`caravan chat` in the terminal:

<img src="docs/images/chat.png" width="660" alt="caravan chat answering a question in the terminal">

*The machine names, and the member's RTX 4090, are made up for these pictures. The speeds were measured with the member's real GPU, a 16 GB Quadro RTX 5000.*

Using a direct cable or a switch without a router? See
[Direct cable or switch without a router](docs/guide.md#direct-cable-or-switch-without-a-router).

**Using a Mac as the leader?** Two limits:
- **Some models won't run:** Ollama downloads some models there in Apple's
  MLX format, which Caravan can't run (it reads GGUF only); `caravan
  models` marks them "Ollama only". Pull the GGUF tag of the same model
  instead, usually one ending in `-q4_K_M`.
- **Big models need a bigger leader:** the leader always keeps a model's
  input embeddings in its own memory, even when members hold all the
  layers. A 16 GB Mac has about 7 GB free, so it can't lead a model like
  Qwen 4 (13.4 GB of embeddings). Use your machine with the most memory as
  the leader for big models, and the Mac as a member.

See [Which models work](docs/guide.md#which-models-work).

More: [How To, step by step](docs/guide.md#how-to) ·
[Using Caravan from AI agents](docs/guide.md#using-caravan-from-ai-agents) ·
[Web chat](docs/guide.md#web-chat)

## Command line (CLI)

| Command | Run on | What it does |
|---|---|---|
| `caravan` | Leader | The screen: find members, pair and select them, pick a model, launch it |
| `caravan join` | Member | Make this machine a member and wait for a leader |
| `caravan launch [model]` | Leader | Run a model without the screen, on the machines selected last time. `--on <member>` runs the whole model on that member (Caravan does this by itself when the leader has no usable GPU) |
| `caravan stop` | Leader | Stop the model and everything Caravan started for it, everywhere |
| `caravan chat` | Leader | Chat with the running model in the terminal |
| `caravan tune [model]` | Leader | Find the fastest MTP setting for a model (a few minutes) |
| `caravan scan` | Leader | Find members on the network |
| `caravan models` | Leader | Every model: size, context cost, whether it runs |
| `caravan fit <model>` | Leader | Will it fit, and the largest context |
| `caravan add <file.gguf>` | Leader | Use a model file that isn't in Ollama |
| `caravan variant <model>` | Leader | Save an Ollama variant: another context, or CPU only |
| `caravan forget [member]` | Leader | Forget a paired member |
| `caravan env claude` | Leader | The settings that point Claude Code at Caravan |
| `caravan env openai` | Leader | The settings that point tools with an OpenAI-compatible option at Caravan |
| `caravan setup opencode` | Leader | Add Caravan to OpenCode; then each launch keeps it up to date |
| `caravan join --unpair` | Member | Forget its leader, so another can pair |
| `caravan info` | Any machine | This machine's GPUs and memory |
| `caravan llama` | Any machine | This machine's llama.cpp |
| `caravan version` | Any machine | Caravan's version |

`caravan --port N` (or `caravan launch --port N`) moves the API from port
8080 to N, and remembers it.

More: [every option](docs/guide.md#command-line-cli) ·
[Ports](docs/guide.md#ports)

## Help

- [Troubleshooting](docs/guide.md#troubleshooting) · [FAQ](docs/guide.md#faq)
  · [Security](docs/guide.md#security)
- [Which models work](docs/guide.md#which-models-work)

## License

MIT: see [LICENSE](LICENSE).
