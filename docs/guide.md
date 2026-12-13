# Caravan: user guide

Pool the GPUs of the computers on your network to run local models that are
too big for any one of them, and keep using Ollama the way you do now.

This is the full guide. For a quick start and a summary, see the
[README](../README.md).

*Why the name: llamas worked in caravans in the Andes, sharing a heavy load.
Caravan shares a model the same way: with llama.cpp, each machine carries
some of its layers.*

---

## Contents

- [Overview](#overview)
  - [Supported hardware](#supported-hardware)
- [What to expect](#what-to-expect)
  - [Why MoE models fit best](#why-moe-models-fit-best)
  - [Making it faster](#making-it-faster)
- [What to install where](#what-to-install-where)
  - [Wifi and ethernet on the same network](#wifi-and-ethernet-on-the-same-network)
  - [Direct cable or switch without a router](#direct-cable-or-switch-without-a-router)
  - [Ports](#ports)
- [How it works](#how-it-works)
  - [Placements](#placements)
  - [Will it fit? Model size and context](#will-it-fit-model-size-and-context)
  - [Pairing](#pairing)
- [How To](#how-to)
  - [1. Get Caravan](#1-get-caravan)
  - [2. Set up each member](#2-set-up-each-member)
  - [3. Start the leader](#3-start-the-leader)
  - [4. Connect your AI client](#4-connect-your-ai-client)
  - [Web chat](#web-chat)
  - [5. Stop](#5-stop)
  - [Apps that use Ollama while Caravan runs](#apps-that-use-ollama-while-caravan-runs)
- [Command line (CLI)](#command-line-cli)
- [Model compatibility](#model-compatibility)
  - [Which models work](#which-models-work)
  - [Differences from running in Ollama](#differences-from-running-in-ollama)
- [Using Caravan from AI agents](#using-caravan-from-ai-agents)
  - [pi agent](#pi-agent)
  - [Claude Code](#claude-code)
  - [OpenCode](#opencode)
  - [Other tools](#other-tools)
- [Security](#security)
- [Troubleshooting](#troubleshooting)
- [FAQ](#faq)
- [License](#license)

---

## Overview

- **The leader** is the computer you work on. It runs Ollama and your AI
  client (for example pi agent). It finds the other machines, decides where
  the model runs, and starts everything.
- **Members** are your other computers with a GPU or Apple Silicon. They run
  `caravan join` and lend their memory to the leader.

Under the hood, Caravan uses **llama.cpp's RPC backend**: members run
`ggml-rpc-server` (called `rpc-server` in older llama.cpp builds), and the
leader runs `llama-server`. This splits a model's layers
across the machines and serves an **OpenAI-compatible API** (and an
Anthropic-compatible one for Claude Code), which pi agent, OpenCode, Open
WebUI, Continue and most other AI tools can use.

**There's a chat page built in.** While a model runs, open
**http://127.0.0.1:8080** in a browser on the leader: a full chat window
for the model, with nothing else to install. See [Web chat](#web-chat).

**Ollama stays your model manager.** Keep using it to download models and
write Modelfiles. Caravan reads the files Ollama already downloaded and
carries over your Modelfile settings, so nothing is downloaded twice. Plain
`.gguf` files work too.

```
          ┌─────────────────────────────── leader ──────────────────────────────┐
          │  AI agent (pi, Claude Code, OpenCode…) ──► Caravan API (:8080/v1)   │
          │                                                  │                  │
          │                                                  ▼                  │
          │                          Ollama models ──► llama-server             │
          │                          + Modelfiles      (local GPU)              │
          └───┬─────────────────────────┬─────────────────────────┬─────────────┘
              │ wired LAN               │ wired LAN               │ wired LAN
          ┌───▼── member ───┐       ┌───▼── member ───┐       ┌───▼── member ───┐
          │ ggml-rpc-server │       │ ggml-rpc-server │       │ ggml-rpc-server │
          │ (CUDA)          │       │ (Vulkan)        │       │ (Metal)         │
          └─────────────────┘       └─────────────────┘       └─────────────────┘
```

### Supported hardware

| Platform | Leader | Member | GPU backend |
|---|---|---|---|
| Linux | ✅ | ✅ | NVIDIA (CUDA), AMD (Vulkan; ROCm with your own llama.cpp build), Intel (Vulkan, not detected yet) |
| Windows 10/11 | ✅ | ✅ | NVIDIA (CUDA); AMD and Intel (Vulkan) not detected yet |
| macOS (Apple Silicon) | ✅ (with [two limits](#what-to-install-where)) | ✅ | Metal |
| No GPU | ✅ | ✅ | CPU only: slow, mainly adds RAM. A leader without a GPU puts the model on members |

Tested: Linux and Windows with NVIDIA, and macOS, each as leader and as
member. **Not tested:** AMD on Linux (detection is written, but none of the
test machines has an AMD GPU). **Not built yet:** AMD and Intel GPUs on
Windows and Intel GPUs on Linux, for the same reason: with nothing to try
it on, it's on hold. Until then such a machine counts as having no GPU,
so Caravan uses only its CPU and RAM (on Windows, `caravan info` says
so).

---

## What to expect

**Caravan mainly adds memory.** A request passes through the machines **one
at a time**: the first machine runs its layers, hands off to the next, and so
on. A split model generates about as fast as one GPU that had enough memory
for all of it, minus a fixed delay for each extra machine. Speculative
decoding (see [Making it faster](#making-it-faster)) wins most of that delay
back.

| You want to… | Does Caravan help? |
|---|---|
| Run a model too big for one GPU | **Yes.** That's the main point. |
| Run a model that only fits one machine with part of it in system RAM | **Usually.** Putting all of it on GPUs across machines can beat the RAM. |
| Make a model that already fits on one GPU run faster | **No.** Splitting it makes it slightly slower. |
| Run a model on a machine with a faster GPU | **Yes.** You can put the whole model on that member (`--on`, or **o** in the model list). |
| Run several models at once (agent, subagent, embeddings) | **No.** Caravan runs one model at a time. Run a small second model (embeddings, autocomplete) in Ollama alongside it: see [Apps that use Ollama while Caravan runs](#apps-that-use-ollama-while-caravan-runs). |

### Why MoE models fit best

Speed depends on how many bytes the GPUs read for each token.

- A **dense** model reads *all* of its weights for every token.
- A **mixture-of-experts (MoE)** model reads only the few experts it picks for
  that token. It still needs memory for all of them.

So MoE needs lots of memory but little reading per token, which is exactly
what a cluster provides. Dense models need both, and a cluster only adds
memory.

**Measured:** Qwen3.6-35B-A3B (MoE, 3B active, 4-bit, 21.7 GB). Leader:
laptop with a 16 GB Quadro RTX 5000. Member: MacBook Air M5 (16 GB). Linked
by gigabit ethernet.

| Setup | Prompt processing | Generation | Code edits |
|---|---|---|---|
| Ollama, leader alone (a third of the model in RAM) | 435 tok/s | 60 tok/s | — |
| llama.cpp, leader alone (experts partly in RAM) | 520 tok/s | 69 tok/s | 87 tok/s |
| llama.cpp, split across both, all on GPUs | 750 tok/s | **80 tok/s** | **100 tok/s** |

The llama.cpp rows use the model's built-in MTP head with 4 draft tokens.
Without speculation, the split generates at 37 tok/s: the extra machine
adds ~9 ms per token, including the Mac's slower GPU.

Rough estimates for bigger 4-bit models on enough 16 GB GPUs (~450 GB/s
each) to hold them, over gigabit ethernet, without speculation:

| Model | Type | Size | Read per token | Speed |
|---|---|---|---|---|
| ~70B | dense | ~40 GB | ~40 GB | ~5–8 tok/s |
| ~120B | dense | ~70 GB | ~70 GB | ~3–5 tok/s |
| ~120B, ~5B active | MoE | ~65 GB | ~3 GB | ~20–30 tok/s |
| ~235B, ~22B active | MoE | ~130 GB | ~12 GB | ~10–15 tok/s |

**Long prompts:** processing a prompt sends roughly 8–16 KB per token across
each hop. A 30,000-token agent prompt takes a few extra seconds on gigabit.
Later turns of the same conversation reuse earlier work and are much faster.

**Use the fewest machines that fit the model.** Each extra machine adds delay
and one more thing that can fail. Caravan picks the smallest set for you.

### Making it faster

| Fix | Helps | Doesn't help |
|---|---|---|
| **Faster links:** 2.5/5/10 GbE adapters, or Thunderbolt networking | Long prompts, load times, delay per hop | The dense-model speed limit |
| **MTP speculation:** models with a built-in multi-token-prediction (MTP) head guess the next few tokens, and the model checks them all in one pass | Generation, for models that guess well, most of all on code edits: qwen3.6 alone 38 → 73 tok/s on code edits; split with the Mac 37 → 80. The output is the same as without it | Prompt processing; models that guess poorly; often explanations on a split (qwen3.6 with the Dell: 41 → 29 tok/s with 4 draft tokens, though code edits went 36 → 45). It depends on the model, the machines and the work, so Caravan can tune it per model |
| **Draft-model speculation:** the same idea, using a separate small draft model that Ollama ships with some models | Generation speed, often 1.5–3× for code | Prompt processing; drafts that share the main model's context are slow when split (see below) |
| **N-gram speculation:** guesses upcoming tokens from text already in the conversation | Code edits on models without MTP. With MTP it made things slower in our tests, so Caravan leaves it off | Free-form writing |
| **Smaller quantization** (e.g. 4-bit instead of 8-bit) | Speed, in proportion to size | Quality drops slightly |
| **GPU + RAM:** MoE experts in system RAM, the rest on GPUs | Fits much bigger MoE models | Speed: RAM is slower than VRAM |
| **Fewer, bigger machines** (bigger GPU, eGPU, unified-memory computer) | Removes network hops entirely | Costs money |

**Which speculation Caravan uses** (automatic; speculation only changes
speed, never the output):

1. **The model has an MTP head** (built into its weights, like Qwen 3.5/3.6,
   3.8 and 4): MTP, with as many draft tokens as the model's
   `draft_num_predict` says (from its Modelfile, or what `ollama pull` set;
   0 turns MTP off). A model that sets none gets 2.

   **The best number differs a lot by model and machines**, and the
   pulled value is often not it. On the test machines, qwen3.6 was fastest
   with 4 (Ollama sets 2); Qwen 4 with 2 on one machine (48 against 30
   tok/s with MTP off, on code edits) but with MTP off when split across
   machines (33 against 19 tok/s with its 4). A model that guesses well
   gains a lot; one that guesses poorly loses, most of all when split,
   where every pass is a network round trip.

   **Caravan can find the best number for you,** two ways:
   - **Right away: `caravan tune <model>`.** It launches the model four
     times, with MTP off and with 1, 2 and 4 draft tokens, runs the same
     short test each time (explaining code, and a code edit; thinking off),
     shows the speeds and keeps the fastest. It takes a few minutes, mostly
     loading the model. It tunes for the machines you have selected, so run
     it again after changing them.
   - **Over your normal use:** press **s** on a model in
   the model list to have it tuned. Over the next few launches Caravan
   tries 2 draft tokens, then MTP off, then 4 (if 2 beat off) or 1 (if it
   didn't), timing a few replies each time, and keeps the fastest (a draft
   count has to be at least 5% faster than off). It tunes one machine and
   a split separately. Each launch says what it's trying, and the **MTP**
   column shows the count in use: the model's own (`4`, `off`), `auto`
   while tuning, then what it found (`auto: 2`, `auto: off`). Press **s**
   again to go back to the model's own setting.

   `caravan tune` compares settings on identical work, so it's the fairer
   test; tuning over normal use measures your real work instead (a session
   of code edits favours MTP more than chatting does). Both save to the
   same place, and `caravan tune` turns tuning on for the model.

   **A model's variants share its tuning** (for example `qwen4:35b-a3b` and
   a 128k version of it), because they use the same weights file. Tune any
   one of them, or turn tuning off with **s**, and it applies to all.
2. **Ollama ships a separate draft model** with it: Caravan reads the draft
   file to see what kind it is.
   - **An independent draft** (its own context, such as a DFlash draft): used,
     on the leader's GPU. *Not tested yet: none of the models we use ships
     one.*
   - **A draft that shares the main model's context** (Gemma 4's
     "assistant" models): used only when the whole model is on one machine.
     Split across machines, it reads the remote context for every draft
     token: Gemma 4 31B ran at 1 tok/s with it and 13.8 tok/s without.
     On one machine it helps: Gemma 4 31B on a 16 GB GPU, with a third of
     its layers on the CPU, ran at 8 tok/s with it and 4 without. Splitting
     it across two GPUs without the draft (13.8) was still faster.
3. **Neither:** no speculation. N-gram guessing stays off (slower in our
   tests).

When Caravan leaves a draft out, it says so at launch. For a single launch,
`caravan launch --no-draft` turns speculation off and `--draft N` uses N
MTP draft tokens.

**Thunderbolt networking** is the cheapest fast link. A Thunderbolt cable
between two machines carries network traffic at roughly 10–20 Gbps. It's
point to point, so each member connects straight to the leader. It works
well on Linux and macOS; test it first on Windows.

**Not supported: tensor parallelism**, where every GPU works on every layer at
the same time. It's the only way to make a single dense request faster by
adding machines, but it needs RDMA-class links, and llama.cpp RPC can't do it.

---

## What to install where

Members need **no Ollama and no models**. When a model launches, each member
receives its share over the network and caches it, so later loads are fast.

| Software | Leader | Members | Notes |
|---|---|---|---|
| **Caravan** | ✅ | ✅ | One file per OS, nothing else to install |
| **Ollama** and your models | ✅ | — | Optional if you use plain `.gguf` files |
| **Your AI client** (pi, Open WebUI, …) | ✅ | — | Talks to Caravan's API on the leader |
| **llama.cpp** | ✅ | ✅ | Caravan downloads the right build. **Every machine must run the same version** |
| **GPU driver** | ✅ | ✅ | Recent enough for the llama.cpp build (built into macOS) |
| **Go** | — | — | Only to build Caravan from source |

> **Using a Mac as the leader? Two limits to know:**
> 1. **Some models won't run.** Ollama downloads some models on a Mac in
>    Apple's MLX format (for example `qwen4:35b-a3b`), which Caravan can't
>    run: it reads GGUF files only. Others, like `gemma4:12b`, are GGUF and
>    work. `caravan models` marks the MLX ones "Ollama only". For Caravan,
>    pull a GGUF tag of the same model, usually one ending in `-q4_K_M`.
> 2. **The leader's own memory limits which models it can lead.** The
>    leader always keeps a model's input embeddings in its own memory, even
>    when members hold all the layers (`--on`). On a Mac that memory is
>    shared with the GPU and usually small: a 16 GB Mac has about 7 GB
>    free. So a model with big embeddings can't run with that Mac as the
>    leader, however many members help: **Qwen 4's are 13.4 GB.** Use the
>    machine with the most memory as the leader for big models, and the
>    Mac as a member.
>
> On a Linux or Windows leader, Ollama downloads GGUF, so most models work.

> **Linux with NVIDIA:** Caravan downloads llama.cpp's prebuilt Linux CUDA
> build. It's built on Ubuntu and also works on Arch (tested on Omarchy),
> as fast as a build from source. On older GPUs (before RTX 30) the first
> launch takes about a minute longer while the GPU code compiles; it's
> cached after that. If the build doesn't run on your distribution, build
> llama.cpp from source (cmake, gcc, git and the CUDA toolkit; add
> `-DGGML_RPC=ON`) and run `caravan llama use <folder>`.

**Network:**
- Wired ethernet: through your router or a switch, or a cable straight
  between two machines. Gigabit works; faster helps. Wifi works but is
  noticeably slower. A machine on both can end up using wifi: see
  [Wifi and ethernet on the same network](#wifi-and-ethernet-on-the-same-network).
- A laptop without an ethernet port needs a USB-C ethernet adapter.
- Keep members plugged in, with sleep turned off, while they're in use.
- **Every machine needs an address on the same network**, e.g.
  192.168.1.x. On a home network your router gives them out, so there's
  nothing to do. On a direct cable, or a switch with no router, see
  below.

### Wifi and ethernet on the same network

A computer that's on the same network twice, by cable and by wifi, sends
that network's traffic through **one** of them, and its operating system
chooses which. It can choose wifi even with the cable plugged in. Caravan
can't change that, and a model split over wifi is noticeably slower.

**How to tell:** look at the **Ping** column in `caravan` or `caravan scan`.
Wired is usually under 1 ms; several ms means wifi. (On the test Mac: 6 ms
over wifi, 0.7 ms over the cable.) The **Link** column can still say
ethernet, because it shows the *member's* connection, not the leader's.
`caravan launch` warns about each member in the plan that's on wifi, that
this PC reaches over its wifi, or whose ping is 2 ms or more.

**The quick fix:** turn wifi off on that computer while you use Caravan. To
keep wifi on, put ethernet first. Do this on the leader, and on any member
that uses both:

- **macOS:** it uses the first connection in its list. System Settings →
  Network → the **⋯** menu → **Set Service Order**, and drag the ethernet
  adapter above Wi-Fi. To check, run `route -n get <the other machine's
  address>`: `interface` should be the ethernet adapter.
- **Windows:** it uses the connection with the lowest metric, usually
  ethernet. If it picks wifi, open PowerShell as administrator and run
  `Set-NetIPInterface -InterfaceAlias "Ethernet" -InterfaceMetric 5`
  (`Get-NetIPInterface` lists the names and metrics). To check, run
  `Find-NetRoute -RemoteIPAddress <the other machine's address>`.
- **Linux:** NetworkManager already prefers ethernet, so there's usually
  nothing to do. To check, run `ip route get <the other machine's
  address>`: `dev` should be the ethernet port.

Then press **r** in `caravan` to look again.

### Direct cable or switch without a router

Without a router nothing hands out addresses. **Windows and macOS make up
their own** (169.254.x.x), and Caravan finds members on those: a member
that hears the leader's broadcast also announces itself over mDNS (the way
printers and AirPlay devices are found), which gets through the leader's
firewall even when the direct reply doesn't. **Linux makes none up**:
Caravan notices a cable with no address and shows the command that fixes
it, on the leader (`caravan`, `caravan scan`) and on a member (`caravan
join`):

```
nmcli connection add type ethernet ifname enp3s0 con-name caravan-enp3s0 ipv4.method link-local ipv6.method link-local
nmcli connection up caravan-enp3s0
```

*Tested on a real direct cable (Linux leader, Mac member), with Mac and
Windows leaders finding each other by announcement alone, and on a normal
network with the leader's firewall dropping the replies.*

This only works if the cable's port on each machine is set to get its
address automatically (DHCP), which is the usual setting. A port that kept
a fixed address from an earlier setup won't make one up: on macOS check
System Settings → Network → the adapter → Details… → TCP/IP ("Using
DHCP"); on Linux, `nmcli -g ipv4.method connection show "<name>"` says
`manual` for a fixed address.

**Or give each machine a fixed address,** which always works. Pick a
network that isn't your home one, e.g. 192.168.50.x, and give each machine
its own number on it, with mask 255.255.255.0 (`/24`) and no gateway:

| Machine | Address |
|---|---|
| Leader | 192.168.50.1 |
| First member | 192.168.50.2 |
| Second member | 192.168.50.3 |

- **Linux** (NetworkManager): `nmcli connection modify "<wired
  connection>" ipv4.method manual ipv4.addresses 192.168.50.1/24`, then
  `nmcli connection up "<wired connection>"` (`nmcli connection show`
  lists the names). Or in your desktop's network settings: IPv4, manual.
- **Windows:** Settings → Network & internet → Ethernet → IP assignment →
  Edit → Manual, IPv4 on: the address and subnet mask 255.255.255.0; leave
  the gateway and DNS empty.
- **macOS:** System Settings → Network → the ethernet adapter → Details →
  TCP/IP → Configure IPv4: Manually: the address and subnet mask
  255.255.255.0; leave the router empty.

Use the wired port for this. If the machines also use wifi for the
internet, keep that as it is: the fixed address only applies to the cable.

### Ports

Caravan's defaults, and how to change them. Everything stays on your local
network: the API only listens on the leader itself (`127.0.0.1`), and
members only answer local addresses.

| Port | On | Who connects | Default | To change it |
|---|---|---|---|---|
| **8080** (TCP) | Leader, `127.0.0.1` only | Your AI apps (pi, Claude Code, Open WebUI…): Caravan's API | 8080 | `caravan --port N` or `caravan launch --port N`. **Remembered**, so set it once. `caravan --port 8080` goes back to the default |
| A free port (TCP) | Leader, `127.0.0.1` only | Only Caravan's own API, in front of `llama-server` | Picked automatically at each launch | Nothing to set |
| **50051** (UDP and TCP) | Members | The leader: discovery and status. A member gives hardware details only to its paired leader | 50051 | Fixed |
| **50052** (TCP) | Members | The leader: the model's traffic (`ggml-rpc-server`, through Caravan's relay), only from the paired leader and only while a model runs | 50052 | Fixed |
| **5353** (UDP, multicast 224.0.0.251) | Members send, the leader listens | mDNS: after a leader's broadcast, a member announces itself this way too, which most firewalls let in by default, so the leader finds it even when its firewall drops the direct reply | 5353 | Fixed (the standard mDNS port) |

**When port 8080 is taken by another program,** a launch stops before
loading anything and says so. Pick another, e.g. `caravan launch --port
9000`. Everything that uses the API follows on its own: the address the
launch shows, `caravan chat`, `caravan env claude` and the pi registration.
Other AI apps need the new address, e.g. `http://127.0.0.1:9000/v1`.

---

## How it works

1. **On each member,** run `caravan join` (or double-click it). It shows
   *"Waiting for a leader…"* until the leader finds it. It reports to its
   paired leader (others on the network see only its name) what it
   detects on its own:
   - GPU and free memory (on Apple Silicon, the GPU's share of memory)
   - system RAM, OS, and its llama.cpp version and build (CUDA 13 or 12,
     Vulkan, Metal, CPU, or your own)
   - its network link (wired, wifi or Thunderbolt, and speed)

   The leader finds members on its own, on every network it's connected
   to, and measures the ping to each.
2. **On the leader,** run `caravan`. It lists the machines it found:
   ```
        Machine                GPU               Free GPU   Free RAM   llama.cpp   Link              Ping     Pairing
   [x]  workstation (leader)   RTX 4070          11.4 GB    24.0 GB    cuda13      —                 —        —
   [x]  gaming-pc              RX 7900 XT        19.2 GB    28.1 GB    vulkan      ethernet 1 Gb/s   0.4 ms   paired
   [ ]  macbook                —                 —          —          —           —                 0.6 ms   new

   space select   enter choose a model   r rescan   q quit
   ```
   Select machines with **space** (a new one asks for its pairing code
   first, see [Pairing](#pairing); its details show once it's paired) and
   press **enter**.
3. **Pick a model.** Each model shows its size in parameters (for MoE
   models, also the active parameters per token), where it would run on the
   machines you selected ("leader", "leader + RAM", "leader + 1 member",
   "on <member>", "won't fit"), and three contexts: the model's **max context**, the
   **set context** in its Modelfile, and the **suggested context** for
   these machines. A **Cache** column shows its context cache: 16-bit, or
   8-bit if you chose it with **c**. An **MTP** column shows how many tokens the
   model's MTP head drafts ahead; **s** has Caravan tune it (see
   [Making it faster](#making-it-faster)). Press **o** to run the highlighted
   model wholly on one of the selected members instead ("on <member>" in
   the Runs on column); press it again to go through the members and back
   to automatic. Speed isn't estimated: it depends too much on the
   hardware to guess well. Caravan shows the real speed of each reply once
   the model runs.
   The highlighted model shows the context a launch would use (the set
   context if it fits, else the suggested one) and where its layers would
   go. See
   [Will it fit?](#will-it-fit-model-size-and-context).
4. **Go.** Caravan asks the members it needs to start their RPC servers,
   starts `llama-server` on the leader with the plan and the model's
   settings, and shows the API address to use. If pi agent is installed,
   Caravan registers the model with it (see [pi agent](#pi-agent)).
5. **Use your AI client as normal.** Caravan shows each reply's speed.
   For a quick chat without one, run `caravan chat` in another terminal.
   Press **Ctrl-C** or run `caravan stop` to shut everything down; members
   go back to waiting.

Caravan remembers your machines and your last model, so next time it's
just `caravan`, then **enter** twice.

### Placements

| Placement | When it's used |
|---|---|
| **Leader alone** | The model fits on the leader's GPU |
| **Split** | It fits on GPUs only across several machines: layers go to the leader first, then the members with the most free GPU memory |
| **GPU + RAM** | It doesn't fit on the selected GPUs: MoE experts (or, for dense models, whole layers) go in the **leader's** RAM |
| **Whole on a member** | You choose it (`caravan launch --on <member>`, or **o** in the model list), or the leader has no usable GPU. The whole model goes on that member's GPU, and the leader only serves the API. Useful when a member has a bigger or faster GPU, or to keep the leader's GPU free. It costs speed: every token crosses the network, so with the same GPU it's slower than on the leader (Gemma 4 12B: 26 against 37 tok/s generation, and prompts about 5× slower), and about as fast as a split |

How Caravan chooses:
1. **The fewest machines that hold the whole model on GPUs.**
2. If no combination does, **the fewest machines that fit at all**, with
   the rest in the leader's RAM.

That simple rule matched every measured case: a split that keeps
everything on GPUs beat the leader with weights in RAM (80 against 69
tok/s, and 27 against 14 for a dense model), and when both needed RAM, the
leader alone won (36 against 33).

- Only the **leader's** RAM is used. A member's RAM works over RPC, but
  measured about 4× slower.
- **Whole on a member:** the model must fit on that member's GPU; Caravan
  doesn't spill it into RAM. The leader keeps the input embeddings in its
  RAM and the vision model on its own GPU (or its CPU, if it has no GPU).
  So the leader still needs room for the embeddings: putting the model on
  a member doesn't let a small leader run a model whose embeddings don't
  fit in its memory (Qwen 4: 13.4 GB). Running everything on another
  machine, with the leader only passing the API on, isn't built.
  A model with a separate draft model keeps the draft on the leader's GPU,
  or leaves it out when there's no room. Speed against a split isn't
  measured yet.
- **A leader without a usable GPU** puts every layer on members: the whole
  model on one if it fits, else split across them.
- Free memory is read when you open the screen, so a member busy with
  other apps gets less, or nothing.

### Will it fit? Model size and context

A model needs memory for three things:

```
memory needed = model weights + context (KV cache) + working buffers (~1–2 GB per machine)
```

**Context costs a lot more for some models than others.** It depends on how
the model is built, not just its size. Rough figures for a 128k context:

| Model | Weights (4-bit) | Context at 128k |
|---|---|---|
| gpt-oss-120b | ~65 GB | ~5 GB |
| Qwen3.5-122B-A10B class | ~70 GB | ~3–4 GB |
| GLM-4.5-Air | ~65 GB | ~24 GB (~12 GB compressed) |

**Working buffers can grow with the context too.** For most models they
stay around 1 GB per GPU. Models with sparse attention, like Qwen 4, score
every cached token as they read a prompt, so at very long contexts they
need more on every GPU: ~1.7 GB at 512k with the 16-bit cache, ~4 GB at
1M with the 8-bit cache. Caravan allows for this.

Caravan calculates this for you from the model file. For the machines you
select, the model screen shows:
- whether the model fits, and the **largest context that fits**
- the same with a **compressed context cache** (8-bit: about half the memory,
  with little quality loss)
- a **suggested context** for agent work: 128k, unless that would push
  part of the model into RAM or need an extra machine compared with 64k;
  then 64k

To plan before you have the machines, describe them on the command line:

```bash
caravan fit gpt-oss:120b                     # the machines you selected last time
caravan fit gpt-oss:120b --machines 3x16/30  # three machines, 16 GB GPU + 30 GB RAM each
caravan fit gpt-oss:120b --machines 16/30,12 # a 16 GB GPU + 30 GB RAM leader, and a 12 GB member
caravan models                               # every model: size, context cost, support
```

**Saving it to your Modelfile:** Caravan can create an Ollama variant with
the chosen context, e.g. `gpt-oss:120b-128k` with `PARAMETER num_ctx 131072`.
It then shows up in Ollama, Caravan and pi like any other model, using the
same files:

```bash
caravan variant gpt-oss:120b --context 131072
```

### Pairing

The first time you select a member, it shows a **4-digit code** that you type
on the leader. After that, the member accepts only that leader. That matters
because `ggml-rpc-server` has no security of its own.

- The two machines agree on a secret key without sending it over the
  network; the code proves you're pairing with the machine in front of you.
- Three wrong codes cancel the attempt. A code is valid for two minutes.
- To forget a member on the leader, run `caravan forget <member>`
  (`caravan forget` lists them). Selecting it again in `caravan` pairs it
  again with a new code.
- To pair a member with a different leader, run `caravan join --unpair` on
  the member.
- Until a member is paired, the leader sees only its name; its GPU,
  memory, llama.cpp and network details appear once it's paired. Other
  machines on your network only ever see its name.
- Pairing protects against other machines on your network, not against
  someone who controls the network itself at the moment you pair.

---

## How To

### 1. Get Caravan

Download the file for each machine's OS from the
[Releases page](https://github.com/ACooperDev/caravan/releases/latest)
(`…-linux-amd64.tar.gz`, `…-macos-arm64.tar.gz` or `…-windows-amd64.zip`)
and unpack it; the release notes show a `curl` line, and `SHA256SUMS`
checks the download. Or build them all on any machine with Go:

```bash
git clone https://github.com/ACooperDev/caravan.git && cd caravan
CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -o dist/linux/caravan ./cmd/caravan  # any distribution
GOOS=windows GOARCH=amd64 go build -o dist/windows/caravan.exe ./cmd/caravan
GOOS=darwin  GOARCH=arm64 go build -o dist/macos/caravan ./cmd/caravan
```

Builds made this way say `1.0.0` in `caravan version` (the version in the source); a release says its own number.

**Making a release** (for whoever publishes Caravan): `scripts/release.sh
v1.0.0` builds the three with that version in them, packs one archive per
OS (`caravan-v1.0.0-linux-amd64.tar.gz`, `…-macos-arm64.tar.gz`,
`…-windows-amd64.zip`; the archives keep the executable bit) and writes
`SHA256SUMS` and the release notes (`NOTES.md`) into `dist/release`. Then
on GitHub, **Releases → Draft a new release**: the tag (`v1.0.0`), the
notes as the description, and the archives and `SHA256SUMS` as files.

**Updating:** put the new Caravan on every machine, not just the leader. A
new Caravan can move to a newer llama.cpp, and machines on different
versions can't work together; the leader names any member that needs
updating. Restart `caravan join` on each member, and it downloads the
matching llama.cpp.

### 2. Set up each member

On first run, each member downloads the llama.cpp build that matches its GPU
(CUDA for NVIDIA, Metal on a Mac, Vulkan for AMD and Intel, or CPU only),
checked against fixed checksums: about 17 MB on a Mac, several hundred MB
for CUDA. To use your own build instead, run `caravan llama use <folder>`.

- **Windows:** run `caravan.exe join`. If a downloaded copy shows "Windows
  protected your PC", click **More info**, then **Run anyway** (Caravan
  isn't signed). When Windows Firewall asks, allow it on **private networks
  only**.
- **macOS:** Caravan isn't signed (that needs a paid Apple developer
  account), so macOS blocks a downloaded copy the first time ("Apple could
  not verify…"). Allow it once, one of these ways:
  - **System Settings:** run `./caravan join`, click **Done** on the
    warning, then open System Settings → Privacy & Security, scroll to
    Security and click **Open Anyway** next to "caravan" was blocked
    (shown for about an hour after the attempt). Run `./caravan join` again
    and choose **Open**.
  - **Terminal:** `xattr -d com.apple.quarantine ./caravan`.
  - **Build it yourself** from the source on the Mac (see
    [1. Get Caravan](#1-get-caravan)): a file you build isn't blocked.

  A file downloaded with `curl` instead of a browser isn't blocked at all.
  Each new Caravan version is a new file, so this comes back on updates.
  Then allow incoming connections when macOS asks.
  - Optional: macOS limits the GPU to about two-thirds of memory by default.
    To give it more (here 12 GB on a 16 GB Mac), run
    `sudo sysctl iogpu.wired_limit_mb=12288` before `caravan join`; it
    resets on reboot. Caravan reads the limit. Leave macOS a few GB: set
    too high, the Mac slows down or freezes.
- **Linux:** run `./caravan join`, and **open its ports if a firewall is
  on.** Windows and macOS ask the first time and open the ports with one
  click; Linux firewalls don't ask, they silently drop the connections, so
  no leader finds the member. ufw is on by default on some distributions
  (Omarchy, for one; Ubuntu ships it off), and firewalld on Fedora. A
  Linux *leader* needs nothing: it only makes outgoing connections.

  Allow only your own network (here 192.168.1.x; use yours):

  ```bash
  # ufw (check with: sudo ufw status)
  sudo ufw allow from 192.168.1.0/24 to any port 50051
  sudo ufw allow from 192.168.1.0/24 to any port 50052 proto tcp

  # firewalld (check with: sudo firewall-cmd --state)
  sudo firewall-cmd --permanent --add-rich-rule='rule family=ipv4 source address=192.168.1.0/24 port port=50051 protocol=tcp accept'
  sudo firewall-cmd --permanent --add-rich-rule='rule family=ipv4 source address=192.168.1.0/24 port port=50051 protocol=udp accept'
  sudo firewall-cmd --permanent --add-rich-rule='rule family=ipv4 source address=192.168.1.0/24 port port=50052 protocol=tcp accept'
  sudo firewall-cmd --reload
  ```

  50051 (UDP and TCP) is discovery and status; 50052 (TCP) carries the
  model while one runs. See [Ports](#ports). `caravan join` prints these
  commands, for your networks, when it sees ufw or firewalld running.

### 3. Start the leader

Run `caravan`, select members, pick a model.

<img src="images/machines.png" width="820" alt="The caravan screen: the leader and two members, each with its GPU, free memory, llama.cpp build, link and ping">

<img src="images/models.png" width="820" alt="The model list: each model's size, where it runs, its context and cache, and the plan for the highlighted model">

`caravan launch` does the same without the screen:

<img src="images/launch.png" width="720" alt="caravan launch: the layers on each machine, loading, then the API address and each reply's speed">

*(The machine names, and the member's RTX 4090, are made up for these pictures. The speeds were measured with the member's real GPU, a 16 GB Quadro RTX 5000.)*

For doing the same without the screen, and every other command, see
[Command line (CLI)](#command-line-cli).

**Which context a launch uses:** `--context N` if given; otherwise the
model's set context (its Modelfile's `num_ctx`) if it fits; otherwise the
suggested context.

**Context cache: 16-bit by default.** The cache holds the model's notes on
the conversation. The 8-bit cache uses about half the memory, which can
keep more of the model on GPUs or allow a longer context, at a small cost
in how precisely it remembers details from far back. Caravan never switches
by itself; it tells you when 8-bit would fit something 16-bit can't. To use
8-bit for a model, press **c** on it in the model list (remembered for that
model), or add `--cache 8` to `caravan launch` or `caravan fit` (that run
only).

Caravan finds Ollama's models on its own. It looks in `OLLAMA_MODELS`, then
`~/.ollama/models` (`%USERPROFILE%\.ollama\models` on Windows), and on
Linux `/var/lib/ollama/.ollama/models` and `/usr/share/ollama/.ollama/models`.
It reads both of Ollama's manifest folders (`manifests`, and
`manifests-v2` from Ollama 0.40, where models made with `ollama create`
live). To use a plain model file, run `caravan add model.gguf` (add
`--vision mmproj.gguf` for its vision part).

### 4. Connect your AI client

- **Your browser:** open **http://127.0.0.1:8080** for the built-in chat
  page (see [Web chat](#web-chat)).
- **Anything:** base URL `http://127.0.0.1:8080/v1`, any API key. The
  model's name is its Ollama name, e.g. `qwen3.6:35b-a3b-coding`. (If you
  moved the API with `--port`, use that port instead; see [Ports](#ports).)
- **pi agent, Claude Code, OpenCode and others:** see
  [Using Caravan from AI agents](#using-caravan-from-ai-agents).

### Web chat

<img src="images/web-chat.png" width="720" alt="The web chat answering a coding question">

While a model runs, **open http://127.0.0.1:8080 in a browser on the
leader** (or your `--port`). It's llama.cpp's own chat page, served by
Caravan in front of the model: a full chat window, with nothing to install
and no account. It talks to whatever model Caravan is running, split across
your machines like any other client.

- **It only opens on the leader itself.** Caravan's API listens on
  `127.0.0.1` only, so other devices on your network can't reach it
  directly (see [the FAQ](#faq) for using it from another computer).
- **The counter shows how much of the context the conversation uses**, out
  of the context the model was launched with (e.g. 64k or 128k).
- **The page can give the model tools that run in your browser** (run
  JavaScript, read an attached file, the date, search your past chats). It
  asks before each use (**Allow once** or **Deny**), and **Tools** under
  the message box turns them off. A model may reach for one instead of
  answering; deny it or turn the tools off.
- For a chat in the terminal instead, there's `caravan chat`:

  <img src="images/chat.png" width="660" alt="caravan chat answering a question in the terminal">

**Compacting a long conversation:** type `/compact` in the message box
and pick it from the list that appears. The page has the model summarize
the older messages, keeps the last 10 as written, and shows "Conversation
compacted from N" (tokens); the model still knows what the summary covers.
It doesn't do this by itself the way pi and Claude Code do, and it needs
more than 10 messages: with fewer there's nothing to summarize, and
`/compact` is sent to the model as an ordinary message. (How many it keeps
is a setting: Compaction, among the page's advanced settings.)

**When a conversation reaches the context limit,** the model only ever
sees the context it was launched with, so:

- **A message that would take the conversation over the limit is refused**
  with an error like *"request (7005 tokens) exceeds the available context
  size (4096 tokens)"*. Nothing is lost; the conversation so far is still
  there.
- **A reply that runs into the limit stops where it is.** With a model that
  thinks first, that can be before the answer itself starts.
- **What to do:** `/compact` (above), start a new conversation, or launch
  with a longer context: `caravan launch
  --context 131072`, or the 8-bit cache for about twice as much (**c** in
  the model list, or `--cache 8`). See [Will it
  fit?](#will-it-fit-model-size-and-context).

Llama.cpp can drop the oldest text instead ("context shift"), but Caravan
leaves that off: the model would silently forget the start of the
conversation, including instructions given there.

### 5. Stop

Press **Ctrl-C** where Caravan is running, or run `caravan stop` from any
terminal. Closing Caravan's terminal window does the same. Members stop
their RPC servers and go back to waiting; a member that loses touch with
its leader stops on its own after a minute.

If Caravan is killed without a chance to clean up, its model can't keep
the GPU: on Linux, `llama-server` stops with it. Elsewhere, the next
`caravan`, `caravan launch` or `caravan stop` finds the leftover and stops
it ("Stopping a model an earlier Caravan left running…"). A model another
Caravan is still running is left alone.

**When in doubt, run `caravan stop`.** It stops the model, a leftover
`llama-server`, and any member's RPC server that's still running (members
stop on their own a minute after losing their leader, `caravan stop`
doesn't wait). Then it shows each machine's free GPU memory:

```
Stopped the RPC server on dell.
Free GPU memory: this PC 15.6 GB · macbook 7.4 GB · dell 15.7 GB
```

It also says when Ollama has a model loaded. `caravan stop --ollama`
unloads that too.

### Apps that use Ollama while Caravan runs

Editor autocomplete (VS Code extensions, for example) and chat apps load
their model in Ollama whenever they want, and Ollama puts it on this PC's
GPU. That competes with Caravan:

- **During a launch,** it can take memory Caravan planned to use, and the
  load fails. Caravan notices, unloads Ollama's models and tries once more.
- **While a model runs,** Caravan says so the first time an app loads a
  model onto the GPU, with the fix:

  ```
  An app loaded qwen2.5-coder:1.5b in Ollama (0.1 GB on this PC's GPU), probably an editor's autocomplete or a chat app.
  It competes with Caravan for the GPU. To run it on the CPU instead: caravan variant qwen2.5-coder:1.5b --cpu, then point the app at qwen2.5-coder:1.5b-cpu.
  ```

**The fix: run the app's model on the CPU.** Small autocomplete models are
fast enough there (`qwen2.5-coder:1.5b` generated 34 tok/s on the test
leader's CPU) and then never touch the GPU:

```bash
caravan variant qwen2.5-coder:1.5b --cpu   # creates qwen2.5-coder:1.5b-cpu (PARAMETER num_gpu 0)
```

Then set the app to use `qwen2.5-coder:1.5b-cpu`. It shares the original's
files, so it takes no extra disk space.

---

## Command line (CLI)

Every command, and which machine runs it. `caravan <command> --help` lists
a command's options.

| Command | Run on | What it does |
|---|---|---|
| `caravan` | Leader | The screen: find members, pair and select them, pick a model, launch it. `--port N` puts Caravan's API on port N instead of 8080 (see below) |
| `caravan join` | Member | Make this machine a member and wait for a leader. Downloads llama.cpp the first time. Always uses ports 50051 and 50052 |
| `caravan join --unpair` | Member | Forget its leader, so another can pair |
| `caravan launch [model]` | Leader | Run a model on the machines selected last time, without the screen. `--context N` sets the context; `--cache 8` uses the 8-bit context cache; `--use-all` uses every selected machine even when fewer would do; `--no-draft` turns speculation off, `--draft N` uses N MTP draft tokens instead of the model's `draft_num_predict`; `--on <member>` runs the whole model on that member (Caravan does this by itself when the leader has no usable GPU; otherwise it uses the leader first); `--port N` puts Caravan's API on port N instead of 8080 (see below) |
| `caravan stop` | Leader | Stop the running model and everything Caravan started for it, here and on the members (also leftovers from a Caravan that didn't close cleanly), then show each machine's free GPU memory. `--ollama` also unloads Ollama's models |
| `caravan tune [model]` | Leader | Find the fastest MTP setting for a model on the selected machines: launches it with MTP off and 1, 2 and 4 draft tokens, runs the same short test each time, shows the speeds and keeps the fastest (see [Making it faster](#making-it-faster)). A few minutes. `--context N` and `--cache 8` as for `launch` |
| `caravan chat` | Leader | Chat with the running model in the terminal: replies stream, with the model's thinking dimmed (`--hide-thinking` to hide it) and each reply's speed. Ctrl-C stops a reply, `/reset` starts over, `/exit` or Ctrl-D quits. `--system` sets a system prompt (default: the model's own) |
| `caravan scan` | Leader | Find members on the network, without the screen. `--member <address>` also tries that address (repeatable); `--sweep=false` skips trying every address (broadcast and mDNS only); `--timeout` how long to wait for answers (default 1.5 s); `--json` prints JSON; `--mdns-only` lists only members found by their mDNS announcement (to test that path) |
| `caravan models` | Leader | Every model: size, supported and set context, context cost, vision, support. `--check` has llama.cpp load each one to be sure |
| `caravan fit <model>` | Leader | Will it fit, largest and suggested context, placement (`--cache 8` for the 8-bit cache; `--on <member>` for the whole model on one member; `--machines` for made-up machines) |
| `caravan add <file.gguf>` | Leader | Use a model file that isn't in Ollama. `--vision mmproj.gguf` adds its vision part; `--name` the name to show (default: the file name). `caravan add --remove <name>` forgets it |
| `caravan variant <model>` | Leader | Save an Ollama variant that shares the model's files: `--context N` with that context; `--cpu` to run on the CPU only (for an app's small model, see [Apps that use Ollama](#apps-that-use-ollama-while-caravan-runs)); `--name` the new model's name (default: `<model>-128k`, `<model>-cpu`) |
| `caravan forget [member]` | Leader | Forget a paired member (by name, the start of its name, or ID). With no member, lists the paired members |
| `caravan env claude` | Leader | Print the environment variables that point Claude Code at Caravan (see [Claude Code](#claude-code)). `--shell sh`, `fish` or `powershell` (default `sh`, for bash and zsh); `--model` another model than the running one |
| `caravan env openai` | Leader | Print `OPENAI_BASE_URL`, `OPENAI_API_BASE` and `OPENAI_API_KEY` for tools with an OpenAI-compatible option (see [Other tools](#other-tools)), and the model name to give them. Same `--shell` and `--model` as above |
| `caravan setup opencode` | Leader | Add Caravan to OpenCode's config with the running model (else the last one); after that each launch updates it (see [OpenCode](#opencode)) |
| `caravan info` | Any machine | This machine's GPUs and memory, as a member reports them. `--json` prints JSON |
| `caravan llama` | Any machine | This machine's llama.cpp. `caravan llama install` downloads it; `caravan llama use <folder>` uses your own build |
| `caravan version` | Any machine | Caravan's version. Every machine must run the same one |

**`--port` on the leader** (`caravan --port N`, `caravan launch --port N`)
moves **Caravan's API**, the address your AI apps use, from
`http://127.0.0.1:8080/v1` to `http://127.0.0.1:N/v1`:
- It's **remembered**: set it once, and later `caravan` and `caravan
  launch` use it without the option. `--port 8080` goes back to the default.
- `caravan chat`, `caravan env claude` and the pi registration **follow it
  on their own**. Other AI apps need the new address.
- Use it when another program already uses 8080: Caravan says so at launch,
  before loading anything.
- It doesn't change the ports members use. Those are separate (see
  [Ports](#ports)).

---

## Model compatibility

### Which models work

> **Using a Mac as the leader? Two limits to know:**
> 1. **Some models won't run.** Ollama downloads some models on a Mac in
>    Apple's MLX format (for example `qwen4:35b-a3b`), which Caravan can't
>    run: it reads GGUF files only. Others, like `gemma4:12b`, are GGUF and
>    work. `caravan models` marks the MLX ones "Ollama only". For Caravan,
>    pull a GGUF tag of the same model, usually one ending in `-q4_K_M`.
> 2. **The leader's own memory limits which models it can lead.** The
>    leader always keeps a model's input embeddings in its own memory, even
>    when members hold all the layers (`--on`). On a Mac that memory is
>    shared with the GPU and usually small: a 16 GB Mac has about 7 GB
>    free. So a model with big embeddings can't run with that Mac as the
>    leader, however many members help: **Qwen 4's are 13.4 GB.** Use the
>    machine with the most memory as the leader for big models, and the
>    Mac as a member.
>
> On a Linux or Windows leader, Ollama downloads GGUF, so most models work.

**Most do.** Ollama stores most models as standard GGUF files, with any
vision part in a separate file, which is what llama.cpp reads. Caravan
checks each model before launching. To see the result for all of yours,
run `caravan models` and look at the last column (the leader screen shows
the same in **Runs on**).

For a sure answer, run `caravan models --check`: llama.cpp itself tries to
load each model, on the CPU only, which takes a few seconds per model and
uses no GPU memory. Caravan remembers the results until a model's file or
the llama.cpp version changes.

| Caravan shows | What it means | What to do |
|---|---|---|
| ✓ | llama.cpp can load it | Nothing: launch it |
| ✗ Ollama only | This copy is in a format only Ollama reads: Ollama's own conversion (for example `qwen3-coder-next` from Ollama's library), or **Apple's MLX format**, which Ollama often downloads on a Mac (Caravan shows the format Ollama reports, e.g. `safetensors`) | Ollama still runs it on one machine. For Caravan, get a GGUF copy: on ollama.com, a tag of the same model ending in `-q4_K_M` (e.g. `ollama pull qwen4:35b-a3b-q4_K_M`), or the model maker's GGUF from Hugging Face with `caravan add model.gguf` |
| ✗ not supported | The model is newer than the llama.cpp Caravan uses: its type (architecture), or something in it such as its tokenizer, which `--check` finds | Use Ollama for now. A later Caravan release with a newer llama.cpp will run it |
| ✗ won't load | `caravan models --check` found llama.cpp can't load it; Caravan shows llama.cpp's reason | Usually also an Ollama-only file: get the GGUF from Hugging Face, as above. If the reason says the file is corrupted or incomplete, download it again |
| Vision: "Ollama only" | The vision part is inside the weights file, in Ollama's own format | Text works; images don't. For images, get a GGUF with a separate vision file (often named `mmproj`) and run `caravan add model.gguf --vision mmproj.gguf` |

**Other cases**
- **Embedding models** (such as `all-minilm`) aren't listed. Keep using
  them in Ollama.
- **Looped models** (which run some layers several times per token) run on
  one machine only: llama.cpp can't split them. Caravan says so at launch.
- **A model shows ✓ but fails to load:** Caravan stops and shows
  llama.cpp's error. Run `caravan models --check` to find any others like
  it before launching them.

**Tested split across machines:** `qwen3.6:35b-a3b-coding` (MoE, with
MTP speculation and vision), `qwen4:35b-a3b` (MoE, MTP, vision; needs
Ollama 0.40.21; up to a 414k-token prompt), `qwen3.8:27b` and `gemma4:31b`
(dense) with a Linux leader; a Gemma 4 12B fine-tune with a Mac as
the leader. Ollama's `qwen3-coder-next` is Ollama only.

### Differences from running in Ollama

- **Ollama's `TEMPLATE` isn't used.** llama.cpp uses the chat template built
  into the model file instead. For official models that's equivalent; a
  hand-written template may behave a little differently.
- **Tool calls** are parsed by different code in Ollama and llama.cpp. If you
  use agents, test tool calls first.
- **`draft_num_predict`** is Ollama's speculation setting. Caravan chooses
  speculation itself (see [Which speculation Caravan uses](#making-it-faster)):
  MTP with the model's `draft_num_predict` draft tokens, like Ollama, or
  the fastest count for your machines if you have Caravan tune it (**s**).
- **All machines run the same llama.cpp.** Caravan downloads and pins it,
  so a newer model type needs a newer Caravan on every machine.

**How Modelfile settings carry over**

| Modelfile | llama-server |
|---|---|
| `FROM` (weights) | `-m <file>` |
| `FROM` (vision file) | `--mmproj <file>` |
| `num_ctx` | `-c` |
| `num_predict` | `-n` |
| `seed` | `--seed` |
| `temperature`, `top_p`, `top_k`, `min_p` | `--temp`, `--top-p`, `--top-k`, `--min-p` |
| `repeat_penalty`, `repeat_last_n`, `presence_penalty` | `--repeat-penalty`, `--repeat-last-n`, `--presence-penalty` |
| `draft_num_predict` | `--spec-type draft-mtp --spec-draft-n-max N` when the model has an MTP head (N tuned by Caravan if you chose that) |
| `stop` | added to each request by Caravan |
| `SYSTEM` | added by Caravan when a request has no system prompt |
| `TEMPLATE` | not used (see above) |

Caravan always adds `--jinja` (needed for tool calls) and
`--reasoning-format deepseek` (keeps thinking separate from the answer).

---

## Using Caravan from AI agents

Caravan's API on the leader speaks both the **OpenAI** API
(`http://127.0.0.1:8080/v1`) and the **Anthropic Messages** API
(`http://127.0.0.1:8080/v1/messages`), so most coding agents can use it.
Examples here use the default port, 8080; with `--port`, use yours (see
[Ports](#ports)).
The model's name is its Ollama name, e.g. `qwen3.6:35b-a3b-coding`, and
any API key works. Start a model first (`caravan` or `caravan launch`).

Agents send long system prompts and tool lists (often 10–20k tokens), so
use a context of at least 64k. The first request takes a while to read
that in; later ones reuse it.

### pi agent

**Caravan does this for you.** Each time a model is up and running, it
adds or updates a
`caravan` provider in pi's `models.json` (`~/.pi/agent`, or
`PI_CODING_AGENT_DIR`), with the model and the context it launched with.
Open `/model` in pi (which reloads the file) and pick the model under
`caravan`.

- It changes only the `caravan` provider and the launched model's entry.
  Your other providers and models, and fields you added yourself (such as
  `maxTokens`), stay as they are.
- Before each change it saves the old file as
  `models.json.caravan-backup`.
- To turn it off, set `"no_pi": true` in Caravan's `leader.json`.

What it writes looks like this, if you'd rather do it by hand:

```json
{
  "$schema": "https://pi.dev/schemas/models.schema.json",
  "providers": {
    "ollama": { "...": "your existing provider stays as it is" },
    "caravan": {
      "name": "Caravan",
      "api": "openai-completions",
      "apiKey": "caravan",
      "baseUrl": "http://127.0.0.1:8080/v1",
      "models": [
        {
          "id": "qwen3.6:35b-a3b-coding",
          "contextWindow": 131072,
          "input": ["text", "image"],
          "reasoning": true,
          "compat": { "thinkingFormat": "qwen-chat-template" }
        }
      ]
    }
  }
}
```

- **`id`** is the model's Ollama name, as Caravan shows it.
- **`contextWindow`** must match the context Caravan launched with (it
  prints it, e.g. "with 128k context": 128k = 131072, 64k = 65536). If it's
  larger, pi sends more than the model can hold; if it's left out, pi
  assumes 128,000.
- **`input`**: include `"image"` only if the model has a vision part.
- **`reasoning`** and **`compat.thinkingFormat`**: for models whose chat
  template can turn thinking on and off (Qwen 3.5/3.6/3.8, Gemma 4),
  `"qwen-chat-template"` lets pi's thinking setting do that. pi can't tell
  from a local address which format to use. Caravan reads it from the
  model file. Tested with Gemma 4: thinking off sends `enable_thinking:
  false` and the model doesn't think.
- **Thinking levels** (Qwen 4): its template also takes
  `reasoning_effort` (low, high, xhigh, or off). Caravan then registers
  `"thinkingFormat": "chat-template"` with `chatTemplateKwargs` and a
  `thinkingLevelMap`, so pi's levels low, high and xhigh pass straight
  through, pi's medium becomes high and max becomes xhigh, and off turns
  thinking off. Tested: xhigh thought about twice as long as low on the
  same question.
- **`maxTokens`** (the longest reply) defaults to 16,384; add it to change
  that.


### Claude Code

Claude Code uses the Anthropic Messages API, which llama.cpp's server
provides. To use a Caravan model in it:

1. **Start a model** in one terminal (`caravan`, or `caravan launch
   <model>`), and wait for "Ready".
2. **Start Claude Code from a second terminal** on the leader:

   ```bash
   cd <your project>
   eval "$(caravan env claude)"   # bash, zsh
   claude
   ```

   (If `caravan` isn't on your PATH, give its full path.)

Caravan's models don't appear in Claude Code's `/model` list next to
Anthropic's: Claude Code talks to one server, chosen when it starts. Only
that second terminal uses Caravan; `claude` started anywhere else works as
usual.

`caravan env claude` prints environment variables. In fish: `caravan env claude --shell fish | source`. In PowerShell:
`caravan env claude | Out-String | Invoke-Expression`. They set:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_AUTH_TOKEN=caravan
export ANTHROPIC_MODEL=qwen3.6:35b-a3b-coding
export ANTHROPIC_DEFAULT_FABLE_MODEL=qwen3.6:35b-a3b-coding
export ANTHROPIC_DEFAULT_OPUS_MODEL=qwen3.6:35b-a3b-coding
export ANTHROPIC_DEFAULT_SONNET_MODEL=qwen3.6:35b-a3b-coding
export ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen3.6:35b-a3b-coding
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768
```

- `ANTHROPIC_MODEL` is the model for the main conversation; the
  `ANTHROPIC_DEFAULT_…_MODEL` variables send Claude Code's other model
  choices (subagents, quick background tasks) to the same model, the one
  Caravan runs.
- `CLAUDE_CODE_MAX_CONTEXT_TOKENS` is the launched context. Claude Code
  doesn't know local models and would otherwise assume 1M tokens, so it
  wouldn't compact the conversation before it overflows. Caravan reads it
  from the running model; with no model running it prints the rest and
  says so.
- When the conversation nears that size, Claude Code compacts it by itself,
  and on a local model that takes a while: 3–4 minutes each time in our
  test (64k context, about 28 tokens a second). It isn't stuck. It also
  compacts well before the limit, sometimes near 40k of 64k, so for long
  sessions launch with a larger context if it fits.
- `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` turns off Claude Code's
  non-essential network traffic (such as error reporting), for fully offline
  use.
- Claude Code may warn that the model isn't recognized, and that claude.ai
  connectors are off because another sign-in is set. Both are expected.
- Claude Code sends some of its context as a system message in the middle
  of the conversation, which many models' chat templates (Qwen's among
  them) refuse. Caravan's API moves it into the user's turn.
- Claude Code is tuned for Anthropic's own models. A local model works, but
  expect it to follow Claude Code's instructions and tools less reliably;
  models trained for agentic coding do best.

### OpenCode

[OpenCode](https://opencode.ai) is an open-source coding agent for the
terminal. With a model running, add Caravan to it once:

```
caravan setup opencode
```

That adds a `caravan` provider to OpenCode's global config
(`~/.config/opencode/opencode.json`) with the model and its context, so
OpenCode knows when the conversation is getting full. After that, each
`caravan launch` adds or updates the model it runs there. Pick it in
OpenCode with `/models`, or `opencode run --model caravan/<model> "…"`. The
rest of the file is kept, and a backup is made before each change
(`opencode.json.caravan-backup`). To stop the updates, set
`"no_opencode": true` in Caravan's `leader.json`. A config written as
`opencode.jsonc` (which may have comments) is left alone: add it by hand.

By hand, the same entry looks like this:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "caravan": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Caravan",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "caravan" },
      "models": {
        "qwen4:35b-a3b-128kContext": {
          "name": "Qwen 4 (Caravan)",
          "tool_call": true,
          "reasoning": true,
          "attachment": true,
          "limit": { "context": 65536, "output": 16384 }
        }
      }
    }
  }
}
```

`limit.context` must match the launched context; `attachment` only for a
model with a vision part. *Tested with OpenCode 1.19.6 and Qwen 4 split
across two machines: it fixed a bug, then added a function and a test file
and ran the tests with its shell tool, about a minute each.*

### Other tools

Anything with an "OpenAI-compatible" option works with base URL
`http://127.0.0.1:8080/v1` and any API key: Open WebUI, Continue, Aider
(`aider --openai-api-base http://127.0.0.1:8080/v1 --openai-api-key caravan
--model openai/qwen3.6:35b-a3b-coding`) and others.

Tools that read the usual OpenAI variables (the OpenAI SDKs, Aider,
LiteLLM and others) can take them from Caravan, in the shell you start the
tool from:

```
eval "$(caravan env openai)"
```

That sets `OPENAI_BASE_URL` and `OPENAI_API_BASE` (older tools) to
Caravan's API and `OPENAI_API_KEY` to `caravan`, and prints the running
model's name, which the tool takes as an option. *Checked with a plain
request; no such tool was installed to try.*

In apps with a settings screen (Open WebUI, Continue and others) choose
an OpenAI-compatible connection and enter:

| Setting | Value |
|---|---|
| Base URL | `http://127.0.0.1:8080/v1` |
| API key | anything, e.g. `caravan` |
| Model | the running model's name, as `caravan launch` shows it |

---

## Security

`ggml-rpc-server` has **no authentication**: anyone who can reach its port can run
work on that GPU. So Caravan:
- pairs each member with the leader using a one-time code
- starts `ggml-rpc-server` only when the paired leader asks, with signed
  requests that can't be replayed
- shows a member's hardware and versions only to its paired leader; other
  machines on the network see its name
- runs `ggml-rpc-server` on `127.0.0.1` only, behind a relay that lets
  through connections from the leader's address and nobody else's
- stops it when the leader stops, or goes quiet for a minute
- listens only on private LAN addresses, and serves the API on `127.0.0.1` by
  default
- downloads llama.cpp only from its GitHub release, and checks each file
  against a fixed SHA-256

**Never** forward Caravan's ports to the internet.

---

## Troubleshooting

| Problem | Likely cause and fix |
|---|---|
| A launch stops with "ran out of GPU memory while loading" | Something took GPU memory after Caravan planned, usually Ollama loading a model because another app asked it (an editor's autocomplete, for example). Caravan unloads it and tries once more on its own; if that fails too, close the app or check `nvidia-smi` and `ollama ps`. To stop it happening, run that app's model on the CPU (see [Apps that use Ollama](#apps-that-use-ollama-while-caravan-runs)) |
| Models show "won't fit", or fewer machines than usual | Another program is using a GPU's memory: Caravan plans with what's free now, and says so ("This PC's GPU is in use by another program: 0.5 GB of 16.0 GB free"). Close that program, e.g. a game, an Ollama model (`caravan stop --ollama` unloads it), or a model an old Caravan left running (`caravan stop` stops it) |
| "The NVIDIA driver was updated, but the old one is still running" | A system update installed a new GPU driver; the old one stays loaded until the computer restarts, and until then nothing can use the GPU (`nvidia-smi` says "Driver/library version mismatch"). Restart that computer |
| A member's llama.cpp shows "missing" | `caravan join` there couldn't download llama.cpp; its window says why (e.g. no internet: "lookup github.com: no such host"). Connect it and restart `caravan join` |
| A member shows "no answer" | It's paired but didn't answer just now, e.g. while a model's weights fill the network. Press **r** to look again |
| A member disappears from the list now and then | It's going to sleep or losing its network (try `ping` to it). Keep it plugged in with sleep turned off, and on wired ethernet |
| macOS says "Apple could not verify caravan", or Windows says "Windows protected your PC" | Caravan isn't signed. On a Mac, allow it in System Settings → Privacy & Security → **Open Anyway**, or run `xattr -d com.apple.quarantine ./caravan`, or build it yourself; on Windows, click **More info** → **Run anyway**. See [2. Set up each member](#2-set-up-each-member) |
| Leader finds no members | The member's firewall is blocking port 50051. Windows and macOS ask once (allow Caravan); **a Linux member's firewall (ufw, firewalld) drops it silently: open ports 50051 and 50052 there** (see [2. Set up each member](#2-set-up-each-member)). Or the machines are on different networks: on a direct cable or a switch without a router, give each machine a fixed address (see [Direct cable or switch without a router](#direct-cable-or-switch-without-a-router)). Try `caravan scan --member <ip>` |
| A member won't connect | It runs another Caravan or llama.cpp version (the leader marks it "update Caravan"). Put the same Caravan on every machine |
| Model won't load | See [Which models work](#which-models-work): it may be Ollama only, or a model type newer than Caravan's llama.cpp |
| First load takes minutes | Members are receiving the model. Later loads use their cache |
| The reply stops partway, and Caravan says a member dropped out | That member slept, lost its network, stopped `caravan join`, or its RPC server froze ("stopped answering… frozen?", after 90 seconds without an answer). Caravan can take up to about a minute and a half to be sure (37 seconds when we pulled a member's cable mid-reply; 90 seconds when we froze a member's RPC server). It says why, and so does the member's `caravan join` window. If the model still fits without that member, at the same context, Caravan launches it again without it by itself; your selection stays, so the next launch includes it again. Otherwise turn off sleep on members, turn off wifi on one that also has a cable, restart `caravan join` there, and launch again (or launch without it) |
| A member shows "update Caravan" | It runs a different version of Caravan, or a different llama.cpp release (shown next to its build, e.g. `cuda13 b12774`). Put the leader's version of Caravan on it and restart `caravan join`. `caravan scan` and `caravan launch` say the same; a launch continues without that member |
| A laptop gets slower over time | It's overheating and throttling. Give it fewer layers |
| A member's ping is several ms although both machines are wired | One of them is using wifi for the same network: see [Wifi and ethernet on the same network](#wifi-and-ethernet-on-the-same-network) |
| Long prompts are slow | Expected with a split. Use fewer machines or a faster link |

---

## FAQ

**Why not just Ollama?** Ollama runs on one machine only. llama.cpp's RPC
backend runs across several, and reads the same model files.

**How is this different from similar projects?**
- [Orchard](https://github.com/orailnoor/orchard) uses the same approach for
  a Mac plus iPhones and iPads. Its measurements helped shape Caravan's
  design, including the finding that "a split costs a fixed amount per token,
  not per layer".
- [exo](https://github.com/exo-explore/exo) clusters Macs, and can use
  Thunderbolt 5 RDMA for tensor parallelism.
- GPUStack and vLLM are bigger systems built for servers and matched GPUs.

Caravan is for a few mixed Linux, Windows and Mac machines and an existing
Ollama workflow.

**Can I use Caravan from a laptop or another computer?** Yes: run Caravan
on your main machine (the one with the most memory, as the leader) and
reach its API through an SSH tunnel. The API has no password, so it only
listens on the leader itself; the tunnel carries it over SSH instead. On
the laptop:

```bash
ssh -N -L 8080:127.0.0.1:8080 you@main-pc
```

While that runs, apps on the laptop use `http://127.0.0.1:8080/v1` (and the
web chat `http://127.0.0.1:8080`) as if they were on the leader. In pi, add
a provider with that base URL; on the leader, `caravan env claude` and
`caravan env openai` show the other settings. The main machine needs an SSH
server (Windows: the OpenSSH Server feature; macOS: Remote Login).

**Can a member start Caravan by itself when the computer starts?** Caravan
doesn't set that up, but `caravan join` is one command that runs until
stopped, so any startup method works: Task Scheduler or the Startup folder
on Windows, a login item or launchd on macOS, a systemd service or your
desktop's autostart on Linux. Keep the machine from sleeping, too.

**What's out of scope?** Tensor parallelism, clusters over the internet,
replacing Ollama, and a web UI of its own (the built-in chat page is
llama.cpp's).

---

## License

MIT: see [LICENSE](../LICENSE).
