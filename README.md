<p align="center">
  <img src="docs/assets/chatporteur.png" alt="Chatporteur’s orange tabby" width="160">
</p>

<h1 align="center">Chatporteur</h1>

<p align="center">
  <strong>Run Mistral 5 Nano (95B) and Flash (422B) on a 48 GB Mac.</strong><br>
  A native Swift and Metal runtime, a Mac chat app, and a local API.
</p>

<p align="center">
  <a href="https://github.com/blaneart/chatporteur/releases/latest/download/Chatporteur-arm64.dmg">
    <img src="docs/assets/download-mac.svg" alt="Download for Mac (Apple Silicon DMG)" width="228" height="48">
  </a>
</p>

<p align="center">
  <img alt="Apple Silicon" src="https://img.shields.io/badge/Apple_Silicon-141414?logo=apple&amp;logoColor=white">
  <img alt="macOS 15 or newer" src="https://img.shields.io/badge/macOS-15%2B-444444">
  <img alt="Metal" src="https://img.shields.io/badge/Metal-6855C8">
</p>

<p align="center">
  <a href="#try-it">Quick start</a> ·
  <a href="#download-models-in-the-app">Download models</a> ·
  <a href="docs/SERVER.md">Local API</a> ·
  <a href="#m4-pro-performance">M4 Pro results</a> ·
  <a href="docs/DESIGN.md">How it works</a> ·
  <a href="docs/MLX.md">Python and MLX</a> ·
  <a href="#acknowledgements">Acknowledgements</a>
</p>

![Chatporteur on macOS with Nano selected, an empty chat, and the live telemetry inspector](docs/assets/app.png)

## M4 Pro performance

**Nano** keeps its text weights in unified memory. **Flash** uses the SSD to
hold 87.8 GiB of expert weights and keeps frequently used experts in memory.
That lets the same 48 GB Mac run a model with over four times as many parameters.

| Model | Active per token | On disk | Serial | Speculative | Flash Turbo |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Nano 95B](#chat-with-nano) · oQ2e-mtp | 6.7B | 36.1 GiB | 38.5 tok/s | **50.1 tok/s** | — |
| [Flash 422B](#chat-with-flash) · oQh2 | 24.1B | 99.4 GiB | 5.2 tok/s | **5.6 tok/s** | **23.7 tok/s** |

Measured on an **Apple M4 Pro with 48 GB of unified memory** using the Swift
and Metal CLI. We ran each mode once, generating 128 tokens from the same
prompt. Speeds exclude loading and prompt processing.

Standard speculative decoding matched all 128 serial token IDs on each model.
**Flash Turbo is approximate.** It favors experts already in memory to cut SSD
reads. On this prompt it ran 4.2× as fast as standard Flash speculation. Its
output differed starting at token 2. [Reproduce the measurements](docs/BENCHMARKS.md).

## Try it

Use an Apple Silicon Mac running macOS 15 or later.

1. [Download Chatporteur for Mac](https://github.com/blaneart/chatporteur/releases/latest/download/Chatporteur-arm64.dmg) and open the DMG.
2. Drag **Chatporteur** to **Applications**, then eject the disk image.
3. Open Chatporteur from Applications and choose **Chat → Download Models…**.

The app downloads the weights separately. You can install and run it without
Terminal, Xcode or Python. The [latest release](https://github.com/blaneart/chatporteur/releases/latest)
includes a SHA-256 checksum for the DMG.

**First launch.** This build is ad-hoc signed and hasn't been notarized by Apple.
If macOS says it can't verify the developer, review
[Apple’s instructions](https://support.apple.com/en-us/102445).
Only approve the app if you trust its source.

### Download models in the app

Open **Download Models…** from the welcome screen, the Chat menu or
**Inspector → Runtime & model**. Choose one model to start.

| Model | Click | Allow free space | Installed |
| --- | --- | ---: | ---: |
| [Nano 95B](#chat-with-nano) · Recommended | **Download** | 40 GiB | 36.1 GiB |
| [Flash 422B](#chat-with-flash) · Experimental | **Download & Prepare** | 110 GiB | 99.4 GiB |

Chatporteur checks available disk space and verifies each file against a pinned
SHA-256 checksum. Click **Done** to keep downloading while you use the app.
**Pause** preserves progress. After a restart or a network interruption, reopen
**Download Models…** and click **Resume**. **Discard…** removes an unfinished download.

**Show in Finder** opens the model library, normally
`~/Library/Application Support/Chatporteur/Models/`. Already have a checkpoint?
Select its model in the top bar and click **Browse** in the inspector to reuse it.

### Chat with Nano

Click **Download** beside [Nano oQ2e-mtp](https://huggingface.co/dsif2012/NemoChonk-Nano-95B-A7B-Preview-oQ2e-mtp).
When it shows **Ready**, click **Load Model**. Choose **Explain MoE** or type your own prompt.

### Chat with Flash

Click **Download & Prepare** beside [Flash oQh2](https://huggingface.co/MrKingLollipop/NemoChonk-Flash-422B-A24B-MLX-oQh2).
Chatporteur fetches the shared tokenizer, downloads about 106.4 GiB of weights and
packs all 36 expert layers as the files arrive. Use a fast local SSD.

Click **Load Model** when ready. Chatporteur enables SSD streaming and selects a
RAM budget of up to 32 GiB. Keep **Optimizations → Flash Turbo** off for standard routing.
If you used **Browse** with an existing packed model, enable **Stream experts from SSD (LFRU)**
and leave the cache folder empty. Keep the included `packed_experts/` folder in place.

### Local API

The app starts a [local API](docs/SERVER.md) by default when the model loads.
Turn it off in **Local API server** if you only want chat. The app and its API
share one copy of the weights.

### Build from source

You need an Apple Silicon Mac, macOS 15 or newer, and a Swift 6.1+ toolchain.
The Swift build has no external package dependencies.

```bash
git clone https://github.com/blaneart/chatporteur.git
cd chatporteur
swift build --package-path swift -c release
swift/.build/release/chatporteur-swift synthetic-generate 16
```

This runs Metal kernels with small synthetic weights. Look for two lines with
`MTP=off` and `MTP=on` and compare the token IDs. You can try it before
downloading any model. Synthetic weights don't produce meaningful text.

#### Open the Mac app

```bash
swift/Scripts/build_app.sh
open dist/Chatporteur.app
```

### Use the terminal

The examples in the CLI guides assume a `models/` directory in the checkout.
If you downloaded weights in the app, substitute the folder shown by **Show in Finder**
for `models/` in these examples. You only need one copy of each model.

<details>
<summary>Optional manual downloads for CLI users</summary>

Run these commands from the repository root with [uv](https://docs.astral.sh/uv/).

**Nano**

```bash
uvx --from huggingface-hub hf download dsif2012/NemoChonk-Nano-95B-A7B-Preview-oQ2e-mtp \
  --local-dir models/nemochonk-nano-oq2e
```

**Flash**

The Swift runtime reads `tokenizer.json`. The Flash repository provides
`tekken.json`, so the first command downloads just the tokenizer used in our
test from the Nano repository. The second downloads and packs the Flash weights.

```bash
uvx --from huggingface-hub hf download dsif2012/NemoChonk-Nano-95B-A7B-Preview-oQ2e-mtp tokenizer.json \
  --revision 580a22731cc70e0076251d57ccf13ba14d648d85 --local-dir models/nemochonk-flash-oqh2
uv run --no-project --with numpy --with huggingface-hub python scripts/stream_pack_flash_oqh2.py \
  --out models/nemochonk-flash-oqh2
```

</details>

Unload the model in the app first. Each standalone process loads its own copy.
Run either example from the repository root.

```bash
swift/.build/release/chatporteur-swift generate models/nemochonk-nano-oq2e \
  --prompt 'What is 37 * 43 + 19?' --modes opt --max-tokens 256

swift/.build/release/chatporteur-swift generate models/nemochonk-flash-oqh2 \
  --ram-budget 32 --early-boost 1.5 --max-context 16384 \
  --prompt 'What is 37 * 43 + 19?' --modes opt --max-tokens 256
```

| If you want to… | Start here |
| --- | --- |
| Connect a client over localhost | [Chat Completions and Messages examples](docs/SERVER.md) |
| Measure throughput and check token IDs | [Benchmark commands and results](docs/BENCHMARKS.md) |
| See how the runtime reads weights and reuses state | [Design and source guide](docs/DESIGN.md) |
| Experiment with quantization or use the browser chat | [Python and MLX](docs/MLX.md) |

## Scope

Chatporteur is an independent, text-only project. The native Swift app and CLI
run both models. The separate [Python and MLX guide](docs/MLX.md) covers Nano.

Weights are downloaded separately. See the [Nano license](https://huggingface.co/dsif2012/NemoChonk-Nano-95B-A7B-Preview-oQ2e-mtp/blob/main/LICENSE.md)
and [Flash license](https://huggingface.co/MrKingLollipop/NemoChonk-Flash-422B-A24B-MLX-oQh2/blob/main/LICENSE.md).

## Acknowledgements

Special thanks to [drumih](https://github.com/drumih) for
[TurboFieldfare](https://github.com/drumih/turbo-fieldfare). Its approach to
reading experts directly from SSD, its live performance inspector, and the way
it presents the project all helped shape Chatporteur.

- [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
  released Nano and [Flash](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview).
  [dsif2012](https://huggingface.co/dsif2012/NemoChonk-Nano-95B-A7B-Preview-oQ2e-mtp)
  and [MrKingLollipop](https://huggingface.co/MrKingLollipop/NemoChonk-Flash-422B-A24B-MLX-oQh2)
  published the respective quantized checkpoints used here.
- [Colibrì](https://github.com/JustVugg/colibri) informed how Chatporteur keeps
  frequently used experts in memory. [oMLX](https://github.com/jundot/omlx)
  informed the Metal kernels and how the runtime allocates that memory across layers.
- The Python runtime uses [MLX](https://github.com/ml-explore/mlx) and
  [MLX LM](https://github.com/ml-explore/mlx-lm). It adapts routing and cache
  techniques from `loop-engine` and draws on [Yukon’s MLX.fast](https://yukon.org/mlxfast)
  for speculative decoding and benchmarking.

See the [implementation credits](docs/DESIGN.md#credits) for more detail.
