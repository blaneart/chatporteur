<p align="center">
  <img src="docs/assets/chatporteur.png" alt="Chatporteur’s orange tabby" width="104">
</p>

<h1 align="center">Chatporteur</h1>

<p align="center">
  <strong>Run Mistral 5 Nano (95B) and Flash (422B) on a 48 GB Mac.</strong><br>
  A native Mac app, CLI and local API built in Swift and Metal, with Pixtral vision and LoRA adapters.
</p>

<p align="center">
  <a href="#try-it">Try it</a> ·
  <a href="#build-from-source">Build without weights</a> ·
  <a href="docs/BENCHMARKS.md">Measurements</a> ·
  <a href="docs/DESIGN.md">How it works</a> ·
  <a href="docs/SERVER.md">Local API</a> ·
  <a href="LICENSE">Apache-2.0</a>
</p>

**How does a 99.4 GiB checkpoint run on a 48 GB laptop?** Flash is a mixture
of experts. It uses about 24.1 billion of its 422 billion parameters for
each token. Chatporteur keeps the shared weights and frequently used experts
in memory. A router picks experts at each layer, and the runtime reads the
missing ones from 87.8 GiB of packed weights on the SSD.

For everyday chat, **start with Nano**. Its quantized text weights fit in
unified memory on the test Mac. Try **Flash** to experiment with the tradeoff
between memory and disk traffic. The inspector shows the effect of changing
the cache size while you chat.

Want to try the engine without downloading a checkpoint? [Run the synthetic
demo](#build-from-source) to compare serial and speculative decoding on Metal.

![Flash explaining how it fits on a 48 GB Mac, alongside the live expert cache and Metal memory counters](docs/assets/app.png)

*A real Flash chat under memory pressure. With reasoning enabled this reply
generated 498 tokens, requested 344 GB of expert reads and spent about five
minutes thinking. The short-answer test below skips reasoning.*

## M4 Pro performance

On a 48 GB M4 Pro, **Nano finished a typical short request in 0.27 seconds**
(0.19 s to first visible text). Standard bit-exact Flash finished in
**3.76 seconds** (3.20 s to first text) and requested 14.52 GB of expert reads
per prompt — 33.5% faster and 178 GB fewer SSD reads across the 50 prompts than
before. These are medians after loading the model.

| Mode | Strict passes | First visible text | Finished | Expert reads per request |
| --- | ---: | ---: | ---: | ---: |
| [Nano](benchmarks/results/nano.jsonl) | 36/50 | 0.19 s | 0.27 s | 0 GB |
| [Flash](benchmarks/results/flash.jsonl) | 30/50 | 3.20 s | 3.76 s | 14.52 GB |
| [Flash Turbo](benchmarks/results/turbo.jsonl) | 30/50 | 3.28 s | 3.80 s | 14.44 GB |

These are 50 [short, checkable prompts](benchmarks/quality_cases.py) with
reasoning skipped and a 64-token limit. A correct number with unwanted
explanation fails. These scores cover short answers with strict formatting.

**Flash Turbo is an experiment, and standard Flash is the better choice.** The
app no longer offers Turbo. The CLI keeps it behind `--flash-turbo`. It reads
the prompt with all ten experts, then uses only the highest-ranked ones for each
reply token. What happens to be cached no longer affects the answer: running 62
prompts forwards and backwards gave the same tokens every time. The paid-orders
task now adds 12 + 17 + 6 to **35** on every fresh launch, where the earlier
Turbo got 33.

| [12 long-form prompts](docs/BENCHMARKS.md#long-form-replies) | Passed | Total time |
| --- | ---: | ---: |
| Flash | 9/12 | 611 s |
| Flash Turbo | 9/12 | 559 s |
| Earlier, cache-routed Turbo | 4/12 | 268 s |

Turbo kept every one of Flash's passes on these and on
[90 short prompts](docs/BENCHMARKS.md#flash-turbo-routing). The price is speed:
it is about 9% faster than Flash on long replies and no faster on short ones.
Most long replies still differ from Flash in wording. These are small local
suites, not full benchmarks such as GPQA or SWE-bench.

**Does speculative decoding help?** Yes, and it is on by default for both models.
The full model checks every drafted token, so greedy replies usually match serial
decoding, but not always. Checking several tokens at once can change the last bits
of a number and flip a near tie. In a check of ten 192-token Nano replies on
2026-12-24, nine matched and one split where the top two tokens were almost equal.

On a separate
[128-token test](docs/BENCHMARKS.md#decode-throughput), Nano rose from 37.2 to
**55.7 tokens/s** (1.50×, 55 ms prefill) using a single-command-buffer 2+1
speculative tree and certified exact output head — and reached **59.2 tokens/s**
(1.99×) with **3.39× faster prefill** (41.22 s → 12.15 s) on a
[2,847-token prompt](docs/BENCHMARKS.md#long-context-throughput). Standard Flash
rose from 7.0 to **9.5 tokens/s** median (9.6 peak, +36% vs serial; up from 6.1
with plain MTP) warm and **6.7 tokens/s** cold (4.87 s prefill) via
**self-speculative prefetching** — drafting from resident RAM while streaming
predicted missing experts from SSD in the background (97.4% hit rate on
predicted misses, zero late arrivals). In this test, both standard modes matched
their serial replies on all 128 tokens. Flash Turbo reached
**9.6 tokens/s** warm and **7.0 tokens/s** on a fresh engine, against 9.5 and
6.6 for Flash in the same session.
Decode rates include reasoning tokens and exclude prompt processing.

[Inspect the failures, memory use and benchmark commands](docs/BENCHMARKS.md)
or rescore the saved answers without weights using Python 3.11+.

```bash
python3 benchmarks/quality.py --score benchmarks/results
```

### Why write a runtime for these two models?

- **The model mixes two kinds of memory.** After a speculative draft fails,
  the engine restores both recurrent state and attention history at the
  last accepted token. [Generation loop](swift/Sources/ChatporteurCore/Model/MistralEngine.swift)
- **Flash spends much of its time waiting for weights.** The runtime reads
  page-aligned expert records directly into Metal buffers, shares a 104-slot
  staging slab across 36 layers, processes cold prompts in 32-row waves, and
  runs self-speculative prefetching so missing experts stream from SSD while
  the draft pass is still running.
  [Expert reader](swift/Sources/ChatporteurCore/IO/PreadExpertStreamer.swift) ·
  [Self-spec prefetcher](swift/Sources/ChatporteurCore/Cache/SelfSpecPrefetcher.swift) ·
  [Cache policy](swift/Sources/ChatporteurCore/Cache/LFRUExpertCache.swift)
- **Exact Metal kernels tailored to Apple Silicon.** Greedy verification uses a
  Cauchy–Schwarz certified output head to skip most of the 262,144-token
  vocabulary without changing a single argmax; dense 8-bit and 2-bit MoE
  projections use pure IEEE FP32 `simdgroup_matrix` kernels; recurrent rollback
  stays in registers; and long-context sparse top-K runs fully on GPU with zero
  CPU syncs. [Metal kernels](swift/Sources/ChatporteurCore/Metal/MistralShaders.metal)
- **The app and API share one loaded model.** The Swift package builds with
  Apple frameworks and no third-party package dependencies.

For other approaches to running these models, see [related runtimes](docs/DESIGN.md#related-runtimes).

## Try it

Use an Apple Silicon Mac with macOS 15 or newer. A fast local SSD matters for Flash.

1. Choose a [Mac release](https://github.com/blaneart/chatporteur/releases) or
   [build from source](#build-from-source). These instructions describe 0.3.0.
   If the release list still shows 0.2.0, build from source for the changes here.
2. For the DMG, compare the SHA-256 checksum with the release, then drag
   **Chatporteur** to **Applications** and eject the disk image.
3. Open Chatporteur. The welcome screen takes you through three steps: download a
   model, load it and start chatting. If you aren't sure which model to take, take
   Nano. It is a 36 GiB download, about an hour at 100 Mbit/s, and needs 40 GiB free.

The small ⓘ buttons in the app explain settings in plain words. To download another
model later, open **Chat → Download Models…**.

The current build is ad-hoc signed and has not been notarized by Apple.
If macOS blocks first launch, review [Apple’s guidance](https://support.apple.com/en-us/102445).
Only approve an app you trust. You can run the synthetic demo below before
downloading any weights.

### Download models in the app

| Model | Tested setup | Free disk to allow | Installed |
| --- | --- | ---: | ---: |
| [Nano 95B](#chat-with-nano) · oQ2e-mtp | 48 GB, resident | 40 GiB | 36.1 GiB |
| Nano with all experts packed | Experimental on smaller Macs | 67 GiB | ~62.4 GiB |
| [Flash 422B](#chat-with-flash) · oQh2 | 48 GB, 32 GiB streaming budget | 110 GiB | 99.4 GiB |

The app pins model revisions, verifies the files against SHA-256 digests and
checks disk space. **Pause** preserves progress. After a restart or network
interruption, click **Resume**. **Discard** removes a partial download.

**Show in Finder** opens the model library, normally
`~/Library/Application Support/Chatporteur/Models/`. To use an existing model,
select it in the top bar and click **Browse** in the inspector.

### Chat with Nano

Click **Download** for [Nano oQ2e-mtp](https://huggingface.co/dsif2012/NemoChonk-Nano-95B-A7B-Preview-oQ2e-mtp).
When it shows **Ready**, click **Load Model**. Choose **Explain MoE** or enter a prompt.

On a smaller Mac the app selects SSD streaming. Choose **Pack Experts** in the
inspector, then load the model. Packing all 28 layers keeps the original files
and adds about 26.25 GiB. Memory, context length and background apps all affect
whether a model fits. There are no verified 16–36 GB results yet.

### Chat with Flash

Click **Download & Prepare** for [Flash oQh2](https://huggingface.co/MrKingLollipop/NemoChonk-Flash-422B-A24B-MLX-oQh2).
Chatporteur fetches the shared tokenizer and packs 36 layers as it downloads
about 106.4 GiB of weights. **Keep the included `packed_experts/` folder.**
It holds the only copy of the routed experts in this installation.

Click **Load Model** when ready. The app enables SSD streaming with a budget of
up to 32 GiB. If you used **Browse**, turn on **Stream experts from SSD (LFRU)**
and leave the cache folder empty. Flash is a poor fit for 16 GB Macs because
the shared weights alone take about 11.6 GiB.

### Dictate messages

Open **Chat → Download Models…**, turn on **Dictation** under Voxtral Mini and click **Download**. It fetches 8.9 GB
from Mistral and keeps 3.0 GiB. Then press the microphone next to **Send**, or ⌘D, and talk. The text appears as you
speak, and nothing is sent until you send it. The audio stays on your Mac.

### Use LoRA adapters

A LoRA adapter is a small fine-tune that changes how a model answers. Chatporteur
applies it next to the model's own weights, so you can switch adapters without
reloading the model.

Open the **Adapters** tab, download one and click **Equip**. **Strength** sets how
much it changes the replies, from 0 to 1.5. Each reply names the adapter that
wrote it. Nano and Flash each remember their own.

| Adapter | Model | Download | Purpose | License |
| --- | --- | ---: | --- | --- |
| [Breadchonk Reasoning](https://huggingface.co/chleba/breadchonk-nano-95b-lora) | Nano | 73 MB | Reasoning | Apache-2.0 |
| [Medical Lab Insight](https://huggingface.co/kantesti/insight-2-95b) | Nano | 74 MB | Explaining blood tests and lab reports | [Mistral 5 ecosystem](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) |
| [Uncensored](https://huggingface.co/spellbreak/NemoChonk-Nano-95B-A7B-Preview-uncensored) | Nano | 147 MB | Fewer refusals | [Mistral 5 ecosystem](https://huggingface.co/spellbreak/NemoChonk-Nano-95B-A7B-Preview-uncensored/blob/main/LICENSE.md) |
| [Medical Lab Insight](https://huggingface.co/kantesti/insight-2-422b) | Flash | 167 MB | Explaining blood tests and lab reports | [Mistral 5 ecosystem](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/main/LICENSE.md) |

Other people made these adapters. The app pins each one to a fixed version and
checks it against SHA-256 digests, as it does for models. That doesn't make their
answers right. We have run Breadchonk on Nano. For the others we only checked that
every part fits the model, and we haven't measured the quality of any of them.
Medical Lab Insight doesn't replace a doctor.

**What it costs.** On the test Mac, Nano wrote about 56 tokens/s with Breadchonk and
67 without. After you equip or unequip an adapter or change its strength, the next
message reads the whole chat again, because nothing computed with the old setting
can be reused.

**Add your own.** Click **Add** and enter a public Hugging Face `owner/repo`, or
import a local folder. `adapter_config.json` and `adapter_model.safetensors` must be
at the top level, in [PEFT](https://huggingface.co/docs/peft) format and trained for
Nano or Flash. LoRA and rsLoRA work. DoRA doesn't, and neither do changes to the
routed experts, the embeddings or the output head. The app refuses an adapter with
parts it can't use. The command line skips such parts, except in DoRA, NeMo and MLX
adapters, which it refuses too, so compare the number of projections it prints with
what you trained.

**Update.** Catalog adapters show an **Update** button when a new release of the app
uses a newer version. For the ones you added from Hugging Face, click **Check for
Updates** at the bottom of the page. A local folder is read where it is: after more
training, unequip the adapter and equip it again.

**Show Adapters Folder** opens the downloads, normally
`~/Library/Application Support/Chatporteur/Adapters/`.

### Local API

On a fresh install, the API is off. To enable it, open **Inspector → Local API
server → Serve OpenAI & Anthropic API**. Existing preferences survive upgrades.
The app listens on `127.0.0.1` without an API key. The inspector shows the actual
port and a **Copy Claude Code** command. API clients also get the adapter you
equipped. See the [API examples](docs/SERVER.md) for chat completions, Responses,
Messages, streaming and tool calls, and for [using Codex](docs/SERVER.md#use-codex).

### Build from source

Use Swift 6.1+ on an Apple Silicon Mac with macOS 15+. The synthetic demo
runs real Metal kernels with small, generated weights and needs no model download.

```bash
git clone https://github.com/blaneart/chatporteur.git
cd chatporteur
swift build --package-path swift -c release
swift/.build/release/chatporteur-swift synthetic-generate 16
```

Look for two lines with
`MTP=off` and `MTP=on` and compare the token IDs. Synthetic weights
don't produce meaningful text.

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
  --revision 580a22731cc70e0076251d57ccf13ba14d648d85 --local-dir models/nemochonk-nano-oq2e
```

**Flash**

The Swift runtime reads `tokenizer.json`. The Flash repository provides
`tekken.json`, so the first command downloads just the tokenizer used in our
test from the Nano repository. The second downloads and packs the Flash weights
from the [same revision as the app](https://huggingface.co/MrKingLollipop/NemoChonk-Flash-422B-A24B-MLX-oQh2/tree/6d6216c972c02ac5249d0a32528d5325f453d226).
Start with a new folder and 110 GiB free. To resume, rerun the same commands.
The packer refuses to mix weights from another install or an older, unmarked
partial download. If you already have the packed model, skip both commands.

```bash
uvx --from huggingface-hub hf download dsif2012/NemoChonk-Nano-95B-A7B-Preview-oQ2e-mtp tokenizer.json \
  --revision 580a22731cc70e0076251d57ccf13ba14d648d85 --local-dir models/nemochonk-flash-oqh2
uv run --no-project --with numpy --with huggingface-hub python scripts/stream_pack_flash_oqh2.py \
  --out models/nemochonk-flash-oqh2
# Optional: attach the official 3.16 GiB Pixtral vision weights from mistralai/NemoChonk-Flash-422B-A24B-Preview
python3 scripts/download_flash_vision.py --out models/nemochonk-flash-oqh2
```

</details>

Unload the model in the app first. Each standalone process loads its own copy.
Run either example from the repository root.

```bash
swift/.build/release/chatporteur-swift generate models/nemochonk-nano-oq2e \
  --prompt 'What is 37 * 43 + 19? Return only the integer, no punctuation.' --modes opt --direct --effort low --max-tokens 64

swift/.build/release/chatporteur-swift generate models/nemochonk-flash-oqh2 \
  --ram-budget 32 --early-boost 1.5 --max-context 16384 \
  --prompt 'What is 37 * 43 + 19? Return only the integer, no punctuation.' --modes opt --direct --effort low --max-tokens 64
```

The correct answer is `1610`. Remove `--direct` and raise the token limit to
let the model reason before it answers.

To use an [adapter](#use-lora-adapters), pass its folder with `--lora`. Add
`--lora-scale` for a strength other than 1. Breadchonk was made for reasoning, so
this example lets the model reason first.

```bash
swift/.build/release/chatporteur-swift generate models/nemochonk-nano-oq2e \
  --lora "$HOME/Library/Application Support/Chatporteur/Adapters/breadchonk-nano" \
  --prompt 'What is 37 * 43 + 19? Return only the integer, no punctuation.' --modes opt --effort low --max-tokens 512
```

| If you want to… | Start here |
| --- | --- |
| Connect a client over localhost | [Chat Completions and Messages examples](docs/SERVER.md) |
| Measure throughput and check token IDs | [Benchmark commands and results](docs/BENCHMARKS.md) |
| See how the runtime reads weights and reuses state | [Design and source guide](docs/DESIGN.md) |

## Scope and license

Chatporteur is an independent project. The native Swift app, CLI and local API
run both models, with on-demand Pixtral vision streaming on Nano and (with the
official sidecar `vision.safetensors` installed via `scripts/download_flash_vision.py`)
on Flash.

Chatporteur's source code is licensed under [Apache-2.0](LICENSE). Model
weights are downloaded separately. See the
[Nano license](https://huggingface.co/dsif2012/NemoChonk-Nano-95B-A7B-Preview-oQ2e-mtp/blob/main/LICENSE.md)
and [Flash license](https://huggingface.co/MrKingLollipop/NemoChonk-Flash-422B-A24B-MLX-oQh2/blob/main/LICENSE.md).
[Adapters](#use-lora-adapters) have licenses of their own.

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
- Speculative n-gram drafting draws on
  [Yukon’s MLX.fast](https://yukon.org/mlxfast), and early routing and cache
  design drew on `loop-engine`.

See the [implementation credits](docs/DESIGN.md#credits) for more detail.
