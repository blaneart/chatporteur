<p align="center">
  <img src="docs/assets/chatporteur.png" alt="Chatporteur, an orange tabby with a blue beret and mailbag" width="160">
</p>

<h1 align="center">Chatporteur</h1>

<p align="center">
  <strong>Run Mistral 5 Nano locally on a 48 GB Mac.</strong><br>
  A native Swift and Metal runtime, a Mac chat app, and a local API.
</p>

<p align="center">
  <img alt="Apple Silicon" src="https://img.shields.io/badge/Apple_Silicon-141414?logo=apple&amp;logoColor=white">
  <img alt="macOS 15 or newer" src="https://img.shields.io/badge/macOS-15%2B-444444">
  <img alt="Swift 6.1 or newer" src="https://img.shields.io/badge/Swift-6.1%2B-F05138?logo=swift&amp;logoColor=white">
  <img alt="Metal" src="https://img.shields.io/badge/Metal-6855C8">
</p>

<p align="center">
  <a href="#try-it">Quick start</a> ·
  <a href="docs/SERVER.md">Local API</a> ·
  <a href="docs/BENCHMARKS.md">Benchmarks</a> ·
  <a href="docs/DESIGN.md">How it works</a> ·
  <a href="docs/MLX.md">Python and MLX</a> ·
  <a href="#acknowledgements">Acknowledgements</a>
</p>

![Chatporteur on macOS with Nano selected, an empty chat, and the live telemetry inspector](docs/assets/app.png)

[NemoChonk Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
has 95 billion parameters, but only about 6.7 billion are active for each token.
The surprise is where the memory bandwidth goes. In the 2-bit expert checkpoint,
the routed experts account for just **11%** of the estimated weight reads per token.
Most of the work is reading the same dense weights and output head again and again.

Chatporteur uses the model’s own prediction head to draft several tokens, then
checks them together in one pass. On a **48 GB M4 Pro**, the Swift runtime went
from **37.3 to 47.2 tokens/s** on [one 128-token run](docs/BENCHMARKS.md).
All 128 token IDs matched the serial run.

## Try it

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

### Chat with Nano

For the full model, plan for **48 GB of unified memory** and **40 GiB of free disk**.
The [oQ2e-mtp checkpoint](https://huggingface.co/dsif2012/NemoChonk-Nano-95B-A7B-Preview-oQ2e-mtp)
takes about 36.1 GiB on disk. Download it with [uv](https://docs.astral.sh/uv/)
or point the app at an existing copy.

```bash
uvx --from huggingface-hub hf download dsif2012/NemoChonk-Nano-95B-A7B-Preview-oQ2e-mtp \
  --local-dir models/nemochonk-nano-oq2e

swift/Scripts/build_app.sh
open dist/Chatporteur.app
```

Select **Nano**. In **Inspector → Runtime & model**, use **Browse** if needed
to select the folder containing `config.json`, `tokenizer.json` and the eight
weight shards. Click **Load Model**, then choose **Explain MoE** or type a prompt.

The app starts a [local API](docs/SERVER.md) by default when the model loads.
Turn it off in **Local API server** if you only want chat. The app and its API
share one copy of the weights.

### Use the terminal

Unload the model in the app first. Each standalone process loads its own copy.

```bash
swift/.build/release/chatporteur-swift generate models/nemochonk-nano-oq2e \
  --prompt 'What is 37 * 43 + 19?' --modes opt --max-tokens 256
```

| If you want to… | Start here |
| --- | --- |
| Connect a client over localhost | [Chat Completions and Messages examples](docs/SERVER.md) |
| Measure throughput and check token IDs | [Benchmark commands and results](docs/BENCHMARKS.md) |
| See how the runtime reads weights and reuses state | [Design and source guide](docs/DESIGN.md) |
| Experiment with quantization or use the browser chat | [Python and MLX](docs/MLX.md) |

## Scope

This is an independent, text-only project. The tested path is Nano oQ2e-mtp
on an M4 Pro. The Flash 422B loader and NVMe expert streaming are experimental.
The Nano measurements do not apply to Flash or to smaller-memory Macs.

Weights are downloaded separately. See the [checkpoint license](https://huggingface.co/dsif2012/NemoChonk-Nano-95B-A7B-Preview-oQ2e-mtp/blob/main/LICENSE.md)
for the terms that apply to the model.

## Acknowledgements

Special thanks to [drumih](https://github.com/drumih) for
[TurboFieldfare](https://github.com/drumih/turbo-fieldfare). Its approach to
reading experts directly from SSD, its live performance inspector, and the way
it presents the project all helped shape Chatporteur.

- [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
  released Nano. [dsif2012](https://huggingface.co/dsif2012/NemoChonk-Nano-95B-A7B-Preview-oQ2e-mtp)
  published the quantized weights used in the benchmarks.
- [Colibrì](https://github.com/JustVugg/colibri) informed how Chatporteur keeps
  frequently used experts in memory. [oMLX](https://github.com/jundot/omlx)
  informed the Metal kernels and how the runtime allocates that memory across layers.
- The Python runtime uses [MLX](https://github.com/ml-explore/mlx) and
  [MLX LM](https://github.com/ml-explore/mlx-lm). It adapts routing and cache
  techniques from `loop-engine` and draws on [Yukon’s MLX.fast](https://yukon.org/mlxfast)
  for speculative decoding and benchmarking.

See the [implementation credits](docs/DESIGN.md#credits) for more detail.
