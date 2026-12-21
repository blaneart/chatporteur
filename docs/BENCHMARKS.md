# Benchmarks

[Quick start](../README.md#try-it) · [Runtime design](DESIGN.md) · [MLX setup](MLX.md)

## Swift and Metal

One release build on an Apple M4 Pro with 48 GB unified memory, Swift 6.4.2
and the [Nano oQ2e-mtp checkpoint](https://huggingface.co/dsif2012/NemoChonk-Nano-95B-A7B-Preview-oQ2e-mtp/tree/580a22731cc70e0076251d57ccf13ba14d648d85).
The model was resident in memory with NVMe streaming off. Loading took 20.4 seconds.
Metal reported 36.67 GB allocated after loading. This is a device allocation figure,
not peak process memory.

| Mode | Decode | Generated tokens | Decode rounds | Tokens per round |
| --- | ---: | ---: | ---: | ---: |
| Serial greedy (`baseline`) | 37.3 tok/s | 128 | 127 | 1.01 |
| Speculative (`opt`) | 47.2 tok/s | 128 | 62 | 2.06 |

The optimized run accepted 61 of 175 multi-token prediction drafts and 5 of
10 prompt-lookup drafts. It generated the same 128 token IDs as the baseline.
The 27% increase is for this prompt. Repetition, prompt length, memory pressure
and sampling settings affect the result.

### Reproduce the comparison

Run from the repo root after [downloading Nano](../README.md#chat-with-nano).
Unload any other instance of the model first.

```bash
swift build --package-path swift -c release
swift/.build/release/mistral-fast-swift generate models/nemochonk-nano-oq2e \
  --prompt 'Explain how a mixture of experts model chooses which weights to read for each token.' \
  --effort medium --max-tokens 128 --warmup --modes baseline,opt
```

The CLI tokenized the prompt into 31 tokens, warmed up with 16 tokens, then
ran each mode once in the same process, baseline first. The table excludes load and
prefill. Check the last line for `baseline vs opt: IDENTICAL (128 tokens)`
or the first mismatch. For a distribution, rerun the command in separate
processes. The CLI's `--repeat` option reports the fastest run.

### Test a second turn

```bash
swift/.build/release/mistral-fast-swift generate models/nemochonk-nano-oq2e \
  --prompt 'Explain mixture of experts in three sentences.' \
  --turn2 'Which weights does the router select?' --max-tokens 256
```

Compare the cached token count, time to first token and token IDs for the hot and
cold second turns. A shared prefix saves prefill work. It doesn't make every
subsequent token faster.

## Python and MLX

These are earlier project measurements on an M4 Pro with 48 GB of memory,
MLX 0.32.5 and the same checkpoint family. Each preset ran in a fresh process
with a 128-token decode. The original prompt strings weren't recorded here.
Treat these as historical results, separate from the reproducible Swift run above.

| Preset | Active memory | Serial prose | Speculative prose | Code | Copy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uncompiled `exact` | 32.94 GiB | 24.4 | — | — | — |
| `exact-fast-draft` | 33.36 GiB | 34.0 | 46.0 | 51.7 | 45.3 |
| `lean` | 31.67 GiB | 46.4 | 54.1 | 62.1 | 64.7 |
| `turbo` | 31.81 GiB | 50.3 | 58.2 | 67.3 | 61.6 |

Speeds are tokens/s. Code and copy use speculative decoding. Both `lean` and
`turbo` change the target weights and can change the output.

After [installing the MLX runtime](MLX.md), run a fresh paired comparison.

```bash
.venv/bin/python benchmarks/bench.py --model models/nemochonk-nano-oq2e \
  --preset exact-fast-draft --offline --pairs 3 --decode-tokens 128
```

To share results, [open an issue](https://github.com/blaneart/mistral-fast/issues/new)
with your chip, memory, OS, commit, checkpoint revision, command, decode rates and
parity result. Include the prompt only if it is safe to share.
