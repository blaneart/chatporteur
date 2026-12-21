# Benchmarks

[Quick start](../README.md#try-it) · [Runtime design](DESIGN.md) · [MLX setup](MLX.md)

## Swift and Metal

Measured with [Chatporteur 6744a78](https://github.com/blaneart/chatporteur/tree/6744a78)
on an Apple M4 Pro with 48 GB unified memory, macOS 27.2.1 and Swift 6.4.2.
Each row is one run with the same 31-token prompt, 16,384-token context
limit, medium reasoning effort and 128 generated tokens. Decode rates exclude
loading and prefill and include reasoning tokens.

| Checkpoint | Mode | Decode | Rounds | Tokens per round | Compared with serial |
| --- | --- | ---: | ---: | ---: | --- |
| Nano oQ2e-mtp | Serial | 38.5 tok/s | 127 | 1.01 | Reference |
| Nano oQ2e-mtp | Speculative | **50.1 tok/s** | 62 | 2.06 | 128/128 identical |
| Flash oQh2 | Serial | 5.2 tok/s | 127 | 1.01 | Reference |
| Flash oQh2 | Speculative | **5.6 tok/s** | 57 | 2.25 | 128/128 identical |
| Flash oQh2 | Flash Turbo | **23.7 tok/s** | 59 | 2.17 | First difference at token 2 |

**Nano** kept its text weights in memory. Loading took 19.0 s and Metal
reported 36.86 GB allocated after loading. The optimized run accepted 61 of
175 multi-token prediction drafts and 5 of 10 prompt-lookup drafts.

**Flash** streamed all 36 routed layers from a local SSD. The 32 GiB budget
gave an average of 99 cached experts per layer and 64 shared slots for
incoming reads. Loading took 9.3 s for the paired run and 8.7 s for Turbo.
Metal reported 33.09 GB allocated in both processes. These figures describe Metal
allocations at load time. Peak process memory can be higher.

Standard Flash speculation cut the round count from 127 to 57, but the
runtime still reported about 69 GB of SSD reads during the optimized run.
Turbo favored experts already in memory and reported about 0.86 GB of reads.
It also changed routing, arithmetic precision and drafting. The speedup comes
with different output, and this timing comparison doesn't measure answer quality.

### Reproduce the comparison

Follow the setup for [Nano](../README.md#chat-with-nano) or
[Flash](../README.md#chat-with-flash). Unload any other instance of the model.
Run these commands from the repository root in the same shell.

```bash
swift build --package-path swift -c release
cli=swift/.build/release/chatporteur-swift
prompt='Explain how a mixture of experts model chooses which weights to read for each token.'
```

For [Nano oQ2e-mtp](https://huggingface.co/dsif2012/NemoChonk-Nano-95B-A7B-Preview-oQ2e-mtp/tree/580a22731cc70e0076251d57ccf13ba14d648d85), run both modes in sequence.

```bash
"$cli" generate models/nemochonk-nano-oq2e --max-context 16384 \
  --prompt "$prompt" --effort medium --max-tokens 128 --warmup --modes baseline,opt
```

For [Flash oQh2](https://huggingface.co/MrKingLollipop/NemoChonk-Flash-422B-A24B-MLX-oQh2),
`generate` finds the embedded `packed_experts/manifest.json`. The early-layer
boost gives the first layers more cache space, as in the Mac app.

```bash
"$cli" generate models/nemochonk-flash-oqh2 --ram-budget 32 --early-boost 1.5 \
  --max-context 16384 --prompt "$prompt" --effort medium --max-tokens 128 \
  --warmup --modes baseline,opt

"$cli" generate models/nemochonk-flash-oqh2 --ram-budget 32 --early-boost 1.5 \
  --max-context 16384 --prompt "$prompt" --effort medium --max-tokens 128 \
  --warmup --modes opt --flash-turbo
```

Each process warms up with 16 tokens. The paired commands run serial first,
then speculative in the same process, so the second pass can benefit from a
warm cache. The CLI compares all generated IDs and reports the first mismatch.
Turbo runs separately. Its first differing ID was visible in the printed prefix.

Throughput depends on the prompt, cache state, SSD and system load. For example,
an earlier Nano run with the default 8,192-token context measured 37.3 tok/s
serial and 47.2 tok/s speculative. To see the spread, repeat the commands in
separate processes. The CLI's `--repeat` option reports the fastest run.

### Test a second turn

```bash
swift/.build/release/chatporteur-swift generate models/nemochonk-nano-oq2e \
  --prompt 'Explain mixture of experts in three sentences.' \
  --turn2 'Which weights does the router select?' --max-tokens 256
```

Compare the cached token count, time to first token and token IDs for the hot and
cold second turns. A shared prefix saves prefill work. It doesn't make every
subsequent token faster.

## Python and MLX

These are earlier project measurements on an M4 Pro with 48 GB of memory,
MLX 0.32.5 and the Nano oQ2e-mtp checkpoint. Each preset ran in a fresh process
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

To share results, [open an issue](https://github.com/blaneart/chatporteur/issues/new)
with your chip, memory, OS, commit, checkpoint revision, command, decode rates and
parity result. Include the prompt only if it is safe to share.
