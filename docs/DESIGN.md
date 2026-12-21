# How Chatporteur works

[Try Nano](../README.md#chat-with-nano) · [Measured results](BENCHMARKS.md)

## Where the bandwidth goes

The Nano checkpoint has 28 mixture-of-experts layers. Each selects 10 of 512
routed experts per token. Packing those experts into 2-bit weights makes the
95B model fit on a 48 GB Mac, but it changes where the next optimization pays off.

```bash
swift/.build/release/chatporteur-swift inspect models/nemochonk-nano-oq2e
```

The [inspector](../swift/Sources/ChatporteurCLI/main.swift) reads the tensor headers
and estimates how many bytes of weights one serial decode step needs.

| Component | Calculation | Estimated GB/token |
| --- | --- | ---: |
| Dense weights, excluding token embedding and output head | All layers | 3.655 |
| Routed experts | 28.186 GB × 10 / 512 | 0.551 |
| Output head | 262,144 vocabulary entries | 0.856 |
| Total | Before rounding | **5.061** |

These decimal GB figures estimate weight reads. They exclude activations, KV
cache traffic and draft work. They are not hardware counter measurements.

## One speculative round

1. **Draft.** The model's multi-token prediction (MTP) head proposes a short
   continuation. When the prompt repeats, the [n-gram drafter](../swift/Sources/ChatporteurCore/Model/SeamAwareNgramDrafter.swift)
   can instead propose tokens from the earlier occurrence.
2. **Verify.** The [engine](../swift/Sources/ChatporteurCore/Model/MistralEngine.swift)
   evaluates several positions together. That lets those positions share reads
   of the dense weights and output head.
3. **Commit.** In greedy mode, keep the matching prefix and the target model's
   next token. If a proposal fails, restore the state at the accepted boundary.
   The [generation loop](../swift/Sources/ChatporteurCore/Model/Generation.swift)
   tracks acceptance and adjusts how much to draft.

Nano mixes 32 Gated DeltaProduct layers with eight multi-query attention layers.
Rolling back a draft therefore requires restoring recurrent state as well as
the attention cache. The [Metal kernels](../swift/Sources/ChatporteurCore/Metal/MistralShaders.metal)
handle the recurrent updates, quantized projections and expert reductions.
Across turns, the [session cache](../swift/Sources/ChatporteurCore/Cache/HotSessionCache.swift)
can reuse a matching token prefix.

## Working with less memory

The default path keeps the text model in unified memory. The experimental
streaming path packs expert records on disk. A [cache](../swift/Sources/ChatporteurCore/Cache/LFRUExpertCache.swift)
tracks both frequency and recency, and the [reader](../swift/Sources/ChatporteurCore/IO/PreadExpertStreamer.swift)
fetches missing experts from storage. Packing consumes additional disk space.
A lower memory budget can mean more reads and lower throughput. Measure the
cache hit rate and I/O time in the inspector before comparing settings.

## Tests

```bash
swift test --package-path swift
# With the Nano checkpoint in models/nemochonk-nano-oq2e
CHATPORTEUR_REAL_MODEL_TESTS=1 swift test --package-path swift --filter RealCheckpointTests
```

The full checkpoint test compares greedy token IDs against stored Python
reference sequences with MTP on and off. Tests that need missing model files
are skipped. The [MLX guide](MLX.md) covers the separate Python suite.

## Credits

- Mistral AI created [NemoChonk Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
  [dsif2012](https://huggingface.co/dsif2012/NemoChonk-Nano-95B-A7B-Preview-oQ2e-mtp)
  published the quantized checkpoint used here.
- [TurboFieldfare](https://github.com/drumih/turbo-fieldfare) inspired the direct
  expert reads, app telemetry and presentation. [Colibrì](https://github.com/JustVugg/colibri) informed the expert cache
  policy and ARM64 argmax implementation.
- The Python implementation adapts routing, KV compression, bit-plane experts,
  native helpers and cache techniques from `loop-engine`. The drafting and
  benchmarking code also draws on [Yukon’s MLX.fast](https://yukon.org/mlxfast).
- [oMLX](https://github.com/jundot/omlx) informed the Metal projection kernels
  and expert residency work. The separate Python runtime uses
  [MLX](https://github.com/ml-explore/mlx) and [MLX LM](https://github.com/ml-explore/mlx-lm).
