# How Chatporteur works

[Try Nano](../README.md#chat-with-nano) · [Try Flash](../README.md#chat-with-flash) · [Measured results](BENCHMARKS.md)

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

## Installing weights

The [catalog](../swift/Sources/ChatporteurAppCore/Downloads/CheckpointCatalog.swift)
pins repository revisions, file sizes and SHA-256 digests. Both models use the
same tokenizer. The [transfer code](../swift/Sources/ChatporteurAppCore/Downloads/CheckpointTransfer.swift)
saves partial responses to disk and requests the remaining bytes on resume.
The [installer](../swift/Sources/ChatporteurAppCore/Downloads/CheckpointInstaller.swift)
stages files beside the model library and moves the completed folder into place
after checking the weight index.

For Flash, the [native packer](../swift/Sources/ChatporteurCore/IO/FlashShardPacker.swift)
keeps adjacent shards until it has both halves of a layer. Each completed shard
has a resident file for its shared tensors, rotation signs or MTP weights.
The packer records the layer in the manifest before releasing the previous shard.
The final check accounts for every tensor in the original Hugging Face index.

## Streaming Flash from SSD

Nano can keep its text weights in 48 GB of unified memory. Flash uses a
different layout. The app and the [standalone packer](../scripts/stream_pack_flash_oqh2.py)
put about 87.8 GiB of expert weights into 36 layer files on the SSD.
The remaining 11.6 GiB includes the shared weights and prediction head.
The packed files are required for inference.

A [cache](../swift/Sources/ChatporteurCore/Cache/LFRUExpertCache.swift)
tracks both frequency and recency, and the [reader](../swift/Sources/ChatporteurCore/IO/PreadExpertStreamer.swift)
fetches missing experts from storage.
A lower memory budget can mean more reads and lower throughput. Measure the
cache hit rate and I/O time in the inspector before comparing settings.

Flash Turbo changes which experts the model selects. During warm decode it
can restrict routing to resident experts, reduce the number of experts per
token and share selections across positions. This saves SSD reads, but the
generated text can change even at temperature zero.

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
  published the Nano checkpoint. [MrKingLollipop](https://huggingface.co/MrKingLollipop/NemoChonk-Flash-422B-A24B-MLX-oQh2)
  published the Flash oQh2 checkpoint.
- [TurboFieldfare](https://github.com/drumih/turbo-fieldfare) inspired the direct
  expert reads, app telemetry and presentation. [Colibrì](https://github.com/JustVugg/colibri) informed the expert cache
  policy and ARM64 argmax implementation.
- The Python implementation adapts routing, KV compression, bit-plane experts,
  native helpers and cache techniques from `loop-engine`. The drafting and
  benchmarking code also draws on [Yukon’s MLX.fast](https://yukon.org/mlxfast).
- [oMLX](https://github.com/jundot/omlx) informed the Metal projection kernels
  and expert residency work. The separate Python runtime uses
  [MLX](https://github.com/ml-explore/mlx) and [MLX LM](https://github.com/ml-explore/mlx-lm).
