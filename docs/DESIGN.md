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

Two exact kernel families target the main terms in that table without changing
greedy outputs:

- **Certified exact verify output head (0.856 GB/step on Nano).** During greedy
  verification (`M = 1..8`), [`CertifiedVerifyHead`](../swift/Sources/ChatporteurCore/Model/MistralEngine.swift)
  and the `lm_head_cert_*` kernels in [MistralShaders.metal](../swift/Sources/ChatporteurCore/Metal/MistralShaders.metal)
  avoid reading all 262,144 rows at full precision. For Nano's 8-bit head, load
  setup builds a 453 MB mean-centered 4-bit MSE-refit proxy; for Flash's 4-bit
  head, it reuses the existing weights with only 0.52 MB of per-row L2 error
  norms (`‖w_exact − w_low‖₂`). A single-command-buffer 5-pass pipeline scores
  the proxy, computes conservative Cauchy–Schwarz upper and lower bounds (with
  FP32 rounding slack), tightens the threshold with an exact Pass-1b evaluation
  of the proxy top-1 token, filters out provably beaten rows, and rescores only
  the survivors exactly — automatically falling back to full FP32 rescoring on
  candidate overflow, NaN, or `|x| > 65,000`. Lowest-index tie-breaking is
  preserved, keeping greedy selection mathematically bit-exact.

  Sampling uses the same bounds. With `min_p` 0.005 at temperature 1, a token can
  only be sampled if its logit is within ln(200) ≈ 5.3 of the top one, so the
  filter keeps every row that might be, and the CPU samples from their exact
  logits. The random numbers come from the seed, the position in the reply and the
  token ID (Gumbel noise), and a drafted token is kept exactly when it equals the
  sampled one. The draft layer adds the same noise to its own logits, so its
  guesses follow the sampled reply and not the likeliest one.
  So drafting doesn't change the distribution, and a seed gives the same reply
  with or without it (barring a last-bit rounding tie). A range above 8 logits or
  a repetition penalty falls back to full logits.
- **Pure IEEE FP32 `simdgroup_matrix` projections (dense 8-bit and 2-bit MoE).**
  Multi-row verification and prefill dispatch transposed-fragment
  `simdgroup_matrix<float, 8, 8>` kernels (`affine_qmm_q8_m8_f32_sg`,
  `affine2_w1_fast_f32_sg`, `affine2_w2_fast_f32_sg` in
  [MistralShaders.metal](../swift/Sources/ChatporteurCore/Metal/MistralShaders.metal),
  wired in [WeightStore.swift](../swift/Sources/ChatporteurCore/Model/WeightStore.swift))
  using 1.5 KB of threadgroup memory and zero threadgroup barriers in the
  K-loop, preserving strict IEEE FP32 accumulation.
- **Long prompt chunks (resident experts).** A prompt is read 256 tokens at a
  time, in whole blocks of 32. The longer the chunk, the more of its tokens share
  an expert: the GPU sorts the chunk's expert slots, cuts them into tiles of up
  to 24 and decodes an expert's weights once per tile (`affine2_w1_tiles`,
  `affine2_w2_tiles`). These kernels always add in the same order, so a
  256-token chunk leaves exactly the bits that eight 32-token chunks leave.
  `EngineOptions.prefillChunkRows` sets the size. Verify blocks stay at 32 rows.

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
can reuse a matching token prefix. With the optional
[disk cache](../swift/Sources/ChatporteurCore/Cache/DiskSessionStore.swift) on,
it takes whichever saved prefix is longer, in memory or on the SSD. Saved
sessions are filed under a fingerprint of the learned weights, so another
revision of the same model never picks them up. The fingerprint includes the
change time of each weight file, which can't be set back like its modification
date. exFAT volumes don't record one, so sessions of a model stored there are not
reused after a restart. Clearing the disk cache or switching it on also covers
chats still held in memory: they are saved only if you continue them.

The app and `serve` can share the folder. They lock it while updating its
manifest. When either one clears the cache, the manifest gets a new epoch, so the
other one doesn't save its earlier chats again either. The size limit is stored
in the manifest and applies to the total. The last one set counts, whether it
comes from the app's slider or from `--disk-cache-gb`.

On disk, full pages of the attention cache go into page files that later turns of
the same chat refer to, so each save writes only the new part. The latest turn
replaces earlier ones. Loading maps the files instead of copying them first.
Deleting a chat in the app deletes its saved sessions, and switching the disk
cache off deletes all of them.

- **Fused in-register GDP replay and ping-pong state.** Recurrent Gated
  DeltaProduct layers (`gdp_t1_impl` and `gdp_conv1d_silu` in
  [MistralShaders.metal](../swift/Sources/ChatporteurCore/Metal/MistralShaders.metal))
  ping-pong `(state, snapshot)` buffers so verification never writes both
  matrices, replay accepted prefix tokens in registers from the previous pass's
  saved convolution and decay outputs, fold convolution-state rollback directly
  into `gdp_conv1d_silu`, and support a read-only discard mode (`store=5`) for
  single-shot self-speculative drafting with zero state-copy overhead.
- **Single-command-buffer Eagle-2 tree drafting on 4-bit and 8-bit heads.**
  Both Nano (8-bit head, `lm_head_rescore_q8_top2`) and Flash drafting (4-bit
  head, `lm_head_rescore_q4_top2` → `lm_head_stage2_top2`) can draft a
  two-branch speculative tree (default `2+1`, verifying four positions per
  round) and verify it in one fused Metal command buffer, paired with EMA
  sleep-then-spin completion waits in
  [MetalContext.swift](../swift/Sources/ChatporteurCore/Metal/MetalContext.swift).
- **Zero-sync long-context attention.** Multi-query attention layers replace
  per-layer CPU top-K syncs with a deterministic GPU radix top-K kernel
  (`indexer_topk_radix`, exact lowest-index tie-breaking in ascending key order)
  and a split-K `simdgroup_matrix` decode kernel (`mqa_sparse_sdpa_sg_splitk` +
  `mqa_sdpa_splitk_reduce`) that shares KV loads across 16 query heads for
  `T = 1..3`.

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
keeps recently used experts in RAM, and the [reader](../swift/Sources/ChatporteurCore/IO/PreadExpertStreamer.swift)
fetches missing ones from storage. If a read fails, the reply stops with an
error and the affected cache slots are emptied, so the next request reads those
experts again.

An expert's score counts the rounds that used it, and a use counts 2% less with
every round that passes. Every expert read from the SSD takes the slot with the
lowest score. Making new experts earn their place looks safer but reads far
more: under an earlier rule, 95% of the experts read during a reply were dropped,
and many were read again a few rounds later. In standard Flash the cache never
changes which experts a token uses, only how often they are read.
[Measurements](BENCHMARKS.md#expert-cache-policy) compare the two rules.

Flash shares a 104-slot staging buffer for incoming reads across the 36 layers,
and processes cold prompt chunks in 32-row waves (`planResolveWaves`) so large
miss batches stay batched rather than falling back to serial 1-row reads. The
planner reserves space for non-streamed weights, the context cache, scratch
memory and at least 16 hot slots per layer. It rejects a budget that cannot fit
those allocations before copying checkpoint weights. The budget is a planning
target. Other apps, system services and additional Metal allocations also need
memory.

The context cache uses the format Mistral runs these models with. The main
attention layers store keys, values and indexer keys as
[FP8 rows](../swift/Sources/ChatporteurCore/Metal/FP8Cache.swift): one byte per
value and a power-of-two scale for every 128 values. The indexer's queries are
rounded the same way. The MTP layer, which only drafts, keeps FP32 rows. Nano
needs 7,840 bytes per token, against 23,040 with FP32 everywhere, or 0.96 GiB
instead of 2.81 at 131,072 tokens. Mistral's configuration asks for this in
`params.json`; converted checkpoints drop the flag, so the engine goes by the
shape of the rows. Saved conversations record the format, and files with FP32
rows are not reused. `--fp32-cache` on the command line keeps FP32 rows for
comparisons.

macOS protects the model's memory only while the GPU uses it. A few seconds
later it may compress the model or write parts of it to the SSD to make room. On
a 48 GB Mac, Nano's first reply after a dictation took 19 to 136 seconds because
of that. The app now [touches the model](../swift/Sources/ChatporteurAppCore/Dictation/MemoryKeeper.swift)
twice a second during a dictation and for three minutes after a reply or a
dictation, and releases Voxtral after use when both barely fit. The same reply
then took 0.9 seconds.

The [context cache](../swift/Sources/ChatporteurCore/Cache/ContextRowBuffer.swift)
starts at 8,192 tokens and grows in steps of 8,192 up to the context window, so
a large window costs memory only in long conversations. A much shorter
conversation shrinks it again. Growing copies the stored values unchanged and
happens between GPU passes. Resident Nano therefore defaults to a 131,072-token
window. Users can raise it to the 1,048,576 tokens the models support. Before each
reply the engine works out how many tokens still fit in the GPU memory macOS
recommends, keeping up to 1 GiB free for buffers that replies allocate. It ends
the reply there, because replies slow down close to that limit and command
buffers fail before reaching it. Streamed models still reserve the whole window out of their RAM
budget and default to 32,768. Saved conversation snapshots share a fixed memory limit,
so a larger window doesn't multiply their size.

For Nano, packing all 28 layers writes about 26.25 GiB alongside the original
checkpoint. The writer checks the target volume first. Only the original Nano
checkpoint can regenerate its cache. Flash stores the experts themselves in
`packed_experts/`, so the app disables cache deletion for Flash.

Before a pack replaces the checkpoint's own experts, the engine
[compares the two](../swift/Sources/ChatporteurCore/IO/CheckpointIdentity.swift)
and refuses a pack made from other weights. Samples of up to 64 experts per layer
find a pack of another model at once. They can miss a change to a few experts, so
`verified.json` in the pack folder records the size and times of the files that
matched, and a digest of what the manifest said about them. If any of these
changed, or the pack is older than this record, the affected layers are compared
byte for byte at the next load. The manifest itself is
[checked first](../swift/Sources/ChatporteurCore/IO/PackValidation.swift), every
time: dimensions must be the model's, and segments, record sizes and expert
offsets must be exactly what the packers write. Pruned Flash records also state
which rows they hold, which has to agree with their size in the manifest. Flash
has no second copy to compare with, so its pack must be the `packed_experts/`
folder inside the model folder (a symbolic link works) or name that model folder
as its source. The samples and the fingerprint add 0.1 to 0.2 seconds to loading.

Packing again after the checkpoint changed first deletes the outdated layer
files, so the new pack fits where the old one was. If it is cancelled before the
first new layer is done, no pack is left, and the app asks for one again. A loaded
model keeps the files it reads from open, and macOS frees their space only when
it is unloaded. The packer doesn't count on that space, and says so if it is short.

A lower memory budget can mean more reads and lower throughput. Measure the
cache hit rate and I/O time in the inspector before comparing settings.

### Self-speculative prefetching (default on Flash)

Plain MTP drafting previously slowed exact Flash from 7.0 to 6.1 tokens/s
because each unpredicted draft position triggered fresh SSD stalls during
verification. Standard Flash now enables **self-speculative prefetching** by
default ([SelfSpecPrefetcher.swift](../swift/Sources/ChatporteurCore/Cache/SelfSpecPrefetcher.swift),
[PreadExpertStreamer.swift](../swift/Sources/ChatporteurCore/IO/PreadExpertStreamer.swift),
[MistralEngine.swift](../swift/Sources/ChatporteurCore/Model/MistralEngine.swift)):

1. **Resident-only draft pass.** Seeded by MTP, the engine runs an approximate
   draft pass of up to four steps using only weights already in RAM (~85–88 ms
   per round, zero SSD reads, read-only GDP `store=5` with no state snapshot
   copy). Because it shares the 422B dense weights and resident experts, it
   averages ~80–83% acceptance (~3.0 tokens/round) while predicting the exact
   router misses at every MoE layer.
2. **Overlapped NVMe prefetching.** At four checkpoints spread across the draft
   pass, [SelfSpecPrefetcher.swift](../swift/Sources/ChatporteurCore/Cache/SelfSpecPrefetcher.swift)
   streams predicted missing experts in the background with chunked,
   page-aligned `pread(2)` (1 MiB chunks for batches of 6+, two-half splits for
   smaller batches) into Region B of the 104-slot shared staging slab. Urgent
   verification I/O preempts background prefetching via `setUrgentIO` so exact
   verification never waits behind speculative reads.
3. **Exact verification.** The exact 422B model verifies the drafted sequence
   in one pass using all ten router choices per layer and the certified exact
   output head. On the 128-token benchmark, 97.4% of predicted misses are
   already resident when verification reaches their layer (`late=0`), raising
   warm exact decode from 7.0 to **9.5 tokens/s** (9.6 peak) and cutting total
   SSD reads on the 50-case quality suite by 178 GB with 100% bit-exact greedy
   parity. On cold launches, self-speculation activates once the cache reaches
   55% warmup, eliminating long serial warmup stretches.

### How Flash Turbo trades accuracy for speed

Turbo is [one preset](../swift/Sources/ChatporteurCore/Model/Generation.swift)
behind the CLI's `--flash-turbo`, kept for experiments. The app doesn't offer
it, because it is barely faster than standard Flash. Flash normally selects ten
experts per token in each MoE layer. Turbo uses fewer for the reply, and reads
less from the SSD as a result.

1. **Prompt.** All ten router choices, in FP32, exactly like standard Flash.
   The first reply token therefore matches standard Flash.
2. **Drafting.** The experts already in RAM propose up to four tokens, as in
   standard Flash. Drafts never reach the reply unchecked.
3. **Verification.** One FP32 pass decides every token. It ranks experts by
   router weight and keeps them until they cover 92% of the top-ten weight,
   with at least six. Missing experts are read from the SSD.

**The cache is not an input to verification.** The earlier preset let warm
decode choose only among resident experts. That was faster, but the same prompt
could give different answers depending on which prompts came before it. On a
cold launch it added 12 + 17 + 6 and got 33. Now a missing expert costs a read
and is never replaced by a weaker one.

Two details keep it that way:

- **FP32 verification.** The FP16 kernels take a different path when three or
  more rows share an expert. The number of rows depends on the drafts, and the
  drafts depend on the cache. FP32 also has two paths, and they can differ in
  the last bits, so a near tie between two tokens could in principle still flip.
  Standard speculative Flash has the same limit.
- **Follow-up turns.** Reply tokens are processed with fewer experts than prompt
  tokens. Turbo doesn't reuse that state on the next turn. It resumes from the
  snapshot taken near the end of the prompt and processes the reply again with
  all ten. Otherwise an answer could change after an app restart. Long replies
  make the next turn start more slowly than in standard Flash.

Switching the preset invalidates incompatible in-memory prefix snapshots and
live state. Expert weights remain loaded.

Turbo is still approximate. Dropping the lowest-ranked experts can change a
token, and later text then follows a different path. See the
[routing comparison](BENCHMARKS.md#flash-turbo-routing) for the measured cost.
The earlier cache-routed preset remains available through the `--zero-sync`
CLI flags as a benchmark control.

## Transcribing speech with Voxtral

`transcribe` runs [Voxtral Mini 4B Realtime](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) in its own
[engine](../swift/Sources/ChatporteurCore/Voxtral/VoxtralEngine.swift). In the app it powers
[dictation](../swift/Sources/ChatporteurAppCore/Dictation/Dictation.swift), which is off until you turn it on.

```bash
chatporteur-swift convert-voxtral <mistral download> models/voxtral
chatporteur-swift transcribe models/voxtral recording.m4a
```

A causal encoder turns every 80 ms of audio into one vector. The decoder adds that vector to the embedding of its last
token and emits one token, usually "nothing yet". Audio goes through in whole 80 ms blocks, so a recording gives the same
text however it was cut up. Neither model looks back further than its window: 15 s for the encoder, 11 minutes for the
decoder. The attention caches wrap around at that size.

- **Delay.** The text runs a fixed time behind the audio, 80 ms to 2.4 s. A longer delay is more accurate. `transcribe`
  uses 2.4 s, and `--delay 480` is Mistral's advice for live use.
- **Weights.** The converter keeps the audio encoder and the embedding, which is also the output head, at 8 bits and
  the decoder at 4, for 3.0 GiB. With 4 bits everywhere, French speech drifted into English more often at short delays.
- **Memory.** Voxtral has its own command queue and pins nothing. Next to Nano on a 48 GB Mac there isn't room to pin both.
- **Sharing the GPU.** When memory is tight, dictation takes the chat model's lock for every two seconds of audio, so it
  never runs beside a reply, an API request or the preparation of the next turn. The microphone keeps recording while
  it waits. With enough memory both run at once. The limit is an estimate, measured only on a 48 GB Mac.
- **Known issue.** On a 48 GB Mac, Nano's first reply after a dictation can start 20 to 40 seconds late.
- **Checks.** With the full-size weights, all seven sample clips of [voxtral.c](https://github.com/antirez/voxtral.c)
  give the same text as that program.

## Tests

```bash
swift test --package-path swift
# With the Nano checkpoint in models/nemochonk-nano-oq2e
CHATPORTEUR_REAL_MODEL_TESTS=1 swift test --package-path swift --filter RealCheckpointTests
```

The Swift suite compiles and validates all 197 Metal kernels across 224 unit
tests covering exact FP32 AMX projections, certified output-head bounds/ties/overflow
fallback, GDP ping-pong and rollback, GPU radix top-K, split-K MQA, FP16 MoE
intermediates, and synthetic speculative parity. The full checkpoint test
compares greedy token IDs against stored reference sequences with MTP on and
off. Tests that need missing model files are skipped. The Python quality grader
and Flash CLI packer tests can be run with `python3 -m pytest`.

## Related runtimes

Chatporteur focuses on single-user inference (with on-demand Pixtral vision
streaming on both Nano and Flash when sidecar vision weights are installed). The question behind
the Flash experiment is how much useful work can fit into a 32 GiB budget
when the routed weights alone occupy almost 88 GiB on disk.

- [TurboFieldfare](https://github.com/drumih/turbo-fieldfare) streams Gemma
  experts from SSD in Swift and Metal. Mistral adds a challenge for speculative
  decoding here. A rejected draft requires rolling back recurrent state as
  well as attention history.
- [ds4](https://github.com/antirez/ds4/blob/main/docs/MODELS.md) also supports
  SSD streaming for Mistral, using GGUF. [Sushi](https://github.com/beamivalice/sushi)
  documents its own weight formats and quantization evaluations. Compare the
  checkpoint formats, included tensors and supported inputs before comparing
  disk sizes.
- [oMLX](https://github.com/jundot/omlx) supports serving multiple requests
  and caching prompts. Prompt reuse saves work for a repeated conversation
  prefix. Chatporteur's expert cache also helps unrelated prompts when the
  router picks the same experts.

The [measurements here](BENCHMARKS.md) cover Chatporteur only. We haven't
run a head-to-head speed or quality comparison with these projects.

## Credits

- Mistral AI created [NemoChonk Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
  [dsif2012](https://huggingface.co/dsif2012/NemoChonk-Nano-95B-A7B-Preview-oQ2e-mtp)
  published the Nano checkpoint. [MrKingLollipop](https://huggingface.co/MrKingLollipop/NemoChonk-Flash-422B-A24B-MLX-oQh2)
  published the Flash oQh2 checkpoint.
- [TurboFieldfare](https://github.com/drumih/turbo-fieldfare) inspired the direct
  expert reads, app telemetry and presentation. [Colibrì](https://github.com/JustVugg/colibri) informed the expert cache
  policy and ARM64 argmax implementation.
- Early routing and cache design drew on `loop-engine`, and speculative
  n-gram drafting draws on [Yukon’s MLX.fast](https://yukon.org/mlxfast).
- [voxtral.c](https://github.com/antirez/voxtral.c) documents Voxtral's inference. The engine here follows its padding
  and decoding schedule and is checked against its output.
- [oMLX](https://github.com/jundot/omlx) informed the Metal projection kernels
  and expert residency work.
