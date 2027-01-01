# How Chatporteur works

[Quick start](../README.md#try-it) · [Benchmarks](BENCHMARKS.md) · [Local API](SERVER.md)

Both models are mixtures of experts: each layer holds hundreds of small expert
networks, and a router picks ten of them for every token. So you need all the weights
nearby, but you only read a small part of them at a time.

Nano's weights fit in the memory of a 48 GB Mac. Flash's don't, so most of them stay on
the SSD. Everything below follows from those two facts.

## Where the time goes

Writing a token is mostly a matter of reading weights. Here's my estimate of what Nano
reads for each one:

| Part of the model | GB per token |
| --- | ---: |
| Shared weights | 3.655 |
| Output head, which scores all 262,144 possible tokens | 0.856 |
| Experts, 10 of 512 per layer | 0.551 |
| **Total** | **5.061** |

That's calculated from the file, not measured on the hardware. You can print it for your
own copy:

```bash
swift/.build/release/chatporteur-swift inspect models/nemochonk-nano-oq2e
```

The engine goes after it in three ways:

- **Skip most of the output head.** A small, rough copy of the head scores every token
  first. A Cauchy–Schwarz bound then shows which ones can't possibly win, and only the
  rest get an exact score. The winner is the same as with the full head. Sampling works
  this way too, with `min_p` deciding which tokens still matter.
- **Check several tokens at once.** Tokens that are processed together share the reads.
  That's what speculative decoding is for.
- **Read prompts in long chunks.** Nano reads 256 tokens at a time. The more tokens in a
  chunk, the more of them share an expert. The kernels always add in the same order, so
  the result is identical to shorter chunks, bit for bit. Flash reads 1,024 at a time, for
  [another reason](#streaming-flash-from-the-ssd).

The kernels are in [MistralShaders.metal](../swift/Sources/ChatporteurCore/Metal/MistralShaders.metal).

## Guess, check, keep

Speculative decoding runs in rounds:

1. **Guess.** A small prediction head that ships with the model (MTP) drafts the next few
   tokens. If the text repeats something from earlier, an
   [n-gram drafter](../swift/Sources/ChatporteurCore/Model/SeamAwareNgramDrafter.swift)
   copies from there instead.
2. **Check.** The full model checks all the guesses in one pass.
3. **Keep.** Correct guesses stay, along with the model's own next token. The rest is
   undone.

When Nano runs in memory with greedy decoding, it normally checks two guesses and
one alternate. After four rounds in a row where both guesses were correct, it checks
up to four guesses plus the alternate. This lets predictable sequences such as numbered
lists share more of the weight reads. A missed guess or a switch to prompt lookup
resets the streak. An explicit `--mtp-depth` disables this adjustment.

During prompt lookup and while reading intermediate prompt chunks, the prediction
head still saves its attention keys and values for later. It skips the attention
and feed-forward work that would produce an unused guess.

Undoing is the hard part. Most of the layers are recurrent, so they carry a running state
instead of a history you can cut short. The
[engine](../swift/Sources/ChatporteurCore/Model/MistralEngine.swift) keeps a snapshot and
replays the accepted tokens from it. The
[generation loop](../swift/Sources/ChatporteurCore/Model/Generation.swift) watches how many
guesses survive and adjusts how far to guess.

Does it change the reply? Rarely. Checking several tokens at once can shift the last bits
of a number, which matters only when two tokens are almost tied. When you sample, a seed
gives the same reply with or without drafting, apart from the same kind of tie.

## Streaming Flash from the SSD

Flash keeps 87.8 GiB of experts in 36 files, one per layer. The other 11.6 GiB, the
shared weights and the prediction head, stays in memory.

**The cache.** The [expert cache](../swift/Sources/ChatporteurCore/Cache/LFRUExpertCache.swift)
keeps the experts that are used most, and recent use counts for more. Every expert read
from the SSD goes in and replaces the one with the lowest score. I used to make new
experts earn their place, but most were thrown away and then read again a moment later.
Changing that made replies [up to 51% faster](BENCHMARKS.md#expert-cache-policy). In
standard Flash the cache only affects speed, never which experts are used.

**Nano from the SSD.** Nano's cached experts share a buffer with the slots for experts that
are needed only once. Most of those slots used to sit empty between tokens. Now ten per
layer are enough and the rest hold cached experts, in the same amount of memory. That made
short replies [about 45% faster](BENCHMARKS.md#nano-from-the-ssd), with the same text.

**Reading ahead.** Waiting for the SSD would eat up the gains from guessing, so the guess
does double duty. Flash drafts up to four tokens using only the experts already in memory.
That shows which experts the full check will probably need, and the
[prefetcher](../swift/Sources/ChatporteurCore/Cache/SelfSpecPrefetcher.swift) starts reading
them while the draft is still running. The full model then checks the draft with all ten
experts. In my test, 97.4% of the experts it predicted were there in time.

**Long prompts.** Each layer handles a whole chunk before the next one starts, and reads
every expert the chunk needs from the SSD just once. With 32 tokens at a time, a
2,345-token prompt read 804 GB, although all the experts together are only 94 GB. With
1,024 at a time, it reads 181 GB. Longer prompts are read two chunks at a time: both finish a
layer before the next one starts, and share the experts they have in common. That brings it
down to 138 GB. A pair takes up to about 40 seconds, so the engine checks for Stop between
layers. If you stop halfway, it goes back to where the pair began.

**The budget.** You choose how much memory streaming may use. The planner first sets aside
room for the shared weights, the conversation and working memory, and gives the rest to
the cache. If the budget is too small, it says so before loading anything. Smaller budgets
mean more reading and slower replies.

### Nano's original weights

Mistral publishes Nano with 4-bit (MXFP4) experts and everything else in 16 bits, 59 GiB in
four files. The app can [install that version](../swift/Sources/ChatporteurCore/IO/OriginalCheckpoint.swift)
too. It takes the files apart one at a time: experts go into the same kind of pack as
Flash's, and the other tensors only get new names or are joined. No weight is rounded.

About 11 GiB stays in memory, and the 44.6 GiB of experts are streamed. There is one
difference from Mistral's own runtime: it rounds some of the 16-bit weights to FP8 while it
runs, and this engine doesn't.

**The GPU and the SSD work at the same time.** The router picks a layer's experts before
attention runs, so the engine starts reading the missing ones right away and runs attention
and the shared expert meanwhile. The results are the same, bit for bit. The 2-bit Nano does
this too when it's streamed.

Prompts are read up to 1,024 tokens at a time and two chunks together, like Flash's. Each
layer loads every expert the pair needs once. First come the ones that go into the layer's
own slots. The rest pass through a small buffer that all layers share: while the GPU works
with one half of it, the SSD fills the other.

That buffer and the pairs take about 0.3 GB of the memory budget. If there's no room for
them, the engine reads one chunk at a time. If even that doesn't fit, it reads 8 tokens at a
time, which is [much slower](BENCHMARKS.md#nanos-original-weights).

### Flash Turbo

Turbo is an experiment behind the CLI's `--flash-turbo`. For each token of the reply, it
keeps the top experts until they cover 92% of the router's weight, with at least six. The
prompt still gets all ten.

It saves some reads, but it's barely faster than standard Flash and its replies can
differ, so the app doesn't offer it. An older version only used experts that were already
in memory. That was much faster, but the answer could depend on what you'd asked before.
[See the numbers](BENCHMARKS.md#flash-turbo).

## Remembering the conversation

**Context.** The attention history uses FP8, the format Mistral runs these models with.
Nano needs 7,840 bytes per token, or 0.96 GiB for 131,072 tokens. That's about a third of
what FP32 takes. The [context cache](../swift/Sources/ChatporteurCore/Cache/ContextRowBuffer.swift)
grows as the chat does, so a large window costs nothing until you fill it. Streamed models
are the exception: they reserve the whole window up front. Before each reply, the engine
works out how much still fits and stops there, because macOS fails GPU work that goes over
the limit.

**Next turn.** The [session cache](../swift/Sources/ChatporteurCore/Cache/HotSessionCache.swift)
keeps what was already read, so a follow-up only processes the new part. The optional
[disk cache](../swift/Sources/ChatporteurCore/Cache/DiskSessionStore.swift) does the same
after a restart. It checks that the weights haven't changed, and the app and `serve` can
share it. Chats aren't reused after a restart if the model is on an exFAT disk. Deleting a
chat in the app deletes its saved copy, and turning the disk cache off deletes them all.

**Images.** The app starts reading an image as soon as you attach it, while you're still
typing. That works because images come before the text of a message. On Nano, a 1000-pixel
screenshot takes about 6 seconds to read and a 1540×1540 image about 26. If that's done
before you send, the answer starts in about a second. If you send sooner, you only wait for
the rest.

If you remove the image, the model goes back to the conversation before it. An image you
never send isn't saved to the disk cache. Encoding needs up to 1 GiB of extra GPU memory,
so a very long chat steps out of GPU memory until it's done.

**Staying in memory.** macOS only protects the model while the GPU is using it. A few
seconds later, it may move parts of it to the SSD, and the next reply can take a minute or
more to start. So the app [touches the model](../swift/Sources/ChatporteurAppCore/Dictation/MemoryKeeper.swift)
twice a second during a dictation, and for three minutes after a reply or a dictation.

## Installing weights

The app pins every model to a [fixed version](../swift/Sources/ChatporteurAppCore/Downloads/CheckpointCatalog.swift)
and checks each file's SHA-256. Interrupted downloads
[continue where they stopped](../swift/Sources/ChatporteurAppCore/Downloads/CheckpointTransfer.swift),
and a model only appears in your library
[once it's complete](../swift/Sources/ChatporteurAppCore/Downloads/CheckpointInstaller.swift).

**Flash** is [repacked as it downloads](../swift/Sources/ChatporteurCore/IO/FlashShardPacker.swift),
so you never need room for two copies. That makes `packed_experts/` the only copy of its
experts.

**Nano** keeps its original file. If you pack its experts for streaming, that adds
26.25 GiB, and you can always make the pack again.

Every time a model loads, the engine checks that the pack
[has the right layout](../swift/Sources/ChatporteurCore/IO/PackValidation.swift) and
[belongs to that model](../swift/Sources/ChatporteurCore/IO/CheckpointIdentity.swift). It
refuses one made from other weights. Flash has no second copy to compare with, so its pack
has to be inside the model folder or name that folder as its source.

## Transcribing speech with Voxtral

Dictation runs [Voxtral Mini 4B Realtime](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602)
in its own [engine](../swift/Sources/ChatporteurCore/Voxtral/VoxtralEngine.swift). You can
use it from the terminal too:

```bash
swift/.build/release/chatporteur-swift convert-voxtral <mistral download> models/voxtral
swift/.build/release/chatporteur-swift transcribe models/voxtral recording.m4a
```

- **Delay.** Text appears a fixed time after the speech, from 80 ms to 2.4 s. Waiting
  longer is more accurate. `transcribe` uses 2.4 s, and Mistral suggests `--delay 480` for
  live use.
- **Size.** The converted model takes 3.0 GiB. The audio part stays at 8 bits, because at
  4 bits French speech drifted into English more often.
- **Next to a chat model.** When memory is tight, dictation and replies take turns on the
  GPU. The microphone keeps recording while it waits.

All seven sample clips of [voxtral.c](https://github.com/antirez/voxtral.c) give the same
text as that program.

## Tests

```bash
swift test --package-path swift
python3 -m pytest
```

Tests that need a model are skipped if you don't have it. With Nano in
`models/nemochonk-nano-oq2e`, you can also compare its replies with stored ones:

```bash
CHATPORTEUR_REAL_MODEL_TESTS=1 swift test --package-path swift --filter RealCheckpointTests
```

## Related runtimes

I haven't compared speed or quality with any of these.

- [TurboFieldfare](https://github.com/drumih/turbo-fieldfare) streams Gemma's experts from
  the SSD, also in Swift and Metal.
- [ds4](https://github.com/antirez/ds4/blob/main/docs/MODELS.md) streams Mistral from GGUF
  files.
- [Sushi](https://github.com/beamivalice/sushi) has its own weight formats and publishes
  quality tests for them.
- [oMLX](https://github.com/jundot/omlx) serves several requests at once and caches prompts.

## Credits

- [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) made the
  models. [dsif2012](https://huggingface.co/dsif2012/NemoChonk-Nano-95B-A7B-Preview-oQ2e-mtp)
  published the Nano version I use, and
  [MrKingLollipop](https://huggingface.co/MrKingLollipop/NemoChonk-Flash-422B-A24B-MLX-oQh2)
  the Flash one.
- [TurboFieldfare](https://github.com/drumih/turbo-fieldfare) inspired the direct SSD reads,
  the live inspector and how I present the project.
- [Colibrì](https://github.com/JustVugg/colibri) informed the expert cache and the ARM64
  argmax.
- [oMLX](https://github.com/jundot/omlx): the tiled attention kernels and the fast 4-bit
  kernels are adapted from its code, under Apache-2.0 (see [NOTICE](../NOTICE)). It also
  informed how experts are kept in memory.
- [Yukon’s MLX.fast](https://yukon.org/mlxfast) is behind the n-gram drafting.
- [voxtral.c](https://github.com/antirez/voxtral.c) documents how Voxtral runs. My engine
  follows its padding and decoding schedule.
