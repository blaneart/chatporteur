# Benchmarks

[Quick start](../README.md#try-it) · [How it works](DESIGN.md) · [Local API](SERVER.md)

Everything here ran on one Mac: an M4 Pro with 48 GB of memory, macOS 27.2.1 and Swift
6.4.2. Nano ran in memory. Flash streamed its experts from the internal SSD with a 32 GiB
budget.

These are small tests: 100 questions from public benchmarks, and 102 prompts I wrote
myself. They don't replace full benchmarks such as GPQA or SWE-bench, and I haven't run
any of those. Unless a section says otherwise, the numbers are from 25 December 2026, on the
code for 0.3.0 with no other apps running.

Flash's saved replies are from just before it began to read prompts in longer chunks. With that
change, 96 of its replies to my 102 prompts are the same word for word, and the same 76 pass.

## Quality

### Public tests

100 questions from three public tests, the same ones for both models. They reasoned first,
with the app's default limits: 12,288 tokens to think and 16,384 for the whole reply.

| | Nano | Flash |
| --- | ---: | ---: |
| [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro), knowledge and reasoning | 32/40 | 33/40 |
| [HumanEval+](https://huggingface.co/datasets/evalplus/humanevalplus), coding | 36/40 | 37/40 |
| [IFEval](https://huggingface.co/datasets/google/IFEval), following instructions | 19/20 | 19/20 |
| **All** | **87/100** | **89/100** |
| Median time per answer | 17 s | 114 s |
| Whole run | 47 min | 5 h 20 min |

**That's a tie.** The models only disagreed on four questions: Flash got three that Nano
missed, and Nano got one that Flash missed. Nano gets there about seven times faster, so
it's the one to start with.

- **The samples are small.** With 40 questions, 32 right could mean anything from 65% to 90%
  on the full test. Don't compare these scores with a leaderboard.
- **The test may be too easy to separate them.** Ten questions beat both models, and at least
  two of those are faulty: one gives a wrong example, and one has an answer key I can't
  reproduce. I haven't tried harder work, where a bigger model usually helps more.
- **Nobody picked the questions.** A fixed shuffle chose them before either model ran.
- Other apps were open during this run, so the times are rough. The scores don't depend on
  that.

All the [replies](../benchmarks/results/final/public/) are saved.

### My own prompts

I rerun these 102 prompts to catch something that broke. Nano still passes
**81** of them, and Flash went from 74 to **76**:

| | Short | Extra short | Long | All |
| --- | ---: | ---: | ---: | ---: |
| Nano | 36/50 | 34/40 | 11/12 | **81/102** |
| Flash | 33/50 | 35/40 | 8/12 | **76/102** |

The new replies are in [final](../benchmarks/results/final/). The next sections are from
earlier builds, which also ran Flash Turbo, so their numbers differ a little.

### Short answers

[50 prompts](../benchmarks/quality_cases.py) with one correct answer each, reasoning off,
64 tokens at most:

| | Math | JSON | Code | Format | History | Passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Nano](https://github.com/blaneart/chatporteur/blob/dev/benchmarks/results/nano.jsonl) | 5 | 7 | 10 | 6 | 8 | **36/50** |
| [Flash](https://github.com/blaneart/chatporteur/blob/dev/benchmarks/results/flash.jsonl) | 4 | 7 | 7 | 5 | 7 | **30/50** |
| [Flash Turbo](https://github.com/blaneart/chatporteur/blob/dev/benchmarks/results/turbo.jsonl) | 4 | 7 | 7 | 5 | 7 | **30/50** |

| Median | First text | Finished | Read from SSD |
| --- | ---: | ---: | ---: |
| Nano | 0.19 s | 0.27 s | 0 GB |
| Flash | 3.20 s | 3.76 s | 14.52 GB |
| Flash Turbo | 3.28 s | 3.80 s | 14.44 GB |

The grading is strict. Flash worked out 9,798 correctly in one prompt, but it printed the
equation too, so it failed. Hitting the 64-token limit also counts as a fail, which
happened to Flash three times and never to Nano. In code prompts, the model writes one
expression that has to pass three tests.

Loading isn't included in the times. It took about 20 seconds for Nano and 9 for Flash.
At most, Nano used 34.80 GiB of GPU memory and Flash 31.05 GiB.

### Long answers

[Twelve prompts](../benchmarks/longform_cases.py) with reasoning on and up to 512 tokens:

| | Math | Code | Facts | Passed | Total time | Read from SSD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Nano](https://github.com/blaneart/chatporteur/blob/dev/benchmarks/results/nano-longform.jsonl) | 4/5 | 4/4 | 3/3 | **11/12** | 56 s | 0 GB |
| [Flash](https://github.com/blaneart/chatporteur/blob/dev/benchmarks/results/flash-longform.jsonl) | 5/5 | 3/4 | 1/3 | **9/12** | 611 s | 2,417 GB |
| [Flash Turbo](https://github.com/blaneart/chatporteur/blob/dev/benchmarks/results/turbo-longform.jsonl) | 5/5 | 3/4 | 1/3 | **9/12** | 559 s | 2,227 GB |

Nano's one miss ran out of tokens before it answered. Flash got two facts wrong: it said
hafnium is element 71 and misdated the Treaty of Tordesillas.

**Why does the bigger model score lower?** On the short prompts, it's mostly formatting. By
my count, 11 of Flash's 20 misses had the right answer in the wrong form, against 4 of
Nano's 14. The test also forces the models to skip reasoning, which Mistral doesn't offer,
and Flash sometimes thinks out loud in its answer instead.

The wrong facts are in the compressed model I use, not in my engine. I ran the same
weights through the [publisher's code](https://huggingface.co/MrKingLollipop/NemoChonk-Flash-422B-A24B-MLX-oQh2),
set to 32-bit precision like mine. It picked the same token as my engine at 3,364 of 3,366
places in the long answers, wrong facts included, and the same first token on 90 of 90 short
prompts. Heavy compression is the likely cause, but I haven't tested the original Flash to
confirm it.

### Greedy or sampled?

Chatporteur always picks the likeliest token by default. The model cards recommend
sampling instead, with temperature 1.0 and `min_p` 0.005. I tried both on Nano:

| | Greedy | Sampled, average | Sampled, range | Runs |
| --- | ---: | ---: | ---: | ---: |
| Long answers, reasoning on | 11/12 | 11.4/12 | 11 to 12 | 5 |
| Short answers, reasoning off | 36/50 | 28.8/50 | 23 to 33 | 20 |

With reasoning on, sampling does just as well. Without it, one unlucky token can spoil a
short, exact answer.

### Flash Turbo

[Turbo](DESIGN.md#flash-turbo) uses fewer experts for each token of the reply. Over 90
short prompts it scored the same as Flash, 65, and gave the same answer 83 times. On long
answers it saved about 9% of the time, though 11 of the 12 replies were worded differently.

What's cached doesn't change its answers. I ran 62 prompts forwards and backwards, and got
the same tokens every time.

That wasn't true of older versions, which only used experts that were already in memory.
The last one was much faster, but it passed just 4 of the 12 long prompts. It also added
12 + 17 + 6 and got 33 on a fresh start. The raw results for all three are in
[the archive](https://github.com/blaneart/chatporteur/tree/dev/benchmarks/results), as `resident`, `prior` and `previous`.

### How much does 2-bit cost Nano?

The Nano I use stores its experts in 2 bits. Mistral's own are 4-bit. Passes can't show the
difference clearly: the 4-bit model gets 85 of 102 prompts and mine gets 81, which could be
chance.

So I also compared their predictions token by token, over 71 documents and 30,712 tokens.
KL measures how far apart they are, and 0 means identical. Brackets show 95% intervals.

| Text | Mean KL (nats) | Same top token | Perplexity, 4-bit | Perplexity, 2-bit |
| --- | ---: | ---: | ---: | ---: |
| French prose | 0.293 [0.260, 0.329] | 75.3% | 6.05 | 7.64 |
| English prose | 0.282 [0.237, 0.327] | 75.6% | 6.37 | 8.55 |
| Chat | 0.245 [0.182, 0.303] | 83.2% | 1.82 | 2.30 |
| Code | 0.160 [0.122, 0.206] | 89.1% | 2.26 | 2.60 |
| Long documents | 0.138 [0.057, 0.222] | 87.9% | 2.59 | 2.94 |
| Tool calls | 0.084 [0.062, 0.113] | 91.4% | 2.35 | 2.33 |
| Maths | 0.074 [0.055, 0.097] | 91.5% | 2.04 | 2.18 |
| **All** | **0.187 [0.167, 0.208]** | **84.8%** | 2.93 | 3.46 |

So 2-bit experts cost the most in prose and the least in maths and tool calls. Before you
read too much into it:

- KL doesn't tell you whether a changed token makes a reply worse.
- Only the experts differ here. Both versions share the same compressed output head, so
  its error doesn't show up.
- The 4-bit model wrote the chat replies, which favors it there.
- KL depends a lot on the text, so don't compare these numbers with other projects'.
- The set is small, and Claude wrote the prose, maths and tool calls.

**Checking an engine change.** Rerunning the same build gives exactly 0, and a harmless
change lands around 10⁻⁵. Moving the context to FP8 took the total from 0.1873 to 0.1879 and
didn't change the result of any of the 102 prompts.

## Speed

### Writing

Tokens per second on one 31-token prompt, writing 128 tokens. Median of five runs after a
warm-up, not counting the time to read the prompt:

| | Nano | Flash |
| --- | ---: | ---: |
| One token at a time | 38.1 | 7.5 |
| With speculative decoding (default) | **53.8** | **9.6** |

The gain depends on how predictable the text is. Over the 100 public questions, Nano averaged
58 tokens/s and Flash 8.7. The full output is in
[speed.txt](../benchmarks/results/final/speed.txt).

### Sharing weight reads across more tokens

On 26 December 2026 I compared two changes with the previous greedy path on
Nano 95B in memory on the M4 Pro. Each pair used the same prompt and loaded
model, with prefix reuse off. The table shows the mean percentage change in
request time, including prompt processing. All 10,553 generated token IDs
matched their paired controls.

| Change | Workload | Pairs | Full-model verification rounds | Request time |
| --- | --- | ---: | ---: | ---: |
| Widen the draft after four fully accepted rounds | Four structured outputs, five runs each | 20 | 955 → 830 | 8.26% lower |
| Same change | Six other prompts, one run each | 6 | 349 → 348 | 0.37% higher |
| Skip unused draft outputs | Three copy and edit prompts, ten runs each | 30 | 520 → 520 | 0.26% lower |
| Both changes | Twelve separate long-form prompts, capped at 160 tokens | 12 | 747 → 738 | 0.43% lower |

Counting and listing squares benefited most. CSV and JSON improved less.
The differences below 1% are small compared with the timing variation.
Verification rounds count passes through the model, not measured memory traffic.

### Time to answer

Median over the 50 short prompts, with reasoning off and the model loaded:

| | First text | Finished |
| --- | ---: | ---: |
| Nano | 0.22 s | 0.30 s |
| Flash | 3.08 s | 3.89 s |

### Reading

About three pages of text, 2,269 tokens for Nano and 2,345 for Flash:

| | Time | Tokens per second |
| --- | ---: | ---: |
| Nano | **6.3 s** | 358 |
| Flash | **45.4 s** | 52 |

**Flash is slow with long text**, because the experts have to come from the SSD. It used to be
much slower. Reading more tokens at once means loading each expert fewer times. The same
prompt, one run each:

| Tokens at a time | Time | Read from the SSD |
| --- | ---: | ---: |
| 32 (before) | 193.1 s | 804 GB |
| 256 | 87.9 s | 360 GB |
| 512 | 64.8 s | 250 GB |
| 1,024 | 52.5 s | 181 GB |
| 1,024, two at a time (now) | **45.4 s** | 138 GB |

Every version wrote the same 48 tokens afterwards. The last two rows are from different builds: side
by side, reading in pairs took 45.4 s instead of 54. All this takes 1.4 GB more memory. If you
want to paste in a document, Nano is still the better choice.

### Images and dictation

Nano encodes a 1540×1540 image in about 17 s and a 1000×640 screenshot in 3.1 s. The app starts
as soon as you attach one. Dictation turned 15.5 s of computer-generated English speech into
text in 5.5 s, and got one word wrong: the app's name.

Speculative decoding gave the same 128 tokens here, but that isn't guaranteed. In a check of
ten 192-token Nano replies, nine matched and one split where two tokens were almost tied.

### Long prompts

These are from earlier builds. Nano, with a 2,847-token prompt and a 64-token reply:

| | Reading | Writing |
| --- | ---: | ---: |
| One token at a time | 41.22 s | 29.8 tokens/s |
| With speculative decoding | **12.15 s** | **59.2 tokens/s** |

Nano has since become faster at reading. It now takes in 256 tokens at once instead of 32,
which raised a 15,829-token prompt from 220.6 to **337.4 tokens/s**.

In my longest test, Nano read 139,888 tokens of this repository in 7 min 41 s and found all
three facts I'd hidden in them. I ran that once.

### Expert cache policy

Flash used to be picky about which experts it kept in memory. Now it keeps every expert it
reads and drops the one that's been least useful lately. The replies are the same, and they
come faster:

| 32 GiB budget | Before | After | SSD reads |
| --- | ---: | ---: | ---: |
| Four topics in a row | 5.7 tokens/s | **8.6 tokens/s** | 351 → 224 GB |
| One chat, five turns | 7.1 tokens/s | **8.3 tokens/s** | 481 → 379 GB |
| A prompt, first time | 5.4 tokens/s | **7.7 tokens/s** | 106 → 74 GB |
| The same prompt again | 8.8 tokens/s | **8.8 tokens/s** | 97 → 91 GB |

Each use of an expert counts 2% less with every round. In a simulation of 1,414 reply
tokens, that read the least from the SSD out of the rates I tried (1%, 2%, 5% and 10%).

The older Flash results under [Quality](#quality) were measured before this change. Rerunning
the 12 long prompts now takes 437 s instead of 611 s, and reads 1,488 GB instead of 2,417 GB.

### Nano from the SSD

This is for Macs where Nano doesn't fit in memory. All 28 expert layers were streamed with a
15.5 GiB budget. I sent six short prompts to the local API, up to 96 tokens each without
random sampling, and ran each version twice in alternating order.

| | 0.4.0 | 0.4.1 |
| --- | ---: | ---: |
| Writing | 11.2 tokens/s | 16.6 tokens/s |
| Including reading the prompt | 9.2 tokens/s | 13.3 tokens/s |

All replies were the same in both versions. This still ran on the 48 GB Mac, so a smaller
one may be slower. In memory, Nano is as fast as before.

## Run it yourself

You can grade my saved answers without any model. You only need Python 3.11 or newer, and
macOS for the long answers:

```bash
python3 benchmarks/quality.py --score benchmarks/results/final --mode nano --mode flash
python3 benchmarks/quality.py --score benchmarks/results/final --longform --mode nano --mode flash
```

The results from earlier builds, Turbo included, are on the
[`dev` branch](https://github.com/blaneart/chatporteur/tree/dev/benchmarks/results), an archive that no longer changes.

For the rest, [set up a model](../README.md#try-it), unload it in the app and build the CLI:

```bash
swift build --package-path swift -c release
```

**Quality.** Results go to `build/quality/`. If the app downloaded your models, replace
`models` with the folder that **Show in Finder** opens.

```bash
python3 benchmarks/quality.py --models models --mode nano
python3 benchmarks/quality.py --models models --mode nano --longform
```

Use `--mode flash` or `--mode turbo` for the others. `--validation` and `--transfer` run the
40 extra short prompts, `--reverse` runs a suite backwards, `--seeds 5` samples with five
seeds, and `--fresh json-01` repeats one prompt in new processes.

**Public tests.** Grading runs code written by the model, in a macOS sandbox without network
access. You can stop `run` and start it again:

```bash
uv venv build/public-tests/venv
uv pip install --python build/public-tests/venv numpy pyarrow nltk langdetect absl-py immutabledict
build/public-tests/venv/bin/python benchmarks/public.py fetch
build/public-tests/venv/bin/python benchmarks/public.py check
build/public-tests/venv/bin/python benchmarks/public.py run --mode nano
build/public-tests/venv/bin/python benchmarks/public.py score
```

To grade my saved replies instead, add `--out benchmarks/results/final/public` to `score`.

**Speed.** This runs five trials one token at a time, then five with speculative decoding:

```bash
swift/.build/release/chatporteur-swift generate models/nemochonk-nano-oq2e --max-context 16384 \
  --prompt 'Explain how a mixture of experts model chooses which weights to read for each token.' \
  --effort medium --max-tokens 128 --warmup --repeat 5 --modes baseline,opt
```

For Flash, use its folder and add `--ram-budget 32 --early-boost 1.5`. For Turbo, also add
`--flash-turbo` and use `--modes opt`.

**KL.** Record one model, then compare another with it. To test an engine change, record with
the old build and compare with the new one. Both commands stop after 12 minutes and continue
when you run them again.

```bash
swift/.build/release/chatporteur-swift record models/nemochonk-nano-mxfp4 --out build/kl/ref-native
swift/.build/release/chatporteur-swift compare models/nemochonk-nano-oq2e --ref build/kl/ref-native --out build/kl/2bit
```

The [texts](../benchmarks/compare_texts.jsonl) and the
[script that builds them](../benchmarks/compare_texts.py) are in the repository. The 4-bit Nano
comes from [another script](https://github.com/blaneart/chatporteur/blob/dev/scripts/pack_native_nano.py) in the archive.

### Nano's original weights

The app can also [install Nano as Mistral published it](DESIGN.md#nanos-original-weights). I
ran it on 26 December 2026 on the same 48 GB M4 Pro, with a 32 GiB budget. The first two rows are the median of
three runs of the speed prompt above, 128 tokens each. The last row is a single run.

| | Original | 2-bit |
| --- | ---: | ---: |
| One token at a time | 11.6 tokens/s | 38.1 tokens/s |
| With speculative decoding | 13.3 tokens/s | 52.9 tokens/s |
| Reading a 1,986-token prompt | 18 tokens/s (112 s) | not measured here |

About 137 of the 512 experts in each layer stayed in memory. Prompts were slow because the
engine read them only 8 tokens at a time with these experts, so it fetched 323 GB from the
SSD for that one.

It now reads up to 1,024 tokens at a time. On 27 December 2026 I ran a 1,902-token prompt
twice with each version, on the same Mac and with the same 32 GiB budget. About 200 experts
in each layer stay in memory now:

| | 8 tokens at a time | Up to 1,024 |
| --- | ---: | ---: |
| Reading the prompt | 79.7 and 82.4 s | 19.1 and 19.1 s |
| Read from the SSD, with a short reply | 189 and 197 GB | 63 and 70 GB |

Replies can be worded differently, because the numbers are added in another order. Over six
documents and 2,323 tokens, the mean KL between the two is 0.00027 nats, 99.7% of the top
tokens are the same, and so is the perplexity.

On 1 and 2 January 2027 I let the SSD read experts while the GPU works, and read two chunks
together. Same Mac and the same 1,902-token prompt. Writing is the median of three replies to
the speed prompt above:

| | Budget | 0.4.3 | 0.4.4 | Runs of each |
| --- | ---: | ---: | ---: | ---: |
| Reading 1,902 tokens | 32 GiB | 19.3 s | **11.5 s** | 2 |
| | 24 GiB | 22.8 s | **11.7 s** | 3 |
| Reading 7,470 tokens | 24 GiB | 75.6 s | **41.6 s** | 1 |
| Writing | 32 GiB | 19.6 tokens/s | **21.3 tokens/s** | 1 |
| | 28 GiB | 15.1 tokens/s | **17.0 tokens/s** | 1 |
| | 24 GiB | 11.5 tokens/s | **13.0 tokens/s** | 1 |

The 32 GiB runs had almost no other apps open. With my usual apps, loading the model at that
budget pushed some of them into swap. All replies have the same tokens as 0.4.3's. Over the
same six documents, the KL between the two versions is exactly 0.

I also compared its predictions with those of the older 4-bit Nano, which has the same
experts and 8-bit weights around them. Over seven chat documents and 2,544 tokens, the mean KL
is 0.0022 nats and 98.7% of the top tokens are the same. For the 2-bit Nano, the same documents
give 0.258 nats and 83.3%. That shows the files are converted correctly. It says nothing about
how much better the answers are.

## Share your results

Got a different Mac? [Open an issue](https://github.com/blaneart/chatporteur/issues/new) with
your chip, memory, macOS version, commit, model, command and speeds. Only include the prompt
if you're happy for others to see it.
