# Benchmarks

[Quick start](../README.md#try-it) · [Runtime design](DESIGN.md) · [Local API](SERVER.md)

The Swift measurements below come from one Apple M4 Pro with 48 GB of
unified memory, macOS 27.2.1 and Swift 6.4.2, built from source in release mode.
Nano oQ2e-mtp ran in memory with the certified exact output head and
1-command-buffer 2+1 speculative tree enabled by default (`--no-tree-mtp`,
`--no-certified-head` opt out). Flash oQh2 streamed experts from the internal
SSD with self-speculative prefetching and the certified exact output head
enabled by default (`--no-self-spec`, `--no-certified-head` opt out). Flash
Turbo is an experimental CLI preset (`--flash-turbo`) that the app doesn't
offer. Each mode and suite starts in a
separate process. Turbo was replaced on 2026-12-22. Three earlier presets
remain as controls, and all of them let cached experts affect the answer:

- **Cache-routed** (`resident`): the preset shipped until 2026-12-22.
- **Prior** (`prior`): guaranteed five experts per token in the prompt.
- **Original** (`previous`): also used a cross-token routing bonus.

Turbo and the long-form runs are from the current build. Nano, Flash and
control results for the short suites are from earlier builds, so compare their
answers with confidence and their times with care. Times vary with disk speed
and memory pressure.

## Short-answer quality

This is a local regression suite designed to catch visible errors in short,
checkable answers. It has 50 hand-specified cases, with ten cases in each
category. Each mode receives the same cases in the same order. Only the
case ID and messages are sent to the CLI. Expected answers stay in Python.

| Mode | Math | JSON | Code | Format | History | Total | Hit token cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Nano](../benchmarks/results/nano.jsonl) | 5 | 7 | 10 | 6 | 8 | **36/50** | 0 |
| [Flash](../benchmarks/results/flash.jsonl) | 4 | 7 | 7 | 5 | 7 | **30/50** | 3 |
| [Flash Turbo](../benchmarks/results/turbo.jsonl) | 4 | 7 | 7 | 5 | 7 | **30/50** | 3 |
| [Cache-routed Turbo](../benchmarks/results/resident.jsonl) | 4 | 7 | 7 | 5 | 7 | **30/50** | 3 |
| [Prior Turbo](../benchmarks/results/prior.jsonl) | 4 | 4 | 7 | 5 | 6 | **26/50** | 2 |
| [Original Turbo](../benchmarks/results/previous.jsonl) | 3 | 2 | 6 | 3 | 2 | **16/50** | 5 |

| Mode | Load | First request | Median of next 49 | Median first text | Median completion | Median expert reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nano | 19.57 s | 0.44 s | 0.27 s | 0.19 s | 0.27 s | 0 GB |
| Flash | 8.86 s | 5.41 s | 3.70 s | 3.20 s | 3.76 s | 14.52 GB |
| Flash Turbo | 9.67 s | 6.18 s | 3.79 s | 3.28 s | 3.80 s | 14.44 GB |
| Cache-routed Turbo | 8.85 s | 5.50 s | 3.33 s | 2.97 s | 3.36 s | 12.35 GB |
| Prior Turbo | 8.78 s | 4.20 s | 2.01 s | 1.80 s | 2.02 s | 4.75 GB |
| Original Turbo | 7.70 s | 4.10 s | 2.02 s | 1.65 s | 2.03 s | 4.59 GB |

The first request is `math-01`. The last three columns cover the whole
suite. The first-text median excludes replies that never emitted text.
Across all 50 requests, Nano finished in **16.2 s** (down from 18.8 s),
standard exact Flash finished in **232.6 s** with **908.3 GB** total expert
reads (down from 338.5 s and 1,086.3 GB — **1.45× faster** and **178 GB fewer
SSD reads**, with 50/50 identical answers to serial Flash). Flash Turbo
finished in **231.3 s** with **877.8 GB**, so it saves nothing worthwhile on
short answers. The cache-routed preset took 178.2 s with 620.3 GB.

| Mode | Peak process RSS | Highest sampled Metal allocation | Change in system swap used |
| --- | ---: | ---: | ---: |
| Nano | 19.75 GiB | 34.80 GiB | −0.18 GiB |
| Flash | 18.27 GiB | 31.05 GiB | −0.97 GiB |
| Flash Turbo | 17.47 GiB | 31.05 GiB | −0.05 GiB |
| Cache-routed Turbo | 18.76 GiB | 31.05 GiB | −0.41 GiB |
| Prior Turbo | 17.61 GiB | 30.90 GiB | −0.75 GiB |
| Original Turbo | 17.28 GiB | 30.90 GiB | −0.09 GiB |

RSS alone understates the memory needed for these Metal workloads. The
swap change is the difference between system totals before loading and
after the last answer. Other processes can change it during the run.

### What counts as a pass

| Category | Grading rule |
| --- | --- |
| Arithmetic | Exact integer string, including sign |
| JSON | Parse and compare values and types, ignoring object key order. Duplicate keys fail. |
| Code | Generate one integer expression in a restricted Python grammar. All three input tests must pass. |
| Formatting | Exact text, including case, punctuation and internal line breaks |
| Conversation history | Exact answer after a fixed user message, assistant acknowledgement and follow-up |

The scorer strips surrounding whitespace. Reaching the 64-token cap counts
as a failure even if the partial response happens to match. The code scorer
walks a limited syntax tree with bounded integers. It never runs generated
Python. History tests use a supplied transcript, so they check recall and
instruction following without depending on the quality of an earlier answer.

The score combines correctness and format compliance. In `math-02`, Flash
calculated 9,798 correctly but printed the equation as well as the answer.
In `json-03`, it returned the correct colors inside an object. The grader
expects a bare array for list requests, although those prompts don't always
spell out the outer JSON type. Both responses failed. The saved files let
you inspect these choices.

**Scope.** These short prompts do not measure open-ended writing, long-context
reasoning, full programming tasks, or quality relative to unquantized Mistral.
This suite compares the two installed checkpoints and the effect of Turbo.
A single fixed-order pass can be sensitive to cache state for the control
presets. Treat small score differences cautiously.

### Flash Turbo routing

Turbo now reads the prompt with all ten experts, like standard Flash. For each
reply token it keeps the highest-ranked experts up to 92% of the router weight,
and at least six. Missing ones are read from the SSD. The cache is not an input,
so earlier prompts can't change the answer.

| Suite | Flash passed | Turbo passed | Flash passes kept | Identical answers |
| --- | ---: | ---: | ---: | ---: |
| Main, 50 short prompts | 30 | 30 | 30/30 | 45/50 |
| [Validation](../benchmarks/results/turbo-validation.jsonl), 20 | 19 | 19 | 19/19 | 20/20 |
| [Transfer](../benchmarks/results/turbo-transfer.jsonl), 20 | 16 | 16 | 16/16 | 18/20 |
| [Long-form](../benchmarks/results/turbo-longform.jsonl), 12 | 9 | 9 | 9/9 | 2/12 |

#### Does the cache change the answer?

`--reverse` runs a suite backwards in a new process, so every prompt meets a
different set of cached experts. A preset that ignores the cache must produce
the same tokens both ways.

| Preset | Suite | Same tokens in both orders |
| --- | --- | ---: |
| Flash Turbo | [Main](../benchmarks/results/turbo-reverse.jsonl) | **50/50** |
| Flash Turbo | [Long-form](../benchmarks/results/turbo-longform-reverse.jsonl) | **12/12** |
| Cache-routed Turbo | [Long-form](../benchmarks/results/resident-longform-reverse.jsonl) | **0/12** |

This is strong evidence, not a proof. Draft length still depends on the cache,
and it changes how many rows the GPU handles at once. That can move the last
bits of a number, so an exact near tie could still flip.

#### Long-form replies

[Twelve prompts](../benchmarks/longform_cases.py) keep reasoning on, with up to
512 tokens per reply: five multi-step math problems, four Python functions with
hidden tests and three less common facts. The functions run in a macOS sandbox
without network, file writes or access to the home folder.

| Mode | Math | Code | Facts | Passed | Hit token cap | Total time | Expert reads | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Nano](../benchmarks/results/nano-longform.jsonl) | 4/5 | 4/4 | 3/3 | **11/12** | 1 | 56 s | 0 GB | 66.8 |
| [Flash](../benchmarks/results/flash-longform.jsonl) | 5/5 | 3/4 | 1/3 | **9/12** | 1 | 611 s | 2,417 GB | 6.3 |
| [Flash Turbo](../benchmarks/results/turbo-longform.jsonl) | 5/5 | 3/4 | 1/3 | **9/12** | 1 | 559 s | 2,227 GB | 6.8 |
| [Cache-routed Turbo](../benchmarks/results/resident-longform.jsonl) | 1/5 | 1/4 | 2/3 | **4/12** | 7 | 268 s | 320 GB | 23.7 |

Nano was run once, on 2026-12-23. Its one miss, `longmath-04`, ran into the token
cap before giving an answer.

The cache-routed preset looked equal to Flash on short answers and lost six of
its nine passes here. Turbo and Flash fail the same three cases. Both say
hafnium is element 71 and misdate the Treaty of Tordesillas, so those errors
come from the model and not from Turbo.

Turbo still drifts. Eleven of the twelve replies differ from Flash somewhere,
and one differs from the third token. Turbo saves about 9% of the time on these
changing topics, because 92% of the router weight keeps most of the ten experts.
A cutoff of 75% with four or five experts took 488 s but kept eight of Flash's
nine passes, so it was not adopted.

#### Greedy or the recommended sampling?

The model cards recommend temperature 1.0 and `min_p` 0.005, and Chatporteur is
greedy by default. Nano ran both suites at the recommended setting on 2026-12-23,
once per seed.

| Suite | Greedy | Sampled, average | Lowest to highest | Seeds |
| --- | ---: | ---: | ---: | ---: |
| Long-form, with reasoning | 11/12 | 11.4/12 | 11 to 12 | [5](../benchmarks/results/nano-longform-seed1.jsonl) |
| Short answers, no reasoning | 36/50 | 28.8/50 | 23 to 33 | 20 ([first 5](../benchmarks/results/nano-seed1.jsonl)) |

With reasoning on, sampling did as well as greedy decoding. Without it, one
unlikely token spoils a short exact answer, and no seed reached the greedy score.
All prompts of one run share a seed, so runs differ more than 50 independent
answers would.

Sampled replies now use the certified output head and draft with the sampler's own
random numbers. On six long-form prompts with the same seed, and so the same 1,772
tokens, Nano went from 69.3 to 75.4 tokens/s (two runs each, within 0.4). Greedy
replies to those prompts ran at 70.2. Compare speeds only on identical replies,
since some texts are easier to draft than others.

**Scope.** Twelve prompts can reveal a large regression. They don't replace
GPQA, SWE-bench or any other full benchmark, and none of those has been run.

The sections below describe the earlier presets and how they were chosen.

#### First change, from original to prior Turbo

The original preset discarded lower-ranked experts even if their weights
were in RAM. It also favored the first token's experts when verifying later
tokens in a block. Changing only prompt processing and the optional cold
opening round raised the development score from 6 to 10. Removing that
cross-token bias raised it to 12. Half-precision math, the resident cache,
six-token draft depth and second draft branch stayed enabled throughout.

The [development runs](../benchmarks/results/routing.csv) use cases 1, 4,
7 and 10 from each category in their original order, starting with a fresh
process per configuration. Each run therefore sees a different cache
history from the full suite. Completion and reads are medians. In this and the
next section, "Turbo" means the cache-routed presets.

| Variant | Prompt routing | Warm generation | Passed | Completion | Reads |
| --- | --- | --- | ---: | ---: | ---: |
| control | Original cap | Original cap and cross-token bias | 6/20 | 2.12 s | 4.74 GB |
| tail5 | First five plus available experts | Original cap and cross-token bias | 10/20 | 2.04 s | 4.97 GB |
| **ind5** | First five plus available experts | Original cap, independent | **12/20** | **2.59 s** | **4.96 GB** |
| tail5ind | First five plus available experts | Ten resident experts, independent | 11/20 | 2.33 s | 4.97 GB |
| ind7 | First six plus available experts | Base cap of seven, independent | 11/20 | 2.43 s | 6.48 GB |
| fullk | All ten | Ten resident experts, independent | 13/20 | 5.07 s | 15.42 GB |

The prior preset was **ind5**. Its score rose from 16 to 26 on the full
suite and from 10 to 14 on [20 transfer prompts](../benchmarks/transfer_cases.py)
introduced after that first change. The full suite includes the 20 development
questions. The transfer set was already known for the next comparison.

#### Raising prompt coverage

We held the warm generation settings fixed and compared prompt routing on
the same 50 cases. The prompt policy also applies to the optional cold
opening round. Each fixed floor keeps additional available experts up to
ten. The experimental weight threshold started at five, then fetched
missing experts in descending weight order until at least 90% of the
top-ten weight remained. Only the fixed floor is in the release build.

| [Prompt routing](../benchmarks/results/prompt-routing.csv) | Passed | Identical to Flash | Flash passes retained | Completion | Reads | Warm tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior, five | 26/50 | 25/50 | 22/30 | 2.02 s | 4.75 GB | 22.7 |
| Seven | 28/50 | 31/50 | 25/30 | 2.91 s | 8.16 GB | 19.2 |
| Five plus 90% weight target | 27/50 | 31/50 | 25/30 | 3.21 s | 8.44 GB | 23.4 |
| **All ten** | **30/50** | **36/50** | **28/30** | **4.88 s** | **15.35 GB** | **24.9** |

These are selection runs. Final timings below come from a separate run
of the shared preset. We chose all ten for the best overlap with standard
Flash above 20 warm tokens/s. The seven-expert variant took 67 rounds
to generate 128 tokens in its last trial, versus 52 for all ten. Changing
the prompt computation can change the generated text and how many draft
tokens the model accepts. The speed ranking may change on other prompts.

The first all-ten build reached 24.7 tokens/s warm but only 19.2 on a
fresh engine. Its cold opening round could load experts for six draft
tokens and a second branch, even when the first proposal was rejected.
The final preset checks one MTP proposal in that round. It resumes normal
drafting on the next round. See the [routing design](DESIGN.md#how-flash-turbo-trades-accuracy-for-speed).

The cache-routed preset scored **30/50**, with 42 answers identical to Flash and
all 30 of Flash's passes retained. That result was real but narrow: it only
covered short answers in one fixed order.

| Additional prompts | Passed | Median first text | Median completion | Median expert reads |
| --- | ---: | ---: | ---: | ---: |
| [Original Turbo](../benchmarks/results/previous-transfer.jsonl) | 10/20 | 1.77 s | 2.24 s | 5.00 GB |
| [Flash Turbo](../benchmarks/results/turbo-transfer.jsonl) | 16/20 | 3.63 s | 4.21 s | 16.47 GB |
| [Cache-routed Turbo](../benchmarks/results/resident-transfer.jsonl) | 15/20 | 4.48 s | 5.06 s | 15.38 GB |
| [Prior Turbo](../benchmarks/results/prior-transfer.jsonl) | 14/20 | 1.98 s | 2.46 s | 5.44 GB |
| [Flash](../benchmarks/results/flash-transfer.jsonl) | 16/20 | 5.08 s | 6.32 s | 21.10 GB |

#### New validation questions

We set aside [20 new questions](../benchmarks/validation_cases.py) before
the prompt routing comparison, with four in each category. We first ran
them after choosing all ten experts, then repeated them after shortening
the opening draft for speed. The cache-routed preset, the current Turbo and
Flash returned identical answers on all 20, including one shared error. All
modes failed to remove
every digit from `a3b10c2` and return exactly `abc`. Prior Turbo also added
unwanted text to a time in a follow-up. One extra pass on a small set is
limited evidence. The larger change was in exact answer agreement.

| Mode | Passed | Identical to Flash | Median first text | Median completion | Median expert reads |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Prior Turbo](../benchmarks/results/prior-validation.jsonl) | 18/20 | 13/20 | 2.42 s | 2.69 s | 6.67 GB |
| [Cache-routed Turbo](../benchmarks/results/resident-validation.jsonl) | 19/20 | 20/20 | 5.13 s | 5.34 s | 17.76 GB |
| [Flash Turbo](../benchmarks/results/turbo-validation.jsonl) | 19/20 | 20/20 | 4.00 s | 4.33 s | 17.09 GB |
| [Flash](../benchmarks/results/flash-validation.jsonl) | 19/20 | 20/20 | 5.84 s | 6.42 s | 21.42 GB |

Across the 90 short prompts, Flash Turbo matched **83** of Flash's answer
strings, kept all **65** of its passes and scored **65/90**, the same as Flash.
The cache-routed preset matched 79 and kept 64. The prior preset matched 51 and
kept 54. These totals include the 50 cases used for selection.

### Paid orders with a fresh engine

For `json-01`, the model filters five orders by payment status, sorts paid
IDs by descending amount and adds the amounts. The correct answer is
`{"ids":["C","A","E"],"total":35}`. Flash and Turbo return it on every fresh
launch and after ten other prompts. All three earlier Turbo presets got the
order right and the sum wrong on a fresh process, because experts that weren't
cached yet were left out of the calculation.

| Mode | Totals on three fresh launches | Total after ten prompts | Load | First text | Completion | Expert reads |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Nano](../benchmarks/results/nano-fresh-json-01.jsonl) | 35, 35, 35 | 35 | 19.47 s | 0.43 s | 0.73 s | 0 GB |
| [Flash](../benchmarks/results/flash-fresh-json-01.jsonl) | 35, 35, 35 | 35 | 6.30 s | 8.08 s | 10.07 s | 43.01 GB |
| [Flash Turbo](../benchmarks/results/turbo-fresh-json-01.jsonl) | 35, 35, 35 | 35 | 9.19 s | 8.73 s | 10.62 s | 42.38 GB |
| [Cache-routed Turbo](../benchmarks/results/resident-fresh-json-01.jsonl) | 33, 33, 33 | 35 | 6.26 s | 7.96 s | 8.69 s | 35.26 GB |
| [Prior Turbo](../benchmarks/results/prior-fresh-json-01.jsonl) | 29, 29, 29 | 24 | 7.30 s | 6.03 s | 6.90 s | 21.59 GB |
| [Original Turbo](../benchmarks/results/previous-fresh-json-01.jsonl) | 29, 29, 29 | 33 | 7.39 s | 5.82 s | 6.68 s | 21.63 GB |

The last four columns show medians over the three fresh launches. Load
time is separate from first text and completion. Turbo is no faster than Flash
here. A check for valid JSON alone would have missed the wrong totals.

### Reproduce the scores

Use Python 3.11+ with no additional packages to grade the saved results.
The [cases](../benchmarks/quality_cases.py), [grader](../benchmarks/quality.py),
[Swift runner](../swift/Sources/ChatporteurCLI/Quality.swift) and [individual
responses](../benchmarks/results/) are in this repository.

```bash
python3 benchmarks/quality.py --score benchmarks/results
python3 benchmarks/quality.py --score benchmarks/results --mode flash --mode prior --mode previous
python3 benchmarks/quality.py --score benchmarks/results --validation --mode flash --mode prior --mode turbo
python3 benchmarks/quality.py --score benchmarks/results --transfer --mode prior --mode flash --mode turbo --mode previous
python3 benchmarks/quality.py --score benchmarks/results --fresh json-01
python3 benchmarks/quality.py --score benchmarks/results --longform --mode nano --mode flash --mode turbo --mode resident
python3 benchmarks/quality.py --score benchmarks/results --longform --mode turbo --reverse
python3 benchmarks/quality.py --score benchmarks/results --mode nano --seeds 5
python3 benchmarks/quality.py --score benchmarks/results --longform --mode nano --seeds 5
python3 benchmarks/quality.py --score benchmarks/results --fresh json-01 --mode prior --mode previous
```

To generate fresh results with both checkpoints installed, unload any model
in the Mac app and stop other inference servers first. From the repository root,
run the following commands. The default output directory is `build/quality/`.

```bash
swift build --package-path swift -c release --product chatporteur-swift
python3 benchmarks/quality.py --models models
python3 benchmarks/quality.py --models models --mode prior --mode previous
python3 benchmarks/quality.py --models models --validation --mode flash --mode prior --mode turbo
python3 benchmarks/quality.py --models models --transfer --mode prior --mode turbo --mode previous --mode flash
python3 benchmarks/quality.py --models models --fresh json-01
python3 benchmarks/quality.py --models models --longform --mode flash --mode turbo
python3 benchmarks/quality.py --models models --longform --mode turbo --reverse
python3 benchmarks/quality.py --models models --fresh json-01 --mode prior --mode previous
```

The long-form suite takes about ten minutes per mode, and grading it needs macOS.
Use `--mode nano`, `--mode flash` or `--mode turbo` for one run. If the app
downloaded your models, replace `models` with the library shown by **Show in
Finder**. Each mode loads a fresh engine. There is no warmup for this suite.
After the first case, the expert cache stays warm, with prefix reuse disabled.
`--seeds N` samples as the model cards recommend, once for each seed from 1 to
N. Otherwise the runner uses greedy decoding. It uses low effort and an empty
reasoning prefix (the CLI's `--direct` behavior). It allows 16,384 context
tokens and enables speculation. Flash uses a 32 GiB budget and a 1.5×
early-layer boost.

The optional `--fresh ID` command repeats just that case three times, each
in a new process. It resets the engine's expert cache between trials. It
doesn't flush operating system caches. The paid-orders test is case 11 in
the normal run, following ten arithmetic questions.

Times start just before generation and exclude model loading, chat formatting
and tokenization. First visible content means the first non-whitespace text
event. Completion ends when generation returns. The read counter includes
prompt processing and decoding. It measures bytes requested by the expert
reader, independent of OS-level disk or swap counters. Each row also records
the process peak RSS so far, current Metal allocation and system-wide swap
usage where available. These memory counters measure different things and
must not be added together.

## Distance from the native 4-bit experts

Pass/fail prompts can't resolve small differences: Nano with Mistral's own
4-bit experts passes 85 of 102, the 2-bit Nano this project ships passes 81, and
that gap could be chance. `chatporteur-swift record` and `compare` measure how
far the predictions move instead, token by token. KL is the information lost
when the 2-bit model's next-token probabilities stand in for the 4-bit
model's; 0 means identical.

Measured on 2026-12-23 over 71 documents and 30,712 scored tokens. Square
brackets hold 95% intervals.

| Text | Documents | Mean KL (nats) | Same top token | Perplexity, 4-bit | Perplexity, 2-bit |
| --- | ---: | ---: | ---: | ---: | ---: |
| French prose | 10 | 0.293 [0.260, 0.329] | 75.3% [73.2%, 77.7%] | 6.05 | 7.64 |
| English prose | 10 | 0.282 [0.237, 0.327] | 75.6% [73.4%, 77.5%] | 6.37 | 8.55 |
| Chat, with and without reasoning | 12 | 0.245 [0.182, 0.303] | 83.2% [79.4%, 86.8%] | 1.82 | 2.30 |
| Code | 12 | 0.160 [0.122, 0.206] | 89.1% [86.8%, 91.2%] | 2.26 | 2.60 |
| Long documents | 7 | 0.138 [0.057, 0.222] | 87.9% [81.1%, 93.4%] | 2.59 | 2.94 |
| Tool calls | 10 | 0.084 [0.062, 0.113] | 91.4% [87.6%, 94.2%] | 2.35 | 2.33 |
| Maths | 10 | 0.074 [0.055, 0.097] | 91.5% [89.8%, 92.9%] | 2.04 | 2.18 |
| **All** | 71 | **0.187 [0.167, 0.208]** | **84.8% [83.4%, 86.1%]** | 2.93 | 3.46 |

The median token has a KL of 0.040, the 90th percentile 0.515 and the 99th
1.718. The worst tenth of the tokens carries 55% of the total. Across all the
text, 2-bit perplexity is 1.18 [1.15, 1.20] times the 4-bit one.

| Position in the text | Documents | Mean KL (nats) | Same top token |
| --- | ---: | ---: | ---: |
| 0 to 255 | 60 | 0.201 [0.180, 0.223] | 82.8% [81.5%, 84.0%] |
| 256 to 1023 | 61 | 0.191 [0.169, 0.215] | 85.7% [84.2%, 87.1%] |
| 1024 to 2047 | 5 | 0.117 [0.010, 0.218] | 89.1% [83.4%, 94.1%] |
| 2048 to 4095 | 3 | 0.149 [0.110, 0.216] | 84.8% [75.4%, 90.6%] |
| 4096 and later | 7 | 0.145 [0.047, 0.244] | 88.3% [81.2%, 95.2%] |

These rows mix different kinds of text. In the five documents scored both
early and late, mean KL is 0.117 at positions 1,024 to 1,279 and 0.086 in the
last 384 tokens, so there is no sign that the gap grows with length. Five
documents are too few to rule it out.

### Noise floor

| Change | Mean KL (nats) | Same top token |
| --- | ---: | ---: |
| 2-bit, same build and settings | 0 | 100% |
| 2-bit, scored in blocks of 4 tokens, as when writing a reply | 0.4 × 10⁻⁵ | 99.99% |
| 2-bit, prompts read 8 tokens at a time | 1.3 × 10⁻⁵ | 99.96% |
| Native 4-bit streamed from the SSD, same build and settings (4 documents) | 0 | 100% |

The native model streams its experts and reads 8 tokens at a time, the 2-bit
one 32. On the 2-bit model that difference is worth only 1.3 × 10⁻⁵, so it
doesn't explain the gap above. An engine change that is meant to be harmless
should land near the two middle rows. A KL of 0.001
would be far above them and still about 1/187 of what 2-bit experts cost.

### FP8 context cache

The engine now stores the main layers' context cache as FP8, the format
Mistral runs this model with. The same comparison, with only 2-bit Nano's cache
and prompt chunk changed (256-token chunks are bit-identical to 32):

| 2-bit Nano's cache | Mean KL to native 4-bit (nats) | Same top token | Perplexity |
| --- | ---: | ---: | ---: |
| FP32 | 0.1873 [0.1668, 0.2081] | 84.8% | 3.456 |
| FP8 | 0.1879 [0.1675, 0.2085] | 84.8% | 3.458 |

The reference was recorded with an FP32 cache, which favors FP32 slightly. Both
formats pass 81 of the 102 prompts, and no prompt changes result. Ninety replies
are token-identical and twelve are worded differently.

### What the numbers can't show

- **Not the distance from Mistral's original weights.** The 4-bit checkpoint
  takes only its experts from Mistral. Everything else, including the 8-bit
  output head, is the same data as in the 2-bit checkpoint, so its error is
  invisible here.
- **Not how much worse the replies are.** KL doesn't say whether a changed
  token matters.
- **Not comparable with other projects' figures.** OXIL reports a KL of 0.0704
  and 90.0% top-1 for its 2.5-bit checkpoint, on its own text. KL depends
  heavily on the text: it differs 4-fold between the categories above.
- **Perplexity favors the 4-bit model on chat.** It wrote those replies. Without
  the 14 documents it wrote, KL is 0.174.
- **The set is small and partly synthetic.** Claude wrote the prose, maths and
  tool calls. Intervals treat a document as the unit, and with about ten per
  category they are somewhat too narrow.
- **KL is slightly low.** It covers the reference's 1,024 most likely tokens
  plus one entry for all others. On 284 positions with every probability kept,
  that gives 0.1975 against 0.1987 exact.

### Run it

The [text set](../benchmarks/compare_texts.jsonl), its
[sources](../benchmarks/compare_sources/) and the
[script that builds it](../benchmarks/compare_texts.py) are in this repository.
It covers English, French, code, maths, tool calls, chat and long documents, six
of them past 7,000 tokens and four past 8,000. Nothing comes from the pass/fail
suites. Only tokens the model would write itself are scored in chats and tool
calls. The [full tables](../benchmarks/results/) are the `compare-*.json` files.

```bash
swift build --package-path swift -c release --product chatporteur-swift
CLI=swift/.build/release/chatporteur-swift
$CLI compare --self-check
$CLI record models/nemochonk-nano-mxfp4 --out build/kl/ref-native
$CLI compare models/nemochonk-nano-oq2e --ref build/kl/ref-native --out build/kl/2bit
```

To test an engine change, `record` the 2-bit model with the old build and
`compare` it with the new one. `--prompt-rows` and `--eval-rows` ask for other
chunk sizes. Both commands stop after 12 minutes and continue when run again.
The native recording took about 50 minutes of model time, the 2-bit run about 10.
A reference takes about 530 MB.

## Decode throughput

These are tokens per second on one repeated 31-token prompt. Each mode's
final trial reached 128 tokens while the model was still reasoning. The
prompt therefore measures generation speed without a finished answer.

| Model and mode | Trial 1 | Trial 2 | Trial 3 | Median | Last prefill | Last rounds | Last expert reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nano serial | 37.2 | 37.4 | 37.2 | **37.2** | 422 ms | 127 | 0 GB |
| Nano speculative | 55.6 | 55.8 | 55.7 | **55.7** | 55 ms | 60 | 0 GB |
| Flash serial | 5.3 | 7.0 | 7.6 | **7.0** | 2,533 ms | 127 | 44.96 GB |
| Flash speculative (self-spec) | 9.2 | 9.5 | 9.6 | **9.5** | 396 ms | 42 | 42.80 GB |
| Original Turbo | 23.4 | 23.2 | 22.6 | **23.2** | 120 ms | 64 | 0.017 GB |
| Prior Turbo | 21.7 | 22.3 | 22.5 | **22.3** | 121 ms | 58 | 0 GB |
| Cache-routed Turbo | 22.6 | 23.9 | 25.1 | **23.9** | 153 ms | 62 | 0.15 GB |
| Flash speculative, same day as Turbo | 6.4 | 9.5 | 9.5 | **9.5** | 392 ms | 43 | 42.04 GB |
| Flash Turbo | 7.0 | 9.6 | 10.6 | **9.6** | 379 ms | 41 | 37.16 GB |

Serial and speculative decoding produced identical 128-token sequences in
the final pair for both Nano and Flash. Compared with standard Flash, the
original and cache-routed warm Turbo presets both diverged at token 2. The prior
preset diverged at token 27 on this prompt. On Nano, the default
1-command-buffer 2+1 speculative tree averaged 2.12 tokens/round (52.6% MTP
acceptance, `T=4` verify 37.1 ms) and cut prefill from 422 ms to 55 ms.
On standard Flash, self-speculative prefetching (`d=4`) replaced the earlier
plain-MTP slowdown (6.1 tok/s, 56.22 GB) with a **+36% median speedup** over
serial Flash (9.5 vs 7.0 tok/s, 9.6 peak) while reading fewer expert bytes
than serial (42.80 vs 44.96 GB) across 42 rounds (3.02 tokens/round, 82.8%
draft acceptance). Its background prefetcher covered 51.1% of all verification
cache misses overall and **97.4% of predicted misses** (3,321 / 3,409) with
zero late arrivals (`late=0`).

Flash used 99 hot slots per layer on average and **104 shared staging slots**
(33.24 GB Metal allocation). In the final trial, the expert cache hit rate was
83.2% for serial Flash, 80.7% for self-speculative Flash and 98.1% for the warm
cache-routed preset, which changes which experts are requested. Repeating the same prompt
also favors cached weights. The speed numbers above exclude prefill. We also
ran standard exact Flash and each Turbo preset once in a
fresh process without warmup. The first verification round is part of the
decode timing. Expert reads include prefill. The OS disk cache can still be warm.

| Fresh engine | Prefill | Decode tokens/s | Expert reads |
| --- | ---: | ---: | ---: |
| Flash exact (self-spec, default) | 4.87 s | **6.7** | 94.40 GB |
| Prior Turbo | 3.48 s | 19.4 | 15.92 GB |
| Cache-routed Turbo (`d=2`) | 4.86 s | 21.3 | 23.31 GB |
| Flash exact, same day as Turbo | 5.12 s | **6.6** | 94.38 GB |
| Flash Turbo | 5.06 s | **7.0** | 92.25 GB |

Fresh exact Flash produced all 128 tokens identically to serial Flash in 45
rounds (zero slow single-token warmup rounds, 80.4% self-spec acceptance,
49.8% overall prefetch hit rate, `late=0`). The fresh cache-routed preset matched standard
Flash through token 26 and diverged at token 27 (69 rounds, 4.77 GB/s SSD
throughput). This is one prompt on one machine. Short replies can spend most
of their time waiting for expert weights, especially when starting a new
conversation.

The two same-day rows are the fair comparison. Turbo decoded at 9.6 tokens/s
against 9.5 for Flash when warm, and 7.0 against 6.6 on a fresh engine. The
cache-routed preset was about 2.5 times as fast when warm, because it left out
experts that weren't in RAM.

The [earlier](../benchmarks/results/decode.txt) and
[same-day](../benchmarks/results/decode-turbo.txt) timing output includes every
rate and the final trial's counters.

### Expert cache policy

On 2026-12-22 Flash's [expert cache](DESIGN.md#streaming-flash-from-ssd) started
keeping every expert it reads. Before, a new expert had to beat the coldest cached
one by a margin. Both builds answered the same requests through `serve`, with
greedy decoding and a 1.5× early-layer boost. Each workload started with an
empty cache.

| 32 GiB budget | Before | After | Change | SSD reads |
| --- | ---: | ---: | ---: | ---: |
| Four topics, one after another | 5.7 tokens/s | **8.6 tokens/s** | +51% | 351 → 224 GB |
| One chat, five turns | 7.1 tokens/s | **8.3 tokens/s** | +17% | 481 → 379 GB |
| The same prompt, first time | 5.4 tokens/s | **7.7 tokens/s** | +42% | 106 → 74 GB |
| Second and third time | 8.8 tokens/s | **8.8 tokens/s** | +1% | 97 → 91 GB |

All 12 replies were identical. SSD reads include prompt processing, decode rates
don't. A long chat gains less, because the earlier rule catches up when the topic
stays the same. Short answers gain little, since they mostly wait for the prompt.
This is one run per workload on one Mac.

The quality suites give the same answers too. All 50 short answers and 11 of the 12
long-form replies match the saved Flash runs. The twelfth, `longfact-01`, is worded
differently with both rules, because the engine has changed in other ways since that
run.

The 2% fade comes from replaying the router's choices for 1,414 reply tokens,
recorded from requests like these, through a simulated cache:

| SSD reads per reply token | 24 GiB budget | 32 GiB budget |
| --- | ---: | ---: |
| Earlier rule | 0.85 GB | 0.57 GB |
| Uses fade by 10% per round | 0.59 GB | 0.37 GB |
| 5% | 0.58 GB | 0.35 GB |
| **2%** | **0.58 GB** | **0.34 GB** |
| 1% | 0.58 GB | 0.35 GB |
| A cache that knows the future | 0.36 GB | 0.19 GB |

The other Flash speeds and read counts on this page were measured with the earlier
rule. So were the cache-routed controls, whose answers depend on the cache and can
change when they are run again.

### Long-context throughput

On a 2,847-token prompt generating 64 tokens on Nano (95B), GPU radix top-K
(zero CPU syncs per layer), split-K multi-head MQA decode, pure FP32 AMX
projections, the certified exact output head and speculative decoding (MTP +
prompt lookup) accelerate both prefill and decode while matching serial
token-for-token:

| Nano (2,847-token prompt, 64 generated) | Prefill | Decode tokens/s | Rounds | Parity |
| --- | ---: | ---: | ---: | --- |
| Serial (`baseline`) | 41.22 s | 29.8 | 63 | reference |
| Speculative (`opt`, default `2+1` tree) | **12.15 s** (3.39×) | **59.2** (1.99×) | 18 | IDENTICAL (64/64) |

Speculative decode averaged 3.50 tokens/round (54.8% MTP acceptance across 14
rounds, 88.5% prompt-lookup acceptance across 4 rounds, 99% GPU utilization).

Longer prompt chunks made reading faster on 2026-12-23 (M4 Pro, 48 GB, medians of two
runs, or four for the last row, of a 15,829-token prompt with 128 tokens generated):

| Nano, tokens per prompt chunk | Prompt tokens/s | Decode tokens/s | GPU memory after the reply |
| --- | ---: | ---: | ---: |
| 32 (before) | 220.6 | 41.3 | 34.80 GiB |
| 96, same expert kernels | 276.2 | 41.2 | 34.84 GiB |
| 256, tiled expert kernels | **337.4** (1.53×) | 41.1 | 34.94 GiB |

Decode kernels didn't change. In a separate comparison on three 400-token
replies, decode speed was within 2% of before. The 102 quality prompts
gave token-identical replies in all three versions (81 passes). Prompts of 34 to 42
tokens wait 17 to 24 ms longer for the first token, because a single block
of 32 tokens shares few experts.

With the [FP8 context cache](#fp8-context-cache), Nano read 139,888 tokens of this
repository's source at 303 tokens/s (7 min 41 s), found all three facts hidden at 5%, 50%
and 93% of the text, and wrote 221 tokens at 42.6 tokens/s. With an FP32 cache, a context
of 131,072 tokens ran out of GPU memory on the same Mac. One run.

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
  --prompt "$prompt" --effort medium --max-tokens 128 --warmup --repeat 3 --modes baseline,opt
```

For [Flash oQh2](https://huggingface.co/MrKingLollipop/NemoChonk-Flash-422B-A24B-MLX-oQh2),
`generate` finds the embedded `packed_experts/manifest.json`. The early-layer
boost gives the first layers more cache space, as in the Mac app.

```bash
"$cli" generate models/nemochonk-flash-oqh2 --ram-budget 32 --early-boost 1.5 \
  --max-context 16384 --prompt "$prompt" --effort medium --max-tokens 128 \
  --warmup --repeat 3 --modes baseline,opt

"$cli" generate models/nemochonk-flash-oqh2 --ram-budget 32 --early-boost 1.5 \
  --max-context 16384 --prompt "$prompt" --effort medium --max-tokens 128 \
  --warmup --repeat 3 --modes opt --flash-turbo

# Cache-routed Turbo, replaced on 2026-12-22
"$cli" generate models/nemochonk-flash-oqh2 --ram-budget 32 --early-boost 1.5 \
  --max-context 16384 --prompt "$prompt" --effort medium --max-tokens 128 \
  --warmup --repeat 3 --modes opt --half-math --zero-sync --tree-mtp \
  --tree-branch-b 1 --mtp-depth 2 --router-top-p 0.75 --router-min-k 4 \
  --router-max-k 5 --prompt-expert-floor 10

# Prior Turbo. For a fresh decode measurement, omit --warmup --repeat 3.
"$cli" generate models/nemochonk-flash-oqh2 --ram-budget 32 --early-boost 1.5 \
  --max-context 16384 --prompt "$prompt" --effort medium --max-tokens 128 \
  --warmup --repeat 3 --modes opt --half-math --zero-sync --tree-mtp \
  --tree-branch-b 1 --mtp-depth 6 --router-top-p 0.75 --router-min-k 4 \
  --router-max-k 5 --prompt-expert-floor 5

# Original Turbo settings, run in a separate process
"$cli" generate models/nemochonk-flash-oqh2 --ram-budget 32 --early-boost 1.5 \
  --max-context 16384 --prompt "$prompt" --effort medium --max-tokens 128 \
  --warmup --repeat 3 --modes opt --half-math --zero-sync --tree-mtp \
  --tree-branch-b 1 --mtp-depth 6 --router-top-p 0.75 --router-min-k 4 \
  --router-max-k 5 --block-bias 2 --block-exact-j 2
```

On the current build, standard Flash `opt` enables self-speculative prefetching
and the certified exact output head by default (`--no-self-spec` and
`--no-certified-head` opt out for ablation). Nano `opt` enables the certified
exact output head and 1-command-buffer 2+1 speculative tree by default
(`--no-tree-mtp` and `--no-certified-head` opt out). `--flash-turbo` keeps
self-speculation on and sets `--prompt-expert-floor 10 --router-top-p 0.92
--router-min-k 6`.

Each process warms up with 16 tokens on the same prompt. The paired commands
run three serial trials, then three speculative trials on the same engine.
The later trials can benefit from previous expert reads and prefix reuse.
Turbo runs separately. The CLI reports each rate and the median for each mode.
The detailed counters and token comparison describe the final trial.

The timer starts after prefill produces the first token. For 128 generated
tokens, throughput divides the remaining 127 by the decode duration. This
corrects the older calculation which counted all 128. Reasoning tokens count
toward throughput. See the quality suite above for time to actual answers.

### Test a second turn

```bash
swift/.build/release/chatporteur-swift generate models/nemochonk-nano-oq2e \
  --prompt 'Explain mixture of experts in three sentences.' \
  --turn2 'Which weights does the router select?' --max-tokens 256
```

Compare the cached token count, time to first token and token IDs for the hot and
cold second turns. A shared prefix saves prefill work. It doesn't make every
subsequent token faster.

## Share results

To share results, [open an issue](https://github.com/blaneart/chatporteur/issues/new)
with your chip, memory, OS, commit, checkpoint revision, command, decode rates and
parity result. Include the prompt only if it is safe to share.
