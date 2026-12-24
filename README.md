<p align="center">
  <img src="docs/assets/chatporteur.png" alt="Chatporteur’s orange tabby" width="104">
</p>

<h1 align="center">Chatporteur</h1>

<p align="center">
  <strong>Run Mistral 5 Nano (95B) and Flash (422B) on a 48 GB Mac.</strong><br>
  A native Mac app, CLI and local API, built in Swift and Metal.
</p>

<p align="center">
  <a href="#try-it">Try it</a> ·
  <a href="#build-from-source">Build from source</a> ·
  <a href="docs/BENCHMARKS.md">Benchmarks</a> ·
  <a href="docs/DESIGN.md">How it works</a> ·
  <a href="docs/SERVER.md">Local API</a>
</p>

**How do you fit a 99.4 GiB model on a 48 GB laptop?** You don't load all of it.
Flash is a mixture of experts, so each token only needs about 24 billion of its
422 billion parameters. Chatporteur keeps the busiest experts in memory and reads
the rest from your SSD when they're needed.

**Not sure which model to pick? Start with Nano.** It fits in memory and it's fast.
Flash is there if you want to see how far a laptop can go.

![Flash explaining how it fits on a 48 GB Mac, alongside the live expert cache and Metal memory counters](docs/assets/app.png)

## How fast is it?

Here's what we got on a 48 GB M4 Pro, with the model already loaded:

| | Nano | Flash |
| --- | ---: | ---: |
| First text of a short answer | 0.19 s | 3.20 s |
| Short answer finished | 0.27 s | 3.76 s |
| Writing speed, warm | 55.7 tokens/s | 9.5 tokens/s |
| Short prompts passed | 36/50 | 30/50 |

The short answers skip reasoning. Turn it on and Flash can think for minutes: the
reply in the screenshot took about five.

The 50 prompts are our own small, strict test, so don't read them as a general
quality score. The [benchmarks page](docs/BENCHMARKS.md) has the method, the
failures and the commands to run it yourself.

## Try it

You'll need an Apple Silicon Mac with macOS 15 or newer. We've only tested the
models with 48 GB of memory.

1. Download the app from [Releases](https://github.com/blaneart/chatporteur/releases),
   or [build it yourself](#build-from-source). This page describes 0.3.0, so build
   from source if the newest release is older.
2. Drag **Chatporteur** to **Applications** and open it.
3. Follow the welcome screen. It downloads a model, loads it and starts a chat.

Apple hasn't notarized the app, so macOS may block the first launch.
[Apple explains](https://support.apple.com/en-us/102445) how to open it anyway.
Check the download against the SHA-256 on the release page first.

| Model | Free disk you need | Size once installed |
| --- | ---: | ---: |
| Nano 95B | 40 GiB | 36.1 GiB |
| Flash 422B | 110 GiB | 99.4 GiB |

You can pause a download and pick it up later, even after a restart. To get another
model, open **Chat → Download Models…**.

### Chat with Nano

Click **Download**, wait for **Ready**, then click **Load Model**. That's it. Nano can
read images too: just drop one into the chat.

Got less memory? The app streams Nano from the SSD instead. Click **Pack Experts**
in the inspector before you load it, and allow 67 GiB of disk in total. We haven't
confirmed this on a 16–36 GB Mac yet.

### Chat with Flash

Click **Download & Prepare**, then **Load Model**. The app sets up SSD streaming
for you, so a fast internal SSD helps a lot. Skip Flash on a 16 GB Mac: its shared
weights alone take about 11.6 GiB.

Flash needs an [extra download](#use-the-terminal) before it can read images.

**Don't delete the `packed_experts/` folder.** It's the only copy of Flash's experts.

### Dictate messages

In **Chat → Download Models…**, turn on **Dictation** and click **Download**. It
fetches 8.9 GB and keeps 3.0 GiB. Then press the microphone or ⌘D and talk. Your
audio stays on your Mac, and nothing is sent until you send it.

### Use LoRA adapters

An adapter is a small add-on that changes how a model answers. Open the
**Adapters** tab, download one and click **Equip**. You can switch adapters without
reloading the model, and **Strength** sets how much they change the replies.

| Adapter | Model | What it's for | License |
| --- | --- | --- | --- |
| [Breadchonk Reasoning](https://huggingface.co/chleba/breadchonk-nano-95b-lora) | Nano | Reasoning | Apache-2.0 |
| [Medical Lab Insight](https://huggingface.co/kantesti/insight-2-95b) | Nano | Explaining lab reports | [Mistral 5 ecosystem](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) |
| [Uncensored](https://huggingface.co/spellbreak/NemoChonk-Nano-95B-A7B-Preview-uncensored) | Nano | Fewer refusals | [Mistral 5 ecosystem](https://huggingface.co/spellbreak/NemoChonk-Nano-95B-A7B-Preview-uncensored/blob/main/LICENSE.md) |
| [Medical Lab Insight](https://huggingface.co/kantesti/insight-2-422b) | Flash | Explaining lab reports | [Mistral 5 ecosystem](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/main/LICENSE.md) |

Other people made these, and we haven't measured how good their answers are. We've
only run Breadchonk; for the rest, we just checked that they fit the model. Medical
Lab Insight doesn't replace a doctor.

Adapters slow things down a bit: Nano wrote 56 tokens/s with Breadchonk and 67
without. After you change one, the next message rereads the whole chat.

**Want to use your own?** Click **Add**, then enter a public Hugging Face
`owner/repo` or pick a local folder. It needs to be a LoRA or rsLoRA adapter in
[PEFT](https://huggingface.co/docs/peft) format, trained for Nano or Flash. DoRA
doesn't work, and neither do changes to the routed experts, the embeddings or the
output head.

### Local API

You can point other apps at the model you've loaded. Turn on **Inspector → Local API
server → Serve OpenAI & Anthropic API**. It only listens on your Mac, and it doesn't
ask for an API key. The [API guide](docs/SERVER.md) has examples, plus setup for
Claude Code and [Codex](docs/SERVER.md#use-codex).

## Build from source

You'll need Swift 6.1 or newer.

```bash
git clone https://github.com/blaneart/chatporteur.git
cd chatporteur
swift/Scripts/build_app.sh
open dist/Chatporteur.app
```

Want to try the engine before you download a model? This demo runs on tiny made-up
weights. The text is nonsense, but you'll see the same token IDs with speculative
decoding off and on.

```bash
swift build --package-path swift -c release
swift/.build/release/chatporteur-swift synthetic-generate 16
```

### Use the terminal

Unload the model in the app first, or you'll have two copies in memory. If you
downloaded it in the app, replace `models/nemochonk-nano-oq2e` with the folder that
**Show in Finder** opens.

```bash
swift/.build/release/chatporteur-swift generate models/nemochonk-nano-oq2e \
  --prompt 'What is 37 * 43 + 19? Return only the integer, no punctuation.' --modes opt --direct --effort low --max-tokens 64
```

You should get `1610`. To let the model reason first, drop `--direct` and raise
`--max-tokens`.

For Flash, use its folder and add `--ram-budget 32 --early-boost 1.5 --max-context 16384`.
For an adapter, add `--lora` with its folder, and `--lora-scale` to change its strength.
The terminal skips adapter parts it can't use, where the app refuses the adapter, so
check that the number of projections it prints matches what you trained.

<details>
<summary>Download the models without the app</summary>

Run these from the repository root with [uv](https://docs.astral.sh/uv/).

**Nano**

```bash
uvx --from huggingface-hub hf download dsif2012/NemoChonk-Nano-95B-A7B-Preview-oQ2e-mtp \
  --revision 580a22731cc70e0076251d57ccf13ba14d648d85 --local-dir models/nemochonk-nano-oq2e
```

**Flash**

Start with a new folder. The first command gets the tokenizer from the Nano
repository, and the second downloads and packs the weights. If it stops, run the same
commands again.

```bash
uvx --from huggingface-hub hf download dsif2012/NemoChonk-Nano-95B-A7B-Preview-oQ2e-mtp tokenizer.json \
  --revision 580a22731cc70e0076251d57ccf13ba14d648d85 --local-dir models/nemochonk-flash-oqh2
uv run --no-project --with numpy --with huggingface-hub python scripts/stream_pack_flash_oqh2.py \
  --out models/nemochonk-flash-oqh2
```

If you want Flash to read images, add the 3.16 GiB vision weights:

```bash
python3 scripts/download_flash_vision.py --out models/nemochonk-flash-oqh2
```

</details>

## License

Chatporteur is an independent project under [Apache-2.0](LICENSE). The models have
their own licenses: [Nano](https://huggingface.co/dsif2012/NemoChonk-Nano-95B-A7B-Preview-oQ2e-mtp/blob/main/LICENSE.md)
and [Flash](https://huggingface.co/MrKingLollipop/NemoChonk-Flash-422B-A24B-MLX-oQh2/blob/main/LICENSE.md).

## Thanks

Special thanks to [drumih](https://github.com/drumih), whose
[TurboFieldfare](https://github.com/drumih/turbo-fieldfare) shaped how Chatporteur
reads experts from the SSD and shows what it's doing.

Thanks also to [Mistral AI](https://huggingface.co/mistralai) for the models,
[dsif2012](https://huggingface.co/dsif2012/NemoChonk-Nano-95B-A7B-Preview-oQ2e-mtp) and
[MrKingLollipop](https://huggingface.co/MrKingLollipop/NemoChonk-Flash-422B-A24B-MLX-oQh2)
for the quantized versions, and [Colibrì](https://github.com/JustVugg/colibri),
[oMLX](https://github.com/jundot/omlx) and [Yukon’s MLX.fast](https://yukon.org/mlxfast)
for ideas we built on. The [full credits](docs/DESIGN.md#credits) say who inspired what.
