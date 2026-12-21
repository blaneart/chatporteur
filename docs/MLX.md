# Python and MLX

The [native Mac app](../README.md#try-it) runs Swift and Metal. This separate
Python runtime is useful for trying quantization presets, running the browser UI
and comparing model changes. Unload the Swift model first to free memory.

## Install

Use an Apple Silicon Mac with Python 3.11 or newer. These commands use
[uv](https://docs.astral.sh/uv/) and Python 3.12 from the repository root.

```bash
uv venv --python 3.12
uv pip install -e '.[dev]'
.venv/bin/mistral-fast inspect
```

If you already [downloaded Nano](../README.md#chat-with-nano), both runtimes
can use that folder. Otherwise, allow 40 GiB of free disk and run the downloader.

```bash
.venv/bin/mistral-fast download --output models/nemochonk-nano-oq2e
```

## Chat

```bash
.venv/bin/mistral-fast chat --model models/nemochonk-nano-oq2e \
  --preset exact-fast-draft --offline
```

For browser chat, stop the terminal chat and start the Python server.

```bash
.venv/bin/mistral-fast serve --model models/nemochonk-nano-oq2e \
  --preset exact-fast-draft --offline
```

Open [localhost on port 8080](http://127.0.0.1:8080/chat). The [Swift API](SERVER.md)
uses a separate port and is available directly from the native app.

## Presets

| Preset | What changes |
| --- | --- |
| `exact` | Uses the original checkpoint weights. |
| `exact-fast-draft` | Keeps the target weights and adds a 4-bit draft head. Default. |
| `lean` | Requantizes dense projections to 4 bits and the target output head to 6 bits. |
| `turbo` | Uses a 4-bit target head and reduces expert reads through dynamic routing. |

For output comparisons start with `exact` and `exact-fast-draft`. The other
two presets trade output fidelity for bandwidth. See [measurements](BENCHMARKS.md#python-and-mlx).

## Development

```bash
.venv/bin/ruff check
.venv/bin/pytest -q
.venv/bin/python benchmarks/bench.py --synthetic
```

The schema test looks for Nano metadata in `models/nemochonk-nano-oq2e`.
It skips when those files are absent. The native helpers compile on demand
from [C sources](../src/mistral_fast/csrc) with the Mac command line tools.
