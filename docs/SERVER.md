# Local API

[Quick start](../README.md#try-it) · [How it works](DESIGN.md) · [Benchmarks](BENCHMARKS.md)

Chatporteur can serve the model you've loaded to other apps on your Mac. It speaks
three formats: OpenAI Chat Completions, OpenAI Responses and Anthropic Messages. It can
also [transcribe audio](#transcribe-audio).

## From the app

Open **Inspector → Local API server** and turn on **Serve OpenAI & Anthropic API**.
The inspector shows the address, normally `http://127.0.0.1:8766`. If that port is
taken, the app picks one nearby.

- **Loading.** The first request loads the model, which takes about 20 seconds for
  Nano. To have it ready sooner, turn on **Load when the app opens**. If you unload the
  model yourself, the server stays off until you load it or turn the server on again.
- **One at a time.** Requests that arrive together wait their turn.
- **Who can use it.** Only programs on your Mac, and they don't need a key. Turn the
  server off when you don't need it.
- **Adapters.** Clients get the [LoRA adapter](../README.md#use-lora-adapters) you've
  equipped, at the strength you set. A request can't pick another one. If the adapter can't
  be loaded with the model, waiting requests fail and the app shows why. Later ones get the
  model without it.
- **Menu bar.** While the server is on, a tabby sits in the menu bar, and closing the
  window leaves the server running. Choose **Open Chatporteur** there to get the window
  back, or turn off **Show in menu bar** to keep the app in the Dock.

## From the terminal

Unload the model in the app first, then run one of these from the repository root:

```bash
swift/.build/release/chatporteur-swift serve models/nemochonk-nano-oq2e
```

```bash
swift/.build/release/chatporteur-swift serve models/nemochonk-flash-oqh2 \
  --ram-budget 32 --early-boost 1.5 --max-context 16384
```

Add `--host` or `--port` to change the address, and press Ctrl-C to stop. The server never
asks for a key, so with `--host 0.0.0.0` anyone on your network can use the model. `serve`
ignores `--lora`, so use the app if you want an adapter.

## Send a request

Use the address from the app or the terminal, and a model ID from `/v1/models`.

```bash
base=http://127.0.0.1:8766
curl -sS "$base/v1/models"
```

The model reasons before it answers, and `max_tokens` covers both. If you set it too low,
the reply can end without an answer. For quicker replies, add `"reasoning_effort": "low"`,
or `"reasoning": {"effort": "low"}` in the Responses format.

**Chat Completions**

```bash
curl -N "$base/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nemochonk-nano-oq2e",
    "messages": [{"role":"user","content":"Explain unified memory in two sentences."}],
    "max_tokens": 4096, "stream": true
  }'
```

The chunk that ends the reply also carries `usage`. With `"stream_options": {"include_usage": true}`,
`usage` comes in a chunk of its own after that one, as in OpenAI's API.

**Anthropic Messages**

```bash
curl -sS "$base/v1/messages" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nemochonk-nano-oq2e",
    "messages": [{"role":"user","content":"What is a sparse expert?"}],
    "max_tokens": 4096
  }'
```

**Responses**

```bash
curl -sS "$base/v1/responses" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nemochonk-nano-oq2e",
    "instructions": "Answer in one sentence.",
    "input": "What is a sparse expert?"
  }'
```

All three support streaming, tool calls and images. There's also `GET /health` and
`POST /v1/messages/count_tokens`.

Images can be base64 data or public `http(s)` URLs, up to 20 MB, 100 megapixels and
32,768 pixels per side. Flash needs its
[image download](../README.md#chat-with-flash) first. Without them, image requests
return HTTP 400.

## Transcribe audio

The app's server can also turn speech into text, with the same model as
[dictation](../README.md#dictate-messages). Turn on **Dictation** in **Chat → Download Models…**
and download it first. Then send a recording the way OpenAI's tools do:

```bash
curl -sS "$base/v1/audio/transcriptions" -F file=@recording.m4a -F model=voxtral
```

You get `{"text": "…"}`, or the bare text with `-F response_format=text`. It takes most formats
macOS can play, up to 256 MB, and works without a chat model loaded.

- **The models can't listen.** Audio inside a chat request returns HTTP 400. Transcribe it first,
  then put the text in your message.
- **Sharing the GPU.** On a Mac where the chat model and Voxtral don't fit in memory together, a
  transcription waits for a running reply to end. After that, the two take turns.
  If no chat model is loaded yet, loading one waits until the transcription has finished.
- **Not supported:** timestamps, subtitles, streaming and translation. `language`, `prompt` and
  `temperature` are ignored.
- `serve` in the terminal has no transcription. Use `chatporteur-swift transcribe` instead.

## Use Claude Code

Click **Copy Claude Code** in the inspector. You get a command with your port, model
and context window filled in:

```bash
CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072 ANTHROPIC_BASE_URL=http://127.0.0.1:8766 ANTHROPIC_API_KEY=local claude --model nemochonk-nano-oq2e
```

Copy it again if you change the context window. Without the right limit, Claude Code
assumes 1M tokens and lets the conversation outgrow the model.

## Use Codex

I tested Codex CLI 0.172.0 with Nano. Add this to `~/.codex/config.toml`, with your port:

```toml
model = "nemochonk-nano-oq2e"
model_provider = "chatporteur"
model_context_window = 131072
model_reasoning_effort = "high"
web_search = "disabled"

[model_providers.chatporteur]
name = "Chatporteur"
base_url = "http://127.0.0.1:8766/v1"
wire_api = "responses"

[features]
multi_agent = false
goals = false
```

Make `model_context_window` match the server's, or long conversations will stop
fitting. Turning off web search, sub-agents and goals keeps the first prompt short.
Codex warns that it has no metadata for this model, and you can ignore that.

To leave your usual Codex setup alone, put the file in another folder and run
`CODEX_HOME=/path/to/folder codex`.

## Good to know

### Settings you can send

- **Sampling.** Replies are greedy unless you set `temperature` above 0. You can also
  send `top_p` and `min_p`, and `min_p` applies first. Mistral recommends `temperature`
  1.0, `top_p` 1.0 and `min_p` 0.005.
- **Reasoning effort.** The models know `low`, `high` (the default) and `max`. `none`
  and `minimal` become `low`, `medium` becomes `high`, and `xhigh` becomes `max`. An
  Anthropic thinking budget below 4,096 tokens means `low`, and a larger one `high`.
- **Token limit.** OpenAI requests with a limit below 1 get the server's default, 4,096
  unless you changed it. Anthropic requests return HTTP 400 instead. Responses requests
  without a limit can use the rest of the context window.
- **Stop sequences.** The answer ends just before the first match. Reasoning and tool
  calls aren't searched.
- **Tool choice.** If you require a tool, the model skips reasoning and calls it right
  away. Naming a tool you didn't send returns HTTP 400, and so does requiring a hosted
  one such as `web_search`, which can't run here.

### Context window

`serve` defaults to 131,072 tokens for Nano in memory, and 32,768 when experts stream
from the SSD. `--max-context` goes up to 1,048,576, but memory usually runs out first.
Nano needs about 1 GiB for 128k tokens and 7.7 GiB for 1M, on top of the weights. If the
window doesn't fit, the server says how much does and uses that. I estimate about
270,000 tokens on a 48 GB Mac.

Long prompts take a while: 270,000 tokens is around 13 minutes of reading. Streaming
requests get a ping about every 10 seconds meanwhile. A prompt that doesn't fit returns
HTTP 400 with `prompt is too long`.

### When something stops early

- **You disconnect.** The request stops. Send the same prompt again and it continues
  from the part it already read. Flash reads up to 2,048 tokens together and loses the ones
  it hadn't finished, up to about 40 seconds of work.
- **The limit cuts off a tool call.** That call isn't sent, since it may be incomplete.
  Finished calls still are, and the reply ends with `length`, `max_tokens` or
  `incomplete`.
- **The SSD stops answering.** If a model that streams from the SSD gets nothing for 30 to 60
  seconds, the request ends with an error. New requests get the same error until the late
  read returns. If it doesn't, restart your Mac.

### What the server does for coding agents

- When two requests in a row share a long text and then ask different things, the second
  one saves a checkpoint near the end of the shared part. The third can start from there.
  With a 1,700-token document, reading took 0.2 instead of 5.2 seconds on my Mac.
  It has to save at least 256 tokens of reading. `serve --no-branch-checkpoints` turns
  this off.
- Tools marked `defer_loading` stay out of the prompt until they're needed, so the part
  before them stays cached. Anthropic's hosted tool search can't run here, so requests
  that rely on it get every tool up front.
- Claude Code's `x-anthropic-billing-header` changes with every conversation. The server
  drops it so conversations can share a cached prompt.
- `system` messages in the middle of a conversation reach the model inside the user's
  turn, in `<system-reminder>` tags.
- Text like `[INST]` or `</s>` in a message or file is treated as plain text.

### Responses requests

- **Nothing is stored.** Send the whole conversation every time, as Codex does.
  `previous_response_id`, `conversation` and `item_reference` return HTTP 400.
- **Reasoning** comes back as `reasoning_text`. Send it back to keep it in the
  conversation. Encrypted reasoning from other models is ignored.
- **Custom tools** work, but their grammar is only described to the model, not enforced.
- **Not supported:** `background`, `prompt`, files, [audio](#transcribe-audio) and structured output,
  including `codex exec --output-schema`. These return HTTP 400.
  `parallel_tool_calls: false` is ignored here and in Chat Completions.

For every supported field, see the wire formats
([Chat and Messages](../swift/Sources/ChatporteurCore/Server/APIProtocol.swift),
[Responses](../swift/Sources/ChatporteurCore/Server/ResponsesAPI.swift)) and their tests
([Chat and Messages](../swift/Tests/ChatporteurAppTests/ServerProtocolTests.swift),
[Responses](../swift/Tests/ChatporteurAppTests/ResponsesAPITests.swift)).
