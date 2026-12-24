# Local API

[Quick start](../README.md#try-it) · [Runtime design](DESIGN.md) · [Benchmarks](BENCHMARKS.md)

## From the app

Set up [Nano](../README.md#chat-with-nano) or [Flash](../README.md#chat-with-flash).
Expand **Inspector → Local API server** and turn on **Serve OpenAI & Anthropic API**.
The app leaves the API off on a fresh install and remembers your preference on upgrades.
Chat and the API share the loaded weights. The app prefers port `8766` and picks a
nearby port if needed. Use the address shown in the inspector.

While the API is on, a tabby sits in the menu bar. It wears the costume of the equipped
[LoRA adapter](../README.md#use-lora-adapters), has a dot while it answers a request and
is faded while the server isn't running. Its menu copies the Claude Code command or the
OpenAI base URL, turns the server on or off, and loads or unloads the model. Closing the
window moves the app from the Dock to the menu bar, and the server keeps running. Choose
**Open Chatporteur** there to get the window back. To keep the app in the Dock instead,
turn off **Show in menu bar** under **Local API server**.

Opening the app doesn't load the model. The server listens right away, and the first
request loads the model, which takes about 20 seconds for Nano on an idle Mac. To load it
when the app opens, turn on **Load when the app opens** in the inspector. After **Unload
Model** or a cancelled load, the server stays off until you load the model or turn the
server on again, so a client that retries can't bring the model back by itself.

The model answers one request at a time. Requests that arrive together wait their turn.

The app listens on `127.0.0.1` and accepts browser requests only from loopback origins.
Other local programs can send requests without a key. Turn it off when you don't need it.

If you equipped a [LoRA adapter](../README.md#use-lora-adapters) in the app, API
clients get it too, at the strength you set. A request can't choose another one, and
the API doesn't report which one is on. A new strength applies from the next request.
Equipping or unequipping waits until the running request is done, and the first
request after any of these changes reads its whole prompt again.

For Claude Code, click **Copy Claude Code** in the inspector to copy the launch
command, with the port, context window and model that are in use:

```bash
CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072 ANTHROPIC_BASE_URL=http://127.0.0.1:8766 ANTHROPIC_API_KEY=local claude --model nemochonk-nano-oq2e
```

Without the limit, Claude Code assumes a window of 1M tokens and doesn't shorten a long
conversation before it stops fitting. If you change the context window, copy it again.

## From the terminal

If you want to run without the app, unload the model in the app first.
Choose one command from the repository root after setting up the corresponding model.

```bash
# Nano
swift/.build/release/chatporteur-swift serve models/nemochonk-nano-oq2e \
  --host 127.0.0.1 --port 8766
```

For Flash, `serve` auto-detects an embedded `packed_experts/manifest.json`
(and still accepts `--packed-experts` to override the path, as long as the pack
[belongs to the model](DESIGN.md#streaming-flash-from-ssd)). It also supports
`--ram-budget <GB>`, `--early-boost <F>`, and `--flash-turbo` (experimental
approximate mode) to match `generate`.

```bash
swift/.build/release/chatporteur-swift serve models/nemochonk-flash-oqh2 \
  --ram-budget 32 --early-boost 1.5 \
  --max-context 16384 --host 127.0.0.1 --port 8766
```

`serve` runs the model without LoRA adapters and ignores `--lora`. To use an adapter
over the API, equip it in the app and turn on the API there.

Wait for the listening message. Use Ctrl-C to stop the server. The server binds
to loopback by default, rejects non-loopback `Host` headers (DNS-rebinding
protection), and only sends CORS headers for localhost origins. It does not
require an API key.

## Send a request

In another terminal, set `base` to the address shown by the app or CLI.
For Flash, replace the Nano model ID in the examples with the ID from `/v1/models`.

```bash
base=http://127.0.0.1:8766
curl -sS "$base/health"
curl -sS "$base/v1/models"
```

### OpenAI Chat Completions

```bash
curl -N "$base/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nemochonk-nano-oq2e",
    "messages": [{"role":"user","content":"Explain unified memory in two sentences."}],
    "temperature": 0, "max_tokens": 512, "stream": true
  }'
```

### Anthropic Messages

```bash
curl -sS "$base/v1/messages" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nemochonk-nano-oq2e",
    "messages": [{"role":"user","content":"What is a sparse expert?"}],
    "max_tokens": 512
  }'
```

### OpenAI Responses

```bash
curl -sS "$base/v1/responses" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nemochonk-nano-oq2e",
    "instructions": "Answer in one sentence.",
    "input": "What is a sparse expert?"
  }'
```

See [Use Codex](#use-codex) for the client this is mostly for, and
[Responses requests](#responses-requests) for what it supports.

The Swift server also implements `POST /v1/messages/count_tokens`. All three
formats support streaming, tool-call messages, and image inputs when vision
weights are present (included on Nano; optional 3.16 GiB sidecar on Flash via
`scripts/download_flash_vision.py` — OpenAI `image_url` data URIs or public
`http(s)` URLs, the same in Responses `input_image`, and Anthropic `image` `base64`
or `url` blocks; text-only checkpoints without vision weights return HTTP 400 for image requests).
Images over 20 MB, 100 megapixels or 32,768 pixels per side are rejected. A
client decides which tools to run and sends back the results. See the
[wire formats](../swift/Sources/ChatporteurCore/Server/APIProtocol.swift)
([Responses](../swift/Sources/ChatporteurCore/Server/ResponsesAPI.swift))
and [request tests](../swift/Tests/ChatporteurAppTests/ServerProtocolTests.swift)
([Responses](../swift/Tests/ChatporteurAppTests/ResponsesAPITests.swift))
for the supported fields.

## Use Codex

Codex CLI only speaks the Responses API. Tested with version 0.172.0 and Nano. Add
this to `~/.codex/config.toml`, with the port shown by the app or CLI:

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

- `model_context_window` should match the server's. Codex otherwise assumes 272,000
  tokens and doesn't shorten a long conversation in time.
- The last three settings leave out tools that Nano doesn't need or that can't run
  here. They make the first prompt shorter. Sub-agents would also wait for each
  other, since the server answers one request at a time.
- Codex warns that it has no metadata for this model. You can ignore that.

To keep your usual Codex setup, put the file in another folder and start Codex with
`CODEX_HOME=/path/to/folder codex`.

## Request behavior

These apply to the local API server.

- **Stop sequences.** `stop` and `stop_sequences` end the visible answer just
  before the first match. Reasoning and tool calls are not searched.
- **Tool choice.** `required`/`any` and a named tool make the reply start with
  a tool call, so the model skips reasoning. Naming a tool that isn't in the
  request returns HTTP 400. So does requiring one of Anthropic's own server
  tools, such as `web_search`, which can't run here.
- **Sampling.** Replies are greedy unless a request sets `temperature` above 0.
  All formats also accept `top_p` and `min_p` (0 to 1, off by default; out of
  range values are clamped). They apply in this order: `temperature`, then
  `min_p`, which drops tokens less likely than that fraction of the likeliest
  one, then `top_p`, which keeps the likeliest tokens that together reach that
  share of what `min_p` left. Some servers apply `top_p` first, so with both set
  they can keep a few more tokens. Mistral recommends `temperature` 1.0, `top_p`
  1.0 and `min_p` 0.005 for both models.
- **Reasoning effort.** The models document `low`, `high` and `max`, and default
  to `high`. `reasoning_effort` accepts those names. `medium` becomes `high`,
  `xhigh` becomes `max`, and `none` or `minimal` become `low`. An Anthropic
  thinking budget below 4,096 tokens selects `low`, a larger one `high`.
  Anthropic's `output_config.effort` takes the same names. It wins over a
  thinking budget, but not over disabled thinking or `reasoning_effort`.
  Responses requests use `reasoning.effort`, with the same names.
- **Token limit.** OpenAI requests with a limit below 1, such as the -1 some
  clients send for "no limit", get the server's default of 4,096 tokens or the
  one you set. In Anthropic requests such a `max_tokens` returns HTTP 400.
  Responses requests without `max_output_tokens` can use the rest of the context
  window, whatever default you set.
- **System messages.** An Anthropic message with the role `system` joins the user
  turn it follows, ahead of the user's own text and in `<system-reminder>` tags.
  Before the first turn, it joins the system prompt.
- **Tools loaded on demand.** Tools marked `defer_loading`, as most of Claude
  Code's are, stay out of the initial tool list until a `tool_reference` or
  `tool_addition` block loads them. Their definitions are emitted in a native
  `[AVAILABLE_TOOLS]` block right before that tool result or user turn, so the
  prompt before it stays cached. Anthropic's hosted tool search can't run here;
  if a request relies on it, all tools are listed at the start.
- **Claude Code's billing header.** Claude Code starts its system prompt with an
  `x-anthropic-billing-header` block that differs in every conversation. The
  server drops it, so conversations can share a cached system prompt and tools.
- **Context window.** `serve` defaults to 131,072 tokens for resident Nano and
  32,768 when experts stream from the SSD. Change it with `--max-context`, up to
  the 1,048,576 tokens the models support. Memory usually runs out first: a full
  window takes about 8 KB per token on Nano, so 128k needs 1 GiB and 1M needs
  7.7 GiB on top of the weights. The copy that lets a chat continue without
  rereading can take as much again in RAM. If GPU memory has less room than the window, the
  server prints how much fits at startup and applies that as the limit. On a
  48 GB Mac with resident Nano that should be about 270,000 tokens (calculated, not
  measured). Reading takes time too: at about 340 tokens per second, a new
  270,000-token prompt takes around 13 minutes.
- **Long prompts.** A prompt that doesn't fit the context window returns HTTP
  400 with `prompt is too long`. While a prompt is being read, a streaming
  response sends a ping about every 10 seconds.
  Responses streams send it as a `keepalive` event, because Codex gives up after
  five minutes without an event and doesn't count SSE comments.
- **Cut-off tool calls.** If a reply reaches the token limit or fills the
  context window inside a tool call, that call isn't sent, because its name or
  arguments may be incomplete. The reply still ends with `length`,
  `max_tokens` or the status `incomplete`, and includes any calls it finished earlier.
- **Disconnects.** When a client disconnects, its request stops, even while the
  prompt is still being read. The next request with the same prompt continues
  from the part already read.
- **Paused clients.** A client that stops reading doesn't hold up other requests.
  The rest of its reply waits in memory until it reads again or disconnects.
- **Control tokens.** Text such as `[INST]` or `</s>` in a message, file or tool
  result is passed to the model as plain text.

### Responses requests

- **Nothing is stored.** Send the whole conversation in `input` every time, as Codex
  does. `previous_response_id`, `conversation` and `item_reference` items return HTTP
  400. `store` is accepted, but replies always say `"store": false`.
- **Input.** `input` is a string or a list of messages, `function_call`,
  `custom_tool_call`, their outputs and `reasoning` items. Leading `system` and
  `developer` messages join `instructions`. Later ones reach the model as a user turn
  in `<system-reminder>` tags. Other item types return HTTP 400, except records of
  OpenAI's own tools such as `web_search_call`, which are skipped.
- **Reasoning.** The model's reasoning comes back as `reasoning_text` in a `reasoning`
  item, with an empty `summary`. Send the item back to keep it in the conversation.
  Encrypted reasoning and summaries from other models are ignored.
- **Tools.** The model sees every tool as a function. One in a `namespace` is called
  `namespace__name` in the prompt, and a `custom` tool takes its text in one string
  argument. Replies use the client's own names and item types. A custom tool's grammar
  is only described to the model, not enforced. Hosted tools such as `web_search`
  can't run here, so the model isn't offered them, and requiring one returns HTTP 400.
- **Not supported.** `background`, `prompt`, files, audio, and a `text.format` other
  than `text` return HTTP 400. That includes `codex exec --output-schema`.
  `parallel_tool_calls: false` is ignored, as it is in Chat Completions.
