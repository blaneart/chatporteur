# Local API

[Quick start](../README.md#try-it) · [MLX browser chat](MLX.md)

## From the app

Load Nano, then expand **Local API server** in the inspector. The app enables
it by default and shares the loaded model with chat. It prefers port `8766`
and can choose a nearby port if that one is busy. Use the address shown in the app.

## From the terminal

If you want to run without the app, unload the model in the app first.
From the repository root, run the following after [setup](../README.md#chat-with-nano).

```bash
swift/.build/release/mistral-fast-swift serve models/nemochonk-nano-oq2e \
  --host 127.0.0.1 --port 8766
```

Wait for the listening message. Use Ctrl-C to stop the server. Keep the listener
on loopback. The server does not require an API key.

## Send a request

In another terminal, set `base` to the address shown by the app or CLI.
Use the model ID from `/v1/models` if your local directory has a different name.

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

The Swift server also implements `POST /v1/messages/count_tokens`. Both chat
formats support streaming and tool-call messages. A client decides which tools
to run and sends back the results. See the [wire formats](../swift/Sources/MistralFastCore/Server/APIProtocol.swift)
and [request tests](../swift/Tests/MistralFastAppTests/ServerProtocolTests.swift)
for the supported fields.
