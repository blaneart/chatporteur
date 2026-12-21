"""Anthropic Messages API (/v1/messages) translation, streaming splitter, and live loopback tests."""

from __future__ import annotations

from collections.abc import Iterator
import json
import threading
from typing import Any
import urllib.error
import urllib.request

import mlx.core as mx
import pytest

from mistral_fast.anthropic_api import (
    AnthropicRequestError,
    StopSequenceFilter,
    ThinkSplitter,
    anthropic_to_chat_payload,
    build_message,
    stream_message_events,
    thinking_to_effort,
    translate_messages,
    translate_tools,
)
from mistral_fast.speculative import SpeculativeStats

gpu_only = pytest.mark.skipif(mx.default_device() != mx.gpu, reason="Metal GPU required")

# ---------------------------------------------------------------------------
# Request translation
# ---------------------------------------------------------------------------


def test_system_string_and_block_list():
    a = anthropic_to_chat_payload({"system": "Be terse.", "messages": [{"role": "user", "content": "hi"}]})
    assert a["messages"] == [
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": "hi"},
    ]
    b = anthropic_to_chat_payload(
        {
            "system": [
                {"type": "text", "text": "Be terse.", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Use English."},
            ],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        }
    )
    assert b["messages"][0] == {"role": "system", "content": "Be terse.\nUse English."}
    assert b["messages"][1] == {"role": "user", "content": "hi"}
    assert "tools" not in b and "reasoning_effort" not in b


def test_messages_tool_use_and_tool_result_roundtrip():
    msgs = translate_messages(
        [
            {"role": "user", "content": "weather in Paris?"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "need tool", "signature": "x"},
                    {"type": "text", "text": "Checking."},
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "18C sunny"},
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_2",
                        "content": [{"type": "text", "text": "boom"}],
                        "is_error": True,
                    },
                    {"type": "text", "text": "thanks"},
                ],
            },
        ]
    )
    assert msgs[0] == {"role": "user", "content": "weather in Paris?"}
    assert msgs[1] == {
        "role": "assistant",
        "content": "Checking.",
        "reasoning_content": "need tool",
        "tool_calls": [
            {
                "id": "toolu_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
            }
        ],
    }
    assert msgs[2] == {"role": "tool", "tool_call_id": "toolu_1", "content": "18C sunny"}
    assert msgs[3] == {"role": "tool", "tool_call_id": "toolu_2", "content": "Error: boom"}
    assert msgs[4] == {"role": "user", "content": "thanks"}


def test_translated_history_renders_through_mistral_template():
    from mistral_fast.models.tokenizer import Mistral5Tokenizer

    tok = Mistral5Tokenizer(_ScriptTok())
    chat = anthropic_to_chat_payload(
        {
            "system": "S",
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "f", "input": {"a": 1}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "r"}]},
            ],
            "tools": [{"name": "f", "description": "d", "input_schema": {"type": "object"}}],
        }
    )
    text = tok.render_chat(chat["messages"], tools=chat["tools"])
    assert text.startswith("<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][AVAILABLE_TOOLS]")
    assert '[INST]q[/INST][TOOL_CALLS]f[ARGS]{"a": 1}</s>[TOOL_RESULTS]r[/TOOL_RESULTS]' in text


def test_tools_schema_translation():
    tools = translate_tools(
        [
            {
                "name": "get_weather",
                "description": "Weather lookup",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
            {"name": "noargs"},
            {"type": "web_search_20250305", "name": "web_search"},
        ]
    )
    assert tools == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather lookup",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        },
        {"type": "function", "function": {"name": "noargs", "parameters": {"type": "object", "properties": {}}}},
    ]
    assert translate_tools(None) is None and translate_tools([]) is None
    none_choice = anthropic_to_chat_payload(
        {"messages": [], "tools": [{"name": "x", "input_schema": {}}], "tool_choice": {"type": "none"}}
    )
    assert "tools" not in none_choice


@pytest.mark.parametrize(
    ("thinking", "effort"),
    [
        ({"type": "disabled"}, "none"),
        ({"type": "enabled", "budget_tokens": 1024}, "low"),
        ({"type": "enabled", "budget_tokens": 1025}, "medium"),
        ({"type": "enabled", "budget_tokens": 4096}, "medium"),
        ({"type": "enabled", "budget_tokens": 4097}, "high"),
        ({"type": "enabled"}, "high"),
        (None, None),
    ],
)
def test_thinking_budget_mapping(thinking, effort):
    assert thinking_to_effort(thinking) == effort
    chat = anthropic_to_chat_payload({"messages": [], "thinking": thinking})
    assert chat.get("reasoning_effort") == effort


def test_explicit_reasoning_effort_and_sampling_passthrough():
    chat = anthropic_to_chat_payload(
        {
            "messages": [],
            "thinking": {"type": "disabled"},
            "reasoning_effort": "medium",
            "max_tokens": 77,
            "temperature": 0.5,
            "top_p": 0.9,
        }
    )
    assert chat["reasoning_effort"] == "medium"
    assert (chat["max_tokens"], chat["temperature"], chat["top_p"]) == (77, 0.5, 0.9)


def test_invalid_requests_raise():
    with pytest.raises(AnthropicRequestError):
        anthropic_to_chat_payload({"messages": "nope"})
    with pytest.raises(AnthropicRequestError):
        anthropic_to_chat_payload({"messages": [{"role": "system", "content": "x"}]})


# ---------------------------------------------------------------------------
# Non-streaming response rendering
# ---------------------------------------------------------------------------


def _stats(prompt=10, cached=4, gen=5) -> SpeculativeStats:
    return SpeculativeStats(prompt_tokens=prompt, cached_prefix_tokens=cached, generated_tokens=gen)


def test_build_message_thinking_text_and_usage():
    msg = build_message("[THINK] hmm [/THINK]\nHello!", _stats(), model="m", max_tokens=100)
    assert msg["id"].startswith("msg_") and msg["type"] == "message" and msg["role"] == "assistant"
    assert msg["content"] == [
        {"type": "thinking", "thinking": "hmm", "signature": ""},
        {"type": "text", "text": "Hello!"},
    ]
    assert msg["stop_reason"] == "end_turn" and msg["stop_sequence"] is None
    assert msg["usage"] == {
        "input_tokens": 6,
        "output_tokens": 5,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 4,
    }


def test_build_message_tool_use_max_tokens_and_stop_sequence():
    msg = build_message(
        'Sure.[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}', _stats(), model="m", max_tokens=100
    )
    assert msg["stop_reason"] == "tool_use"
    assert msg["content"][0] == {"type": "text", "text": "Sure."}
    tu = msg["content"][1]
    assert tu["type"] == "tool_use" and tu["id"].startswith("toolu_")
    assert (tu["name"], tu["input"]) == ("get_weather", {"city": "Paris"})

    assert build_message("abc", _stats(gen=8), model="m", max_tokens=8)["stop_reason"] == "max_tokens"

    hit = build_message("one two STOP three", _stats(), model="m", max_tokens=100, stop_sequences=["STOP", "two"])
    assert hit["content"] == [{"type": "text", "text": "one"}]
    assert (hit["stop_reason"], hit["stop_sequence"]) == ("stop_sequence", "two")


# ---------------------------------------------------------------------------
# Incremental [THINK] splitter
# ---------------------------------------------------------------------------

RAW = "[THINK]Let me [think] about it.[/THINK]\n\nThe answer is [42].[TOOL_CALLS]calc[ARGS]{\"x\": 1}"


def _split(raw: str, size: int) -> list[tuple[str, str]]:
    sp = ThinkSplitter()
    merged: list[tuple[str, str]] = []
    pieces = [p for i in range(0, len(raw), size) for p in sp.feed(raw[i : i + size])] + sp.flush()
    for kind, text in pieces:
        if merged and merged[-1][0] == kind:
            merged[-1] = (kind, merged[-1][1] + text)
        else:
            merged.append((kind, text))
    return merged


@pytest.mark.parametrize("size", [1, 2, 3, 5, 7, 1000])
def test_think_splitter_arbitrary_chunking(size):
    assert _split(RAW, size) == [
        ("thinking", "Let me [think] about it."),
        ("text", "The answer is [42]."),
        ("tool", 'calc[ARGS]{"x": 1}'),
    ]


@pytest.mark.parametrize("size", [1, 3])
def test_think_splitter_edge_cases(size):
    assert _split("plain [THIN text", size) == [("text", "plain [THIN text")]
    assert _split("[THINK]unterminated [/THI", size) == [("thinking", "unterminated [/THI")]
    # A second [THINK] after reasoning closed is literal text.
    assert _split("[THINK]a[/THINK]b[THINK]c", size) == [("thinking", "a"), ("text", "b[THINK]c")]


def test_think_splitter_holds_partial_tag_until_disambiguated():
    sp = ThinkSplitter()
    assert sp.feed("[TH") == []
    assert sp.feed("INK]r") == [("thinking", "r")]
    assert sp.feed("[/") == []
    assert sp.feed("x") == [("thinking", "[/x")]


@pytest.mark.parametrize("size", [1, 3])
def test_stop_sequence_filter_chunked(size):
    f = StopSequenceFilter(["END!"])
    text = "abc EN def END! tail"
    out = "".join(f.feed(text[i : i + size]) for i in range(0, len(text), size)) + f.flush()
    assert out == "abc EN def " and f.matched == "END!"


def _fake_run(raw: str, size: int, gen: int = 3) -> Iterator[dict[str, Any]]:
    st = _stats(gen=gen)
    for i in range(0, len(raw), size):
        yield {"type": "delta", "text": raw[i : i + size], "stats": st}
    yield {"type": "done", "text": raw, "stats": st}


@pytest.mark.parametrize("size", [1, 3, 1000])
def test_stream_events_with_thinking_text_and_tool(size):
    events = list(stream_message_events(_fake_run(RAW, size), model="m", max_tokens=100))
    names = [n for n, _ in events]
    assert names[:2] == ["message_start", "ping"] and names[-2:] == ["message_delta", "message_stop"]
    start = events[0][1]["message"]
    assert start["usage"]["cache_read_input_tokens"] == 4 and start["usage"]["input_tokens"] == 6
    blocks = [d["content_block"] for n, d in events if n == "content_block_start"]
    assert [b["type"] for b in blocks] == ["thinking", "text", "tool_use"]
    assert [d["index"] for n, d in events if n == "content_block_stop"] == [0, 1, 2]
    thinking = "".join(d["delta"].get("thinking", "") for n, d in events if n == "content_block_delta")
    text = "".join(d["delta"].get("text", "") for n, d in events if n == "content_block_delta")
    pj = "".join(d["delta"].get("partial_json", "") for n, d in events if n == "content_block_delta")
    assert thinking == "Let me [think] about it." and text == "The answer is [42]."
    assert json.loads(pj) == {"x": 1} and blocks[2]["name"] == "calc"
    md = events[-2][1]
    assert md["delta"] == {"stop_reason": "tool_use", "stop_sequence": None}
    assert md["usage"]["output_tokens"] == 3


def test_stream_events_stop_sequence_and_empty_output():
    events = list(
        stream_message_events(_fake_run("Hello STOP world", 2), model="m", max_tokens=100, stop_sequences=["STOP"])
    )
    text = "".join(d["delta"].get("text", "") for n, d in events if n == "content_block_delta")
    assert text == "Hello "
    assert events[-2][1]["delta"] == {"stop_reason": "stop_sequence", "stop_sequence": "STOP"}

    empty = list(stream_message_events(_fake_run("", 1, gen=0), model="m", max_tokens=100))
    assert [n for n, _ in empty] == [
        "message_start", "ping", "content_block_start", "content_block_stop", "message_delta", "message_stop",
    ]


# ---------------------------------------------------------------------------
# Live loopback HTTP against MistralServer (tiny synthetic NemoChonk)
# ---------------------------------------------------------------------------


class _ScriptTok:
    """Fake inner tokenizer: generated ids decode to a prefix of ``script`` (one char per token)."""

    bos_token_id = 1
    eos_token_id = 10**6  # unreachable: generation always runs to max_tokens
    bos_token = "<s>"
    eos_token = "</s>"
    script = ""

    def __init__(self) -> None:
        from mistral_fast.models.tokenizer import MISTRAL5_CHAT_TEMPLATE

        self.chat_template = MISTRAL5_CHAT_TEMPLATE

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [10 + (ord(c) % 400) for c in text] or [10]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self.script[: len(ids)]


@pytest.fixture(scope="module")
def live():
    from mistral_fast.models.tokenizer import Mistral5Tokenizer
    from mistral_fast.server import MistralServer, ServerConfig
    from tests.test_model_and_speculative import _make_mini_nemochonk

    inner = _ScriptTok()
    srv = MistralServer(_make_mini_nemochonk(), Mistral5Tokenizer(inner), ServerConfig(port=0))
    httpd = srv.make_httpd()
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield srv, inner, f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        srv.worker.close()


def _post(url: str, body: dict[str, Any], headers: dict[str, str] | None = None) -> tuple[int, bytes]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


ANTHROPIC_HEADERS = {"x-api-key": "", "anthropic-version": "2023-06-01"}
SCRIPT = "[THINK]Let me think.[/THINK]Hello world, all good!"


@gpu_only
def test_live_messages_non_streaming(live):
    _, tok, base = live
    tok.script = SCRIPT
    body = {
        "model": "claude-sonnet-4-5",
        "max_tokens": len(SCRIPT),
        "system": [{"type": "text", "text": "sys"}],
        "messages": [{"role": "user", "content": "hi there"}],
        "thinking": {"type": "enabled", "budget_tokens": 2000},
    }
    status, raw = _post(f"{base}/v1/messages?beta=true", body, ANTHROPIC_HEADERS)
    assert status == 200
    msg = json.loads(raw)
    assert msg["type"] == "message" and msg["role"] == "assistant" and msg["model"] == "claude-sonnet-4-5"
    assert msg["content"] == [
        {"type": "thinking", "thinking": "Let me think.", "signature": ""},
        {"type": "text", "text": "Hello world, all good!"},
    ]
    assert msg["stop_reason"] == "max_tokens" and msg["usage"]["output_tokens"] == len(SCRIPT)
    assert msg["usage"]["cache_read_input_tokens"] == 0

    # Identical prompt again: exact PrefixCache hit is surfaced as cache_read_input_tokens.
    _, raw2 = _post(f"{base}/v1/messages", body, ANTHROPIC_HEADERS)
    again = json.loads(raw2)
    assert again["usage"]["cache_read_input_tokens"] > 0
    assert again["content"] == msg["content"]

    # Stop sequence trims the text and reports the match.
    _, raw3 = _post(f"{base}/v1/messages", {**body, "stop_sequences": ["world"]}, ANTHROPIC_HEADERS)
    stopped = json.loads(raw3)
    assert stopped["content"][-1] == {"type": "text", "text": "Hello"}
    assert (stopped["stop_reason"], stopped["stop_sequence"]) == ("stop_sequence", "world")


def _sse_events(raw: bytes) -> list[tuple[str, dict[str, Any]]]:
    out = []
    for frame in raw.decode().split("\n\n"):
        if not frame.strip():
            continue
        lines = frame.split("\n")
        assert lines[0].startswith("event: ") and lines[1].startswith("data: ")
        name, data = lines[0][7:], json.loads(lines[1][6:])
        assert data["type"] == name
        out.append((name, data))
    return out


@gpu_only
def test_live_messages_streaming_sse(live):
    _, tok, base = live
    tok.script = SCRIPT
    body = {
        "model": "local",
        "max_tokens": len(SCRIPT),
        "stream": True,
        "messages": [{"role": "user", "content": [{"type": "text", "text": "stream please"}]}],
    }
    status, raw = _post(f"{base}/v1/messages", body, ANTHROPIC_HEADERS)
    assert status == 200
    events = _sse_events(raw)
    collapsed: list[str] = []
    for name, _ in events:
        if name != "ping" and (not collapsed or collapsed[-1] != name):
            collapsed.append(name)
    assert collapsed == [
        "message_start",
        "content_block_start", "content_block_delta", "content_block_stop",  # thinking
        "content_block_start", "content_block_delta", "content_block_stop",  # text
        "message_delta",
        "message_stop",
    ]
    start = events[0][1]["message"]
    assert start["usage"]["input_tokens"] > 0 and "cache_read_input_tokens" in start["usage"]
    blocks = [d["content_block"]["type"] for n, d in events if n == "content_block_start"]
    assert blocks == ["thinking", "text"]
    thinking = "".join(d["delta"].get("thinking", "") for n, d in events if n == "content_block_delta")
    text = "".join(d["delta"].get("text", "") for n, d in events if n == "content_block_delta")
    assert thinking == "Let me think." and text == "Hello world, all good!"
    md = [d for n, d in events if n == "message_delta"][0]
    assert md["delta"]["stop_reason"] == "max_tokens" and md["usage"]["output_tokens"] == len(SCRIPT)


@gpu_only
def test_live_messages_streaming_tool_use(live):
    _, tok, base = live
    tok.script = '[THINK]Need weather.[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
    body = {
        "model": "local",
        "max_tokens": len(tok.script) + 4,
        "stream": True,
        "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
        "messages": [{"role": "user", "content": "weather?"}],
    }
    _, raw = _post(f"{base}/v1/messages", body)
    events = _sse_events(raw)
    blocks = [d["content_block"] for n, d in events if n == "content_block_start"]
    assert [b["type"] for b in blocks] == ["thinking", "tool_use"]
    assert blocks[1]["name"] == "get_weather" and blocks[1]["id"].startswith("toolu_")
    pj = "".join(d["delta"].get("partial_json", "") for n, d in events if n == "content_block_delta")
    assert json.loads(pj) == {"city": "Paris"}
    assert [d for n, d in events if n == "message_delta"][0]["delta"]["stop_reason"] == "tool_use"


@gpu_only
def test_live_count_tokens_and_errors(live):
    srv, _, base = live
    body = {
        "model": "local",
        "system": "sys",
        "messages": [{"role": "user", "content": "count me"}],
        "tools": [{"name": "f", "description": "d", "input_schema": {"type": "object"}}],
    }
    status, raw = _post(f"{base}/v1/messages/count_tokens", body, ANTHROPIC_HEADERS)
    assert status == 200
    expected = len(srv.encode_prompt(anthropic_to_chat_payload(body)))
    assert json.loads(raw) == {"input_tokens": expected} and expected > 0

    status, raw = _post(f"{base}/v1/messages", {"messages": [{"role": "bogus", "content": "x"}]})
    assert status == 400 and json.loads(raw)["type"] == "error"

    req = urllib.request.Request(f"{base}/v1/messages", method="OPTIONS")
    with urllib.request.urlopen(req) as r:
        assert r.status == 204
        assert "x-api-key" in r.headers["Access-Control-Allow-Headers"]


@gpu_only
def test_live_openai_and_health_intact(live):
    _, tok, base = live
    tok.script = "[THINK]r[/THINK]ok"
    status, raw = _post(
        f"{base}/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 18}
    )
    assert status == 200
    resp = json.loads(raw)
    assert resp["object"] == "chat.completion"
    assert resp["choices"][0]["message"] == {"role": "assistant", "content": "ok", "reasoning_content": "r"}

    status, raw = _post(
        f"{base}/v1/chat/completions",
        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 18, "stream": True},
    )
    lines = raw.decode().splitlines()
    assert lines[-2] == "data: [DONE]" or "data: [DONE]" in lines
    chunks = [json.loads(ln[6:]) for ln in lines if ln.startswith("data: {")]
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks) == "[THINK]r[/THINK]ok"

    with urllib.request.urlopen(f"{base}/health") as r:
        health = json.loads(r.read())
    assert health["status"] == "ok" and health["prefix_cache_entries"] >= 1
    with urllib.request.urlopen(f"{base}/v1/models") as r:
        assert json.loads(r.read())["object"] == "list"
