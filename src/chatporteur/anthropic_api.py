"""Anthropic Messages API (``/v1/messages``) translation layer for :class:`MistralServer`.

Translates Anthropic requests into the internal OpenAI-style chat payload consumed by
``MistralServer.run_chat`` and renders Mistral 5 output (``[THINK]`` / ``[TOOL_CALLS]``) back
into Anthropic content blocks, both as a single JSON message and as incremental SSE events.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
import json
from typing import Any
import uuid

from .models.tokenizer import ParsedOutput, parse_mistral5_output

THINK_OPEN = "[THINK]"
THINK_CLOSE = "[/THINK]"
TOOL_CALLS = "[TOOL_CALLS]"


class AnthropicRequestError(ValueError):
    """Malformed Anthropic request (rendered as an ``invalid_request_error``)."""


def new_message_id() -> str:
    return f"msg_{uuid.uuid4().hex[:24]}"


def new_tool_use_id() -> str:
    return f"toolu_{uuid.uuid4().hex[:24]}"


def error_body(message: str, kind: str = "invalid_request_error") -> dict[str, Any]:
    return {"type": "error", "error": {"type": kind, "message": message}}


# ---------------------------------------------------------------------------
# Request translation
# ---------------------------------------------------------------------------


def _blocks(content: Any) -> list[dict[str, Any]]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, dict):
        return [content]
    if isinstance(content, list):
        return [b if isinstance(b, dict) else {"type": "text", "text": str(b)} for b in content]
    raise AnthropicRequestError(f"unsupported content type: {type(content).__name__}")


def _text_of(content: Any) -> str:
    """Concatenate text blocks (images/documents are replaced by a short placeholder)."""
    parts: list[str] = []
    for b in _blocks(content):
        t = b.get("type")
        if t == "text":
            parts.append(str(b.get("text", "")))
        elif t in ("image", "document"):
            parts.append(f"[{t} omitted]")
    return "\n".join(p for p in parts if p)


def system_to_text(system: Any) -> str:
    return _text_of(system)


def translate_messages(messages: Any) -> list[dict[str, Any]]:
    """Anthropic ``messages`` -> OpenAI/Mistral chat messages (``tool_result`` -> ``role="tool"``)."""
    if not isinstance(messages, list):
        raise AnthropicRequestError("`messages` must be a list")
    out: list[dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            raise AnthropicRequestError("each message must be an object")
        role = m.get("role")
        blocks = _blocks(m.get("content"))
        if role == "user":
            texts: list[str] = []

            def _flush(texts: list[str] = texts) -> None:
                if texts:
                    out.append({"role": "user", "content": "\n".join(texts)})
                    texts.clear()

            for b in blocks:
                t = b.get("type")
                if t == "tool_result":
                    _flush()
                    body = _text_of(b.get("content"))
                    if b.get("is_error"):
                        body = f"Error: {body}" if body else "Error"
                    out.append(
                        {"role": "tool", "tool_call_id": str(b.get("tool_use_id", "")), "content": body}
                    )
                elif t == "text":
                    texts.append(str(b.get("text", "")))
                elif t in ("image", "document"):
                    texts.append(f"[{t} omitted]")
            _flush()
        elif role == "assistant":
            reasoning: list[str] = []
            text: list[str] = []
            calls: list[dict[str, Any]] = []
            for b in blocks:
                t = b.get("type")
                if t == "thinking":
                    reasoning.append(str(b.get("thinking", "")))
                elif t == "text":
                    text.append(str(b.get("text", "")))
                elif t == "tool_use":
                    calls.append(
                        {
                            "id": str(b.get("id") or new_tool_use_id()),
                            "type": "function",
                            "function": {
                                "name": str(b.get("name", "")),
                                "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False),
                            },
                        }
                    )
                # redacted_thinking and unknown blocks are dropped.
            msg: dict[str, Any] = {"role": "assistant", "content": "".join(text)}
            if reasoning and any(reasoning):
                msg["reasoning_content"] = "".join(reasoning)
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        else:
            raise AnthropicRequestError(f"unsupported message role: {role!r}")
    return out


def translate_tools(tools: Any) -> list[dict[str, Any]] | None:
    """Anthropic tool schemas -> OpenAI/Mistral ``{"type": "function", "function": {...}}``."""
    if not tools:
        return None
    out: list[dict[str, Any]] = []
    for t in tools:
        if not isinstance(t, dict) or "name" not in t:
            continue
        if "input_schema" not in t and t.get("type") not in (None, "custom"):
            continue  # Anthropic server tools (web_search, bash_20250124, ...) are not executable here.
        fn: dict[str, Any] = {"name": t["name"]}
        if t.get("description"):
            fn["description"] = t["description"]
        fn["parameters"] = t.get("input_schema") or {"type": "object", "properties": {}}
        out.append({"type": "function", "function": fn})
    return out or None


def thinking_to_effort(thinking: Any) -> str | None:
    if not isinstance(thinking, dict):
        return None
    kind = thinking.get("type")
    if kind == "disabled":
        return "none"
    if kind in ("enabled", "adaptive"):
        budget = thinking.get("budget_tokens")
        if budget is None:
            return "high"
        budget = int(budget)
        if budget <= 1024:
            return "low"
        if budget <= 4096:
            return "medium"
        return "high"
    return None


def anthropic_to_chat_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Translate a full Anthropic Messages request into a ``MistralServer.run_chat`` payload."""
    if not isinstance(payload, dict):
        raise AnthropicRequestError("request body must be a JSON object")
    messages = translate_messages(payload.get("messages") or [])
    system = system_to_text(payload.get("system"))
    if system:
        messages = [{"role": "system", "content": system}, *messages]
    chat: dict[str, Any] = {"messages": messages}
    tools = translate_tools(payload.get("tools"))
    tool_choice = payload.get("tool_choice")
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "none":
        tools = None
    if tools:
        chat["tools"] = tools
    effort = payload.get("reasoning_effort") or thinking_to_effort(payload.get("thinking"))
    if effort:
        chat["reasoning_effort"] = str(effort)
    if payload.get("max_tokens") is not None:
        chat["max_tokens"] = int(payload["max_tokens"])
    for key in ("temperature", "top_p", "min_p", "speculative", "kv_quant"):
        if payload.get(key) is not None:
            chat[key] = payload[key]
    return chat


def stop_sequences_of(payload: dict[str, Any]) -> list[str]:
    seqs = payload.get("stop_sequences") or []
    if isinstance(seqs, str):
        seqs = [seqs]
    return [str(s) for s in seqs if s]


# ---------------------------------------------------------------------------
# Response rendering
# ---------------------------------------------------------------------------


def find_stop(text: str, stop_sequences: Iterable[str]) -> tuple[int, str] | None:
    """Earliest ``(index, sequence)`` match of any stop sequence in ``text``."""
    best: tuple[int, str] | None = None
    for s in stop_sequences:
        i = text.find(s)
        if i >= 0 and (best is None or i < best[0]):
            best = (i, s)
    return best


def parse_tool_input(arguments: str) -> dict[str, Any]:
    try:
        val = json.loads(arguments) if arguments.strip() else {}
    except json.JSONDecodeError:
        return {"_raw_arguments": arguments}
    return val if isinstance(val, dict) else {"value": val}


def tool_use_blocks(parsed_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "tool_use",
            "id": new_tool_use_id(),
            "name": c["function"]["name"],
            "input": parse_tool_input(c["function"]["arguments"]),
        }
        for c in parsed_calls
    ]


def usage_dict(stats: Any, *, output_tokens: int | None = None) -> dict[str, int]:
    cached = int(getattr(stats, "cached_prefix_tokens", 0) or 0)
    prompt = int(getattr(stats, "prompt_tokens", 0) or 0)
    return {
        "input_tokens": max(0, prompt - cached),
        "output_tokens": int(getattr(stats, "generated_tokens", 0) if output_tokens is None else output_tokens),
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": cached,
    }


def build_message(
    raw_text: str,
    stats: Any,
    *,
    model: str,
    max_tokens: int,
    stop_sequences: list[str] | None = None,
    message_id: str | None = None,
) -> dict[str, Any]:
    """Render a finished Mistral 5 generation as an Anthropic ``message`` object."""
    parsed: ParsedOutput = parse_mistral5_output(raw_text)
    content_text = parsed.content
    tool_calls = parsed.tool_calls
    stop_reason = "end_turn"
    stop_sequence: str | None = None
    hit = find_stop(content_text, stop_sequences or [])
    if hit is not None:
        content_text = content_text[: hit[0]].rstrip()
        tool_calls = []
        stop_reason, stop_sequence = "stop_sequence", hit[1]
    elif tool_calls:
        stop_reason = "tool_use"
    elif int(getattr(stats, "generated_tokens", 0)) >= max_tokens:
        stop_reason = "max_tokens"

    content: list[dict[str, Any]] = []
    if parsed.reasoning:
        content.append({"type": "thinking", "thinking": parsed.reasoning, "signature": ""})
    if content_text:
        content.append({"type": "text", "text": content_text})
    content.extend(tool_use_blocks(tool_calls))
    if not content:
        content.append({"type": "text", "text": ""})
    return {
        "id": message_id or new_message_id(),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": stop_sequence,
        "usage": usage_dict(stats),
    }


# ---------------------------------------------------------------------------
# Incremental streaming
# ---------------------------------------------------------------------------


def _partial_suffix(buf: str, tag: str) -> int:
    """Length of the longest suffix of ``buf`` that is a proper prefix of ``tag``."""
    for k in range(min(len(buf), len(tag) - 1), 0, -1):
        if tag.startswith(buf[-k:]):
            return k
    return 0


class ThinkSplitter:
    """Incrementally split raw Mistral 5 output into ``("thinking"|"text"|"tool", str)`` pieces.

    Tags may be split across arbitrary chunk boundaries; any trailing characters that could still
    become a tag are held back until disambiguated. Everything after ``[TOOL_CALLS]`` is emitted as
    ``"tool"`` (raw ``name[ARGS]{json}`` text, to be parsed on completion). Leading whitespace of
    the thinking and text segments is dropped, matching :func:`parse_mistral5_output`.
    """

    def __init__(self) -> None:
        self.mode = "text"
        self._buf = ""
        self._seen_think = False
        self._lstrip = True

    def _tags(self) -> list[str]:
        if self.mode == "thinking":
            return [THINK_CLOSE]
        if self.mode == "text":
            return [TOOL_CALLS] if self._seen_think else [THINK_OPEN, TOOL_CALLS]
        return []

    def _emit(self, out: list[tuple[str, str]], kind: str, text: str) -> None:
        if self._lstrip and kind != "tool":
            text = text.lstrip()
            if not text:
                return
            self._lstrip = False
        if not text:
            return
        if out and out[-1][0] == kind:
            out[-1] = (kind, out[-1][1] + text)
        else:
            out.append((kind, text))

    def feed(self, chunk: str) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        self._buf += chunk
        while self._buf:
            tags = self._tags()
            if not tags:
                self._emit(out, self.mode, self._buf)
                self._buf = ""
                break
            hits = [(self._buf.find(t), t) for t in tags]
            hits = [h for h in hits if h[0] >= 0]
            if hits:
                idx, tag = min(hits)
                self._emit(out, self.mode, self._buf[:idx])
                self._buf = self._buf[idx + len(tag) :]
                if tag == THINK_OPEN:
                    self.mode, self._seen_think, self._lstrip = "thinking", True, True
                elif tag == THINK_CLOSE:
                    self.mode, self._lstrip = "text", True
                else:
                    self.mode = "tool"
                continue
            hold = max(_partial_suffix(self._buf, t) for t in tags)
            self._emit(out, self.mode, self._buf[: len(self._buf) - hold])
            self._buf = self._buf[len(self._buf) - hold :]
            break
        return out

    def flush(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        if self._buf:
            self._emit(out, self.mode, self._buf)
            self._buf = ""
        return out


class StopSequenceFilter:
    """Hold back streamed text until it cannot be the start of a stop sequence."""

    def __init__(self, stop_sequences: list[str]) -> None:
        self.stops = [s for s in stop_sequences if s]
        self._buf = ""
        self.matched: str | None = None

    def feed(self, text: str) -> str:
        if self.matched is not None:
            return ""
        if not self.stops:
            return text
        self._buf += text
        hit = find_stop(self._buf, self.stops)
        if hit is not None:
            self.matched = hit[1]
            out, self._buf = self._buf[: hit[0]], ""
            return out
        hold = max(_partial_suffix(self._buf, s) for s in self.stops)
        out = self._buf[: len(self._buf) - hold]
        self._buf = self._buf[len(self._buf) - hold :]
        return out

    def flush(self) -> str:
        out, self._buf = ("" if self.matched is not None else self._buf), ""
        return out


def sse_frame(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


def stream_message_events(
    run_events: Iterator[dict[str, Any]],
    *,
    model: str,
    max_tokens: int,
    stop_sequences: list[str] | None = None,
    message_id: str | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Turn ``MistralServer.run_chat`` events into Anthropic SSE ``(event, data)`` pairs.

    ``message_start`` is emitted with the first engine event (after prefill), so it carries the
    exact ``input_tokens`` / ``cache_read_input_tokens`` split from the prefix cache.
    """
    msg_id = message_id or new_message_id()
    splitter = ThinkSplitter()
    stopper = StopSequenceFilter(stop_sequences or [])
    started = False
    index = -1
    open_kind: str | None = None
    tool_raw = ""
    final_stats: Any = None

    def _message_start(stats: Any) -> tuple[str, dict[str, Any]]:
        message = {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": usage_dict(stats, output_tokens=0),
        }
        return "message_start", {"type": "message_start", "message": message}

    def _start_block(block: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}

    def _delta(delta: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return "content_block_delta", {"type": "content_block_delta", "index": index, "delta": delta}

    def _close() -> Iterator[tuple[str, dict[str, Any]]]:
        nonlocal open_kind
        if open_kind is None:
            return
        if open_kind == "thinking":
            yield _delta({"type": "signature_delta", "signature": ""})
        yield "content_block_stop", {"type": "content_block_stop", "index": index}
        open_kind = None

    def _write(kind: str, text: str) -> Iterator[tuple[str, dict[str, Any]]]:
        nonlocal index, open_kind
        if not text:
            return
        if open_kind != kind:
            yield from _close()
            index += 1
            open_kind = kind
            if kind == "thinking":
                yield _start_block({"type": "thinking", "thinking": "", "signature": ""})
            else:
                yield _start_block({"type": "text", "text": ""})
        if kind == "thinking":
            yield _delta({"type": "thinking_delta", "thinking": text})
        else:
            yield _delta({"type": "text_delta", "text": text})

    def _piece(kind: str, text: str) -> Iterator[tuple[str, dict[str, Any]]]:
        nonlocal tool_raw
        if stopper.matched is not None:
            return
        if kind == "tool":
            tool_raw += text
        elif kind == "text":
            yield from _write("text", stopper.feed(text))
        else:
            yield from _write(kind, text)

    for ev in run_events:
        if not started:
            started = True
            yield _message_start(ev.get("stats"))
            yield "ping", {"type": "ping"}
        if ev["type"] == "delta":
            for kind, text in splitter.feed(ev["text"]):
                yield from _piece(kind, text)
        elif ev["type"] == "done":
            final_stats = ev["stats"]
    if not started:
        yield _message_start(None)
    for kind, text in splitter.flush():
        yield from _piece(kind, text)
    yield from _write("text", stopper.flush())
    yield from _close()

    stop_reason = "end_turn"
    if stopper.matched is not None:
        stop_reason = "stop_sequence"
    elif tool_raw:
        calls = parse_mistral5_output(TOOL_CALLS + tool_raw).tool_calls
        for block in tool_use_blocks(calls):
            index += 1
            partial = json.dumps(block.pop("input"), ensure_ascii=False)
            yield _start_block({**block, "input": {}})
            yield _delta({"type": "input_json_delta", "partial_json": partial})
            yield "content_block_stop", {"type": "content_block_stop", "index": index}
        if calls:
            stop_reason = "tool_use"
    if stop_reason == "end_turn" and int(getattr(final_stats, "generated_tokens", 0) or 0) >= max_tokens:
        stop_reason = "max_tokens"

    if index < 0:  # Anthropic clients expect at least one content block.
        index = 0
        yield _start_block({"type": "text", "text": ""})
        yield "content_block_stop", {"type": "content_block_stop", "index": 0}

    yield (
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": stopper.matched},
            "usage": usage_dict(final_stats),
        },
    )
    yield "message_stop", {"type": "message_stop"}
