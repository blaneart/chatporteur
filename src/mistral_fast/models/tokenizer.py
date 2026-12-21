"""Mistral 5 (NemoChonk) tokenizer, chat template, and [THINK] / [TOOL_CALLS] stream parser."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any

from jinja2 import BaseLoader, Environment
from tokenizers import AddedToken, Regex, Tokenizer, decoders, pre_tokenizers, processors
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel, Split
from transformers import AutoTokenizer, PreTrainedTokenizerFast

MISTRAL5_CHAT_TEMPLATE = """\
{{- bos_token -}}
{%- if reasoning_effort is defined and reasoning_effort is not none -%}
    {%- set effort = reasoning_effort -%}
{%- elif enable_thinking is defined and not enable_thinking -%}
    {%- set effort = 'low' -%}
{%- else -%}
    {%- set effort = 'high' -%}
{%- endif -%}
{%- if effort in ['none', 'minimal'] -%}
    {%- set effort = 'low' -%}
{%- endif -%}
{%- set ns = namespace(first_user=true) -%}
{%- for message in messages -%}
    {%- if message['role'] == 'system' -%}
        {{- '[SYSTEM_PROMPT]' -}}
        {{- message['content'] if message['content'] is string else '' -}}
        {{- '[/SYSTEM_PROMPT]' -}}
    {%- elif message['role'] == 'user' -%}
        {%- if ns.first_user -%}
            {%- if tools is defined and tools -%}
                {{- '[AVAILABLE_TOOLS]' + (tools | tojson) + '[/AVAILABLE_TOOLS]' -}}
            {%- endif -%}
            {{- '[MODEL_SETTINGS]{"reasoning_effort": "' + effort + '"}[/MODEL_SETTINGS]' -}}
            {%- set ns.first_user = false -%}
        {%- endif -%}
        {{- '[INST]' -}}
        {{- message['content'] if message['content'] is string else '' -}}
        {{- '[/INST]' -}}
    {%- elif message['role'] == 'assistant' -%}
        {%- if message.get('reasoning_content') -%}
            {{- '[THINK]' + message['reasoning_content'] + '[/THINK]' -}}
        {%- endif -%}
        {%- if message.get('content') -%}
            {{- message['content'] -}}
        {%- endif -%}
        {%- if message.get('tool_calls') -%}
            {%- for tool_call in message['tool_calls'] -%}
                {%- set fn = tool_call['function'] if 'function' in tool_call else tool_call -%}
                {%- set args = fn['arguments'] if fn['arguments'] is string else (fn['arguments'] | tojson) -%}
                {{- '[TOOL_CALLS]' + fn['name'] + '[ARGS]' + args -}}
            {%- endfor -%}
        {%- endif -%}
        {%- if not (loop.last and continue_final_message is defined and continue_final_message) -%}
            {{- eos_token -}}
        {%- endif -%}
    {%- elif message['role'] == 'tool' -%}
        {{- '[TOOL_RESULTS]' -}}
        {{- message['content'] if message['content'] is string else '' -}}
        {{- '[/TOOL_RESULTS]' -}}
    {%- endif -%}
{%- endfor -%}
"""

_TOOL_CALL_RE = re.compile(r"\[TOOL_CALLS\]([^\[]+)\[ARGS\](.*?)(?=\[TOOL_CALLS\]|$)", re.DOTALL)


def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs), strict=True))


def _load_tekken_fast(tekken_path: Path) -> PreTrainedTokenizerFast:
    """Build a HuggingFace PreTrainedTokenizerFast directly from Mistral's tekken.json."""
    raw = json.loads(tekken_path.read_text(encoding="utf-8"))
    cfg = raw["config"]
    num_special = int(cfg["default_num_special_tokens"])
    vocab_size = int(cfg["default_vocab_size"])
    pattern = cfg["pattern"]
    b2u = _bytes_to_unicode()

    vocab: dict[str, int] = {}
    special_entries = raw.get("special_tokens") or []
    special_by_rank: dict[int, str] = {}
    for entry in special_entries:
        rank = int(entry["rank"])
        tok = entry["token_str"]
        special_by_rank[rank] = tok
        vocab[tok] = rank
    for rank in range(num_special):
        if rank not in special_by_rank:
            tok = f"<SPECIAL_{rank}>"
            special_by_rank[rank] = tok
            vocab[tok] = rank

    # Base vocabulary entries
    n_normal = vocab_size - num_special
    for entry in raw["vocab"][:n_normal]:
        rank = int(entry["rank"]) + num_special
        raw_bytes = base64.b64decode(entry["token_bytes"])
        tok_str = "".join(b2u[b] for b in raw_bytes)
        vocab[tok_str] = rank

    tok = Tokenizer(BPE(vocab=vocab, merges=[], byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            Split(Regex(pattern), behavior="isolated", invert=False),
            ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    tok.add_special_tokens(
        [AddedToken(special_by_rank[r], special=True) for r in sorted(special_by_rank)]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        chat_template=MISTRAL5_CHAT_TEMPLATE,
    )


@dataclass
class ParsedOutput:
    reasoning: str = ""
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


def parse_mistral5_output(text: str) -> ParsedOutput:
    """Split raw Mistral 5 output into reasoning ([THINK]...[/THINK]), content, and tool_calls."""
    reasoning = ""
    rest = text
    if "[THINK]" in rest:
        before, after = rest.split("[THINK]", 1)
        if "[/THINK]" in after:
            think_part, tail = after.split("[/THINK]", 1)
            reasoning = think_part.strip()
            rest = (before + tail).strip()
        else:
            # Unterminated reasoning (hit max_tokens mid-thought)
            return ParsedOutput(reasoning=after.strip(), content=before.strip())

    tool_calls: list[dict[str, Any]] = []
    if "[TOOL_CALLS]" in rest:
        first_idx = rest.index("[TOOL_CALLS]")
        content = rest[:first_idx].strip()
        tc_part = rest[first_idx:]
        for idx, match in enumerate(_TOOL_CALL_RE.finditer(tc_part)):
            name = match.group(1).strip()
            raw_args = match.group(2).strip()
            tool_calls.append(
                {
                    "id": f"call_{idx}",
                    "type": "function",
                    "function": {"name": name, "arguments": raw_args},
                }
            )
        return ParsedOutput(reasoning=reasoning, content=content, tool_calls=tool_calls)
    return ParsedOutput(reasoning=reasoning, content=rest)


class Mistral5Tokenizer:
    """Thin ergonomic wrapper over HF/Tekken tokenizer + Mistral 5 chat template."""

    def __init__(self, inner: Any, chat_template: str | None = None) -> None:
        self.inner = inner
        self.chat_template = chat_template or getattr(inner, "chat_template", None) or MISTRAL5_CHAT_TEMPLATE
        self._jinja_env = Environment(loader=BaseLoader(), autoescape=False)
        self._jinja_env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
        self._template = self._jinja_env.from_string(self.chat_template)
        self.bos_token_id: int = int(getattr(inner, "bos_token_id", 1) or 1)
        self.eos_token_id: int = int(getattr(inner, "eos_token_id", 2) or 2)
        self.bos_token: str = str(getattr(inner, "bos_token", "<s>") or "<s>")
        self.eos_token: str = str(getattr(inner, "eos_token", "</s>") or "</s>")

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        return list(self.inner.encode(text, add_special_tokens=add_special_tokens))

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        return str(self.inner.decode(ids, skip_special_tokens=skip_special_tokens))

    def render_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        reasoning_effort: str = "high",
        tools: list[dict[str, Any]] | None = None,
    ) -> str:
        return self._template.render(
            messages=messages,
            bos_token=self.bos_token,
            eos_token=self.eos_token,
            reasoning_effort=reasoning_effort,
            tools=tools,
        )

    def encode_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        reasoning_effort: str = "high",
        tools: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        rendered = self.render_chat(messages, reasoning_effort=reasoning_effort, tools=tools)
        return self.encode(rendered, add_special_tokens=False)


def load_tokenizer(model_path: Path) -> Mistral5Tokenizer:
    """Load tokenizer from tokenizer.json (oQ2e/oQ4e) or tekken.json (official Mistral)."""
    tpl_path = model_path / "chat_template.jinja"
    template = tpl_path.read_text(encoding="utf-8") if tpl_path.exists() else None
    if (model_path / "tokenizer.json").exists():
        tok = AutoTokenizer.from_pretrained(str(model_path), use_fast=True)
        return Mistral5Tokenizer(tok, chat_template=template)
    if (model_path / "tekken.json").exists():
        tok = _load_tekken_fast(model_path / "tekken.json")
        return Mistral5Tokenizer(tok, chat_template=template)
    raise FileNotFoundError(f"No tokenizer.json or tekken.json found in {model_path}")
