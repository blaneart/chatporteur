"""OpenAI- and Anthropic-compatible HTTP + SSE server with exact PrefixCache & native MTP telemetry."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
import queue
import socket
import threading
import time
from typing import Any
from urllib.parse import urlsplit
import uuid

from . import anthropic_api
from .cache import KVQuantMode, PrefixCache
from .models.nemochonk import NemoChonkModel
from .models.tokenizer import Mistral5Tokenizer, parse_mistral5_output
from .speculative import SpeculativeStats, iter_generate
from .streaming.streamer import collect_streaming_stats


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def ensure_port_available(host: str, port: int) -> None:
    """Fail fast (before loading weights) if ``host:port`` is already bound."""
    if port == 0:
        return
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
        except OSError as e:
            raise OSError(
                e.errno,
                f"Port {host}:{port} is already in use by another process; "
                f"pass --port <free port> ({e.strerror})",
            ) from e


@dataclass(frozen=True)
class ServerConfig:
    model_id: str = "nemochonk-nano-95b-a7b"
    host: str = "127.0.0.1"
    port: int = 8080
    speculative: bool = True
    use_mtp: bool = True
    use_pld: bool = True
    max_mtp_depth: int = 3
    kv_quant: KVQuantMode = "bf16"
    default_reasoning_effort: str = "high"
    prefix_cache_slots: int = 8


class _GPUWorker:
    """Serializes all Metal GPU inference onto a single dedicated thread."""

    def __init__(self) -> None:
        self._q: queue.Queue[tuple[Callable[[], Iterator[Any]], queue.Queue[Any]] | None] = (
            queue.Queue()
        )
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            fn, out_q = item
            try:
                for ev in fn():
                    out_q.put(ev)
            except BaseException as exc:
                out_q.put(exc)
            finally:
                out_q.put(None)

    def submit(self, fn: Callable[[], Iterator[Any]]) -> Iterator[Any]:
        out_q: queue.Queue[Any] = queue.Queue()
        self._q.put((fn, out_q))
        while True:
            ev = out_q.get()
            if ev is None:
                break
            if isinstance(ev, BaseException):
                raise ev
            yield ev

    def close(self) -> None:
        self._q.put(None)


class MistralServer:
    """OpenAI-compatible server for Mistral 5 (NemoChonk)."""

    def __init__(
        self,
        model: NemoChonkModel,
        tokenizer: Mistral5Tokenizer,
        config: ServerConfig,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.prefix_cache = PrefixCache(max_slots=config.prefix_cache_slots)
        self.worker = _GPUWorker()
        self._chat_html = (files("mistral_fast") / "chat.html").read_text(encoding="utf-8")

    def streaming_stats(self) -> dict[str, Any] | None:
        """Live NVMe expert-streaming telemetry (``None`` for fully resident models)."""
        return collect_streaming_stats(self.model)

    def encode_prompt(self, payload: dict[str, Any]) -> list[int]:
        """Prompt token ids for an OpenAI-style chat payload (exactly what ``run_chat`` prefills)."""
        return self.tokenizer.encode_chat(
            payload.get("messages") or [],
            reasoning_effort=str(payload.get("reasoning_effort") or self.config.default_reasoning_effort),
            tools=payload.get("tools"),
        )

    def run_chat(self, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
        max_tokens = int(payload.get("max_tokens") or payload.get("max_completion_tokens") or 1024)
        temperature = float(payload.get("temperature", 0.0))
        top_p = float(payload.get("top_p", 1.0))
        min_p = float(payload.get("min_p", 0.005 if temperature > 0 else 0.0))
        spec = bool(payload.get("speculative", self.config.speculative))
        kv_quant: KVQuantMode = payload.get("kv_quant") or self.config.kv_quant

        prompt_ids = self.encode_prompt(payload)
        ns = (self.model.preset_name, kv_quant, self.model.has_mtp and spec)

        def _gen() -> Iterator[dict[str, Any]]:
            all_ids: list[int] = []
            prev_text = ""
            last_stats = SpeculativeStats(prompt_tokens=len(prompt_ids))
            for block, st in iter_generate(
                self.model,
                prompt_ids,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                min_p=min_p,
                eos_ids=(self.tokenizer.eos_token_id,),
                speculative=spec,
                use_mtp=self.config.use_mtp,
                use_pld=self.config.use_pld,
                max_mtp_depth=self.config.max_mtp_depth,
                kv_quant=kv_quant,
                prefix_cache=self.prefix_cache,
                prefix_namespace=ns,
            ):
                all_ids.extend(block)
                last_stats = st
                full_text = self.tokenizer.decode(all_ids, skip_special_tokens=False)
                delta = full_text[len(prev_text) :]
                prev_text = full_text
                if delta:
                    yield {"type": "delta", "text": delta, "stats": st, "streaming": self.streaming_stats()}
            yield {"type": "done", "text": prev_text, "stats": last_stats, "streaming": self.streaming_stats()}

        yield from self.worker.submit(_gen)

    def make_httpd(self) -> ThreadingHTTPServer:
        srv = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send_json(self, status: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(raw)

            def do_OPTIONS(self) -> None:
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header(
                    "Access-Control-Allow-Headers",
                    "Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta",
                )
                self.end_headers()

            def _route(self) -> str:
                return urlsplit(self.path).path.rstrip("/") or "/"

            def do_GET(self) -> None:
                path = self._route()
                if path == "/health":
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "model": srv.config.model_id,
                            "preset": srv.model.preset_name,
                            "has_mtp": srv.model.has_mtp,
                            "prefix_cache_entries": len(srv.prefix_cache),
                            "active_bytes": srv.model.estimate_active_bytes_per_token(),
                            "streaming": srv.streaming_stats(),
                        },
                    )
                    return
                if path == "/v1/models":
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [
                                {
                                    "id": srv.config.model_id,
                                    "object": "model",
                                    "owned_by": "mistral-fast",
                                }
                            ],
                        },
                    )
                    return
                if path in ("/", "/chat"):
                    raw = srv._chat_html.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self._send_json(404, {"error": "not found"})

            def _read_json(self) -> Any:
                length = int(self.headers.get("Content-Length", "0"))
                return json.loads(self.rfile.read(length).decode("utf-8"))

            def do_POST(self) -> None:
                path = self._route()
                if path in ("/v1/messages", "/v1/messages/count_tokens"):
                    self._anthropic(path)
                    return
                if path != "/v1/chat/completions":
                    self._send_json(404, {"error": "not found"})
                    return
                try:
                    payload = self._read_json()
                except Exception as exc:
                    self._send_json(400, {"error": f"invalid JSON: {exc}"})
                    return

                req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                created = int(time.time())
                stream = bool(payload.get("stream", False))

                if not stream:
                    full_text = ""
                    final_stats = SpeculativeStats()
                    streaming: dict[str, Any] | None = None
                    for ev in srv.run_chat(payload):
                        if ev["type"] == "done":
                            full_text = ev["text"]
                            final_stats = ev["stats"]
                            streaming = ev.get("streaming")
                    parsed = parse_mistral5_output(full_text)
                    msg: dict[str, Any] = {"role": "assistant", "content": parsed.content}
                    if parsed.reasoning:
                        msg["reasoning_content"] = parsed.reasoning
                    if parsed.tool_calls:
                        msg["tool_calls"] = parsed.tool_calls
                    finish = "tool_calls" if parsed.tool_calls else "stop"
                    self._send_json(
                        200,
                        {
                            "id": req_id,
                            "object": "chat.completion",
                            "created": created,
                            "model": srv.config.model_id,
                            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                            "usage": {
                                "prompt_tokens": final_stats.prompt_tokens,
                                "completion_tokens": final_stats.generated_tokens,
                                "total_tokens": final_stats.prompt_tokens + final_stats.generated_tokens,
                                **({"streaming": streaming} if streaming else {}),
                            },
                            "timings": final_stats.to_dict(),
                            "streaming": streaming,
                        },
                    )
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                def _sse(obj: dict[str, Any]) -> None:
                    data = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(data)
                    self.wfile.flush()

                for ev in srv.run_chat(payload):
                    if ev["type"] == "delta":
                        chunk: dict[str, Any] = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": srv.config.model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": ev["text"]},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        if ev.get("streaming"):
                            chunk["telemetry"] = {"streaming": ev["streaming"]}
                        _sse(chunk)
                    elif ev["type"] == "done":
                        st: SpeculativeStats = ev["stats"]
                        _sse(
                            {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": srv.config.model_id,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                                "usage": {
                                    "prompt_tokens": st.prompt_tokens,
                                    "completion_tokens": st.generated_tokens,
                                    "total_tokens": st.prompt_tokens + st.generated_tokens,
                                    **({"streaming": ev["streaming"]} if ev.get("streaming") else {}),
                                },
                                "timings": st.to_dict(),
                                "streaming": ev.get("streaming"),
                            }
                        )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def _anthropic(self, path: str) -> None:
                # x-api-key / anthropic-version headers are accepted but not enforced (local server).
                try:
                    payload = self._read_json()
                    chat = anthropic_api.anthropic_to_chat_payload(payload)
                except anthropic_api.AnthropicRequestError as exc:
                    self._send_json(400, anthropic_api.error_body(str(exc)))
                    return
                except Exception as exc:
                    self._send_json(400, anthropic_api.error_body(f"invalid JSON: {exc}"))
                    return
                if path.endswith("/count_tokens"):
                    self._send_json(200, {"input_tokens": len(srv.encode_prompt(chat))})
                    return

                model = str(payload.get("model") or srv.config.model_id)
                max_tokens = int(chat.get("max_tokens") or 1024)
                stops = anthropic_api.stop_sequences_of(payload)
                if not payload.get("stream"):
                    text, stats = "", SpeculativeStats()
                    for ev in srv.run_chat(chat):
                        if ev["type"] == "done":
                            text, stats = ev["text"], ev["stats"]
                    self._send_json(
                        200,
                        anthropic_api.build_message(
                            text, stats, model=model, max_tokens=max_tokens, stop_sequences=stops
                        ),
                    )
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                events = anthropic_api.stream_message_events(
                    srv.run_chat(chat), model=model, max_tokens=max_tokens, stop_sequences=stops
                )
                try:
                    for name, data in events:
                        self.wfile.write(anthropic_api.sse_frame(name, data))
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return

        return _ReusableThreadingHTTPServer((self.config.host, self.config.port), Handler)

    def serve_forever(self) -> None:
        httpd = self.make_httpd()
        try:
            httpd.serve_forever()
        finally:
            httpd.server_close()
            self.worker.close()
