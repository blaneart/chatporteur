"""Command-line interface for mistral-fast (chat, serve, bench, inspect, download, pack-experts)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import mlx.core as mx

from .cache import PrefixCache
from .config import PRESETS
from .models.loader import DEFAULT_MODEL_REPO, load_model
from .models.tokenizer import parse_mistral5_output
from .server import MistralServer, ServerConfig
from .speculative import iter_generate
from .streaming.streamer import collect_streaming_stats


def _cmd_inspect(args: argparse.Namespace) -> int:
    info = mx.device_info()
    disk = shutil.disk_usage(Path.home())
    print(f"Device:            {info.get('device_name', 'unknown')} ({info.get('architecture', '')})")
    print(f"Unified Memory:    {info.get('memory_size', 0) / 2**30:.1f} GiB")
    print(f"GPU Working Set:   {info.get('max_recommended_working_set_size', 0) / 2**30:.1f} GiB")
    print(f"Free Disk (~):     {disk.free / 2**30:.1f} GiB")
    print("\nPresets:")
    for name, p in PRESETS.items():
        print(f"  {name:18s} {p.description}")
    print(f"\nDefault 48 GB model: {DEFAULT_MODEL_REPO} (36.1 GiB disk, ~33 GiB text-only RAM)")
    return 0


def _cmd_download(args: argparse.Namespace) -> int:
    out_dir = Path(args.output).expanduser().resolve() if args.output else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(out_dir if out_dir is not None else Path.home())
    free_gib = disk.free / 2**30
    if free_gib < 40.0 and not args.force:
        print(
            f"Refusing download: only {free_gib:.1f} GiB free disk available "
            f"(need ~40 GiB for oQ2e-mtp). Free disk space or pass --force.",
            file=sys.stderr,
        )
        return 2
    from huggingface_hub import snapshot_download

    target = snapshot_download(
        repo_id=args.model,
        local_dir=args.output,
        ignore_patterns=["*vision*"] if args.text_only else None,
    )
    print(f"Downloaded to {target}")
    return 0


def _parse_layers(spec: str | None) -> list[int] | None:
    """``"3,4,7-9"`` -> ``[3, 4, 7, 8, 9]``."""
    if not spec:
        return None
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def _cmd_pack_experts(args: argparse.Namespace) -> int:
    from .streaming.packed_experts import pack_model_experts, repack_remote_hf_experts

    layers = _parse_layers(args.layers)

    def _progress(i: int, n: int, li: int) -> None:
        print(f"  packed layer {li:2d} ({i}/{n})", file=sys.stderr)

    if args.hf_repo:
        out_root = Path(args.output or "./models/streamed").expanduser()
        manifest = repack_remote_hf_experts(
            args.hf_repo,
            out_root,
            include_dense=args.include_dense,
            revision=args.revision,
            layers=layers,
            scratch_bytes=int(args.scratch_mb * 2**20),
            progress=_progress,
        )
        out_dir = out_root / "packed_experts"
    else:
        model_dir = Path(args.model).expanduser()
        out_dir = Path(args.output).expanduser() if args.output else model_dir / "packed_experts"
        manifest = pack_model_experts(
            model_dir,
            out_dir,
            layers,
            scratch_bytes=int(args.scratch_mb * 2**20),
            progress=_progress,
        )
    print(
        json.dumps(
            {
                "packed_experts_dir": str(out_dir),
                "layers": sorted(manifest.layers),
                "record_bytes": manifest.record_bytes,
                "total_gib": round(manifest.total_bytes / 2**30, 3),
            },
            indent=2,
        )
    )
    return 0


def _load(args: argparse.Namespace):
    return load_model(
        args.model,
        preset=args.preset,
        load_mtp=not args.no_mtp,
        offline=args.offline,
        packed_experts_dir=args.packed_experts,
        ram_budget_gb=args.ram_budget,
        hot_slots=args.hot_slots,
        io_threads=args.io_threads,
    )


def _streaming_banner(info: dict) -> str:
    st = info.get("streaming")
    if not st:
        return ""
    return (
        f" | streaming {len(st['layers'])} MoE layers: hot {st['hot_slots']}/{st['total_experts']}"
        f" + cold {st['cold_slots']} slots ({st['slab_gib']} GiB slab)"
    )


def _cmd_chat(args: argparse.Namespace) -> int:
    model, tok, info = _load(args)
    print(
        f"Loaded {args.model} | preset={args.preset} | mtp={info['has_mtp']} | "
        f"active={info['active_bytes']['total_mb']} MB/tok{_streaming_banner(info)}",
        file=sys.stderr,
    )
    prefix_cache = PrefixCache(max_slots=4)
    messages: list[dict[str, str]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})

    def _run_turn(user_text: str) -> None:
        messages.append({"role": "user", "content": user_text})
        prompt_ids = tok.encode_chat(messages, reasoning_effort=args.reasoning_effort)
        all_ids: list[int] = []
        prev = ""
        last_stats = None
        for block, st in iter_generate(
            model,
            prompt_ids,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            eos_ids=(tok.eos_token_id,),
            speculative=not args.no_speculative,
            use_mtp=not args.no_mtp,
            use_pld=not args.no_pld,
            kv_quant=args.kv_quant,
            prefix_cache=prefix_cache,
        ):
            all_ids.extend(block)
            last_stats = st
            text = tok.decode(all_ids, skip_special_tokens=False)
            delta = text[len(prev) :]
            prev = text
            print(delta, end="", flush=True)
        print()
        if last_stats is not None:
            print(
                f"[{last_stats.decode_tps:.1f} tok/s | TTFT {last_stats.ttft_ms:.0f} ms | "
                f"{last_stats.tokens_per_round:.2f} tok/rd | "
                f"cached {last_stats.cached_prefix_tokens}/{last_stats.prompt_tokens}]",
                file=sys.stderr,
            )
        ss = collect_streaming_stats(model)
        if ss is not None:
            print(
                f"[experts: hit {100 * ss['hit_rate']:.1f}% | NVMe {ss['nvme_mb_read']:.1f} MB | "
                f"io {ss['io_ms']:.0f} ms | promotions {ss['promotions']}]",
                file=sys.stderr,
            )
        parsed = parse_mistral5_output(prev)
        messages.append({"role": "assistant", "content": parsed.content})

    if args.prompt:
        _run_turn(args.prompt)
        return 0

    print("Interactive chat (/reset to clear, /quit to exit):", file=sys.stderr)
    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line in ("/quit", "/exit"):
            return 0
        if line == "/reset":
            messages = [{"role": "system", "content": args.system}] if args.system else []
            prefix_cache.clear()
            print("Cleared conversation.", file=sys.stderr)
            continue
        _run_turn(line)


def _cmd_serve(args: argparse.Namespace) -> int:
    from .server import ensure_port_available

    try:
        ensure_port_available(args.host, args.port)
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    model, tok, info = _load(args)
    cfg = ServerConfig(
        model_id=args.model_id,
        host=args.host,
        port=args.port,
        speculative=not args.no_speculative,
        use_mtp=not args.no_mtp,
        use_pld=not args.no_pld,
        max_mtp_depth=args.mtp_depth,
        kv_quant=args.kv_quant or model.default_kv_quant,
        default_reasoning_effort=args.reasoning_effort,
    )
    print(
        f"Serving {cfg.model_id} on http://{cfg.host}:{cfg.port} "
        f"(UI: http://{cfg.host}:{cfg.port}/chat) | preset={args.preset} | "
        f"active={info['active_bytes']['total_mb']} MB/tok{_streaming_banner(info)}",
        file=sys.stderr,
    )
    print(
        f"APIs: OpenAI /v1/chat/completions | Anthropic /v1/messages "
        f"(ANTHROPIC_BASE_URL=http://{cfg.host}:{cfg.port})",
        file=sys.stderr,
    )
    MistralServer(model, tok, cfg).serve_forever()
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    model, tok, info = _load(args)
    prompt = args.prompt or (
        "Write a concise technical explanation of how Gated DeltaProduct linear attention "
        "combines rank-3 Householder updates with sparse multi-query attention."
    )
    prompt_ids = tok.encode_chat(
        [{"role": "user", "content": prompt}], reasoning_effort=args.reasoning_effort
    )
    # Warm-up
    for _ in iter_generate(
        model, prompt_ids[: min(32, len(prompt_ids))], max_tokens=8, speculative=not args.no_speculative
    ):
        pass
    out_ids: list[int] = []
    last_stats = None
    for block, st in iter_generate(
        model,
        prompt_ids,
        max_tokens=args.max_tokens,
        temperature=0.0,
        eos_ids=(),  # fixed decode length for clean tok/s measurement
        speculative=not args.no_speculative,
        use_mtp=not args.no_mtp,
        use_pld=not args.no_pld,
        kv_quant=args.kv_quant,
    ):
        out_ids.extend(block)
        last_stats = st
    assert last_stats is not None
    report = {
        "model": str(args.model),
        "preset": args.preset,
        "active_bytes": info["active_bytes"],
        "timings": last_stats.to_dict(),
        "streaming": collect_streaming_stats(model, per_layer=False),
        "streaming_layout": info.get("streaming"),
    }
    print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mistral-fast",
        description="High-speed Apple Silicon MLX + Metal inference engine for Mistral 5 (NemoChonk)",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Show hardware, disk headroom, and available speed presets")
    p_ins.set_defaults(func=_cmd_inspect)

    p_dl = sub.add_parser("download", help="Download a NemoChonk MLX checkpoint from HuggingFace")
    p_dl.add_argument("--model", default=DEFAULT_MODEL_REPO)
    p_dl.add_argument("--output", default="./models/nemochonk-nano-oq2e")
    p_dl.add_argument("--text-only", action="store_true")
    p_dl.add_argument("--force", action="store_true")
    p_dl.set_defaults(func=_cmd_download)

    def _add_model_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--model", default=DEFAULT_MODEL_REPO)
        sp.add_argument("--preset", choices=tuple(PRESETS), default="exact-fast-draft")
        sp.add_argument("--kv-quant", choices=("bf16", "fp16", "q8", "q4-adaptive"), default=None)
        sp.add_argument("--reasoning-effort", choices=("low", "high", "max"), default="high")
        sp.add_argument("--no-speculative", action="store_true")
        sp.add_argument("--no-mtp", action="store_true")
        sp.add_argument("--no-pld", action="store_true")
        sp.add_argument("--offline", action="store_true")
        sp.add_argument(
            "--packed-experts",
            default=None,
            help="packed_experts/ dir (see pack-experts): stream routed experts from NVMe",
        )
        sp.add_argument(
            "--ram-budget",
            type=float,
            default=None,
            help="unified-memory budget in GB used to size the hot expert tier (default: device RAM)",
        )
        sp.add_argument("--hot-slots", type=int, default=None, help="override hot experts per layer")
        sp.add_argument("--io-threads", type=int, default=4)

    p_pk = sub.add_parser(
        "pack-experts", help="Repack MoE experts into page-aligned packed_experts/ for NVMe streaming"
    )
    p_pk.add_argument("--model", default="./models/nemochonk-nano-oq2e", help="local checkpoint dir")
    p_pk.add_argument("--output", default=None, help="output dir (default: <model>/packed_experts)")
    p_pk.add_argument("--layers", default=None, help="subset of decoder layers, e.g. 3,4 or 3-10")
    p_pk.add_argument("--scratch-mb", type=float, default=4.0)
    p_pk.add_argument("--hf-repo", default=None, help="repack straight from a HF repo via HTTP Range")
    p_pk.add_argument("--revision", default="main")
    p_pk.add_argument("--include-dense", action="store_true", help="with --hf-repo: also fetch dense text weights")
    p_pk.set_defaults(func=_cmd_pack_experts)

    p_chat = sub.add_parser("chat", help="Interactive or one-shot terminal chat")
    _add_model_args(p_chat)
    p_chat.add_argument("--prompt", default=None)
    p_chat.add_argument("--system", default=None)
    p_chat.add_argument("--max-tokens", type=int, default=512)
    p_chat.add_argument("--temperature", type=float, default=0.0)
    p_chat.set_defaults(func=_cmd_chat)

    p_srv = sub.add_parser("serve", help="Run OpenAI-compatible HTTP + SSE server and browser UI")
    _add_model_args(p_srv)
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)
    p_srv.add_argument("--model-id", default="nemochonk-nano-95b-a7b")
    p_srv.add_argument("--mtp-depth", type=int, default=3)
    p_srv.set_defaults(func=_cmd_serve)

    p_bn = sub.add_parser("bench", help="Benchmark prefill and fixed-length decode throughput")
    _add_model_args(p_bn)
    p_bn.add_argument("--prompt", default=None)
    p_bn.add_argument("--max-tokens", type=int, default=128)
    p_bn.set_defaults(func=_cmd_bench)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
