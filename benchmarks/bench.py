"""GPU-locked paired benchmark harness (loop-engine protocol + yukon.org/mlxfast composite score).

Compares a serial control leg against a candidate configuration (compiled GDP + native MTP +
seam-aware PLD + preset) across alternating pairs:
  - Enforces 100% exact greedy token-for-token conformance against the serial control leg
    (unless --allow-approx is set for lean/turbo presets).
  - Computes yukon.org/mlxfast composite score:
      composite = prefill_gain^0.25 * decode_gain^0.75
  - Holds ~/.cache/mistral-fast/gpu.lock so no concurrent GPU job skews timings.
"""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import statistics

import mlx.core as mx
import mlx.nn as nn

from mistral_fast.config import PRESETS, TextConfig, get_preset
from mistral_fast.models.loader import load_model
from mistral_fast.models.nemochonk import NemoChonkModel
from mistral_fast.speculative import generate


def _build_synthetic_mini_model() -> NemoChonkModel:
    """Build a small but structurally exact NemoChonk model (GDP + SparseMQA + 2b MoE + MTP)."""
    cfg = TextConfig(
        vocab_size=2048,
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=64,
        v_head_dim=64,
        hybrid_layer_pattern="M-M*EM",
        num_residual_streams=3,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        linear_num_householder=3,
        n_routed_experts=32,
        num_experts_per_tok=4,
        moe_intermediate_size=256,
        moe_latent_size=128,
        n_shared_experts=1,
        index_topk=64,
        index_n_heads=4,
        index_head_dim=32,
        mtp_config={
            "n_layers": 1,
            "depth": 3,
            "norm_strategy": "megatron",
            "is_moe": True,
            "shortcut_moe": True,
            "dsa": {"topk": 64, "n_heads": 4, "head_dim": 32, "norm_eps": 1e-6},
        },
    )
    mx.random.seed(7)
    model = NemoChonkModel(cfg)
    model.attach_mtp()

    # Quantize to mirror oQ2e-mtp: 2-bit affine routed experts, 4-bit MXFP4 MTP experts, 8-bit dense & head
    def pred(path: str, mod: nn.Module):
        if not hasattr(mod, "to_quantized"):
            return False
        if "mtp." in path and "switch_mlp" in path:
            return {"group_size": 32, "bits": 4, "mode": "mxfp4"}
        if "switch_mlp" in path:
            return {"group_size": 64, "bits": 2, "mode": "affine"}
        if any(
            k in path
            for k in (
                "wqkv_gate",
                "qkv_proj",
                "o_proj",
                "shared_experts",
                "routed_expert_",
                "lm_head",
                "embed_tokens",
                "mlp.w1",
                "mlp.w2",
            )
        ):
            return {"group_size": 64, "bits": 8, "mode": "affine"}
        return False

    nn.quantize(model, class_predicate=pred)
    mx.eval(model.parameters())
    model.eval()
    return model


def _run_paired(
    model: NemoChonkModel,
    prompts: list[list[int]],
    *,
    decode_tokens: int,
    pairs: int,
    allow_approx: bool,
    cand_kwargs: dict,
) -> dict:
    # Warm-up both legs
    generate(model, prompts[0][:16], max_tokens=4, eos_ids=(), speculative=False, compile_gdp=False)
    generate(model, prompts[0][:16], max_tokens=4, eos_ids=(), **cand_kwargs)

    prefill_gains = []
    decode_gains = []
    composites = []
    exact_matches = 0
    total_checks = 0
    pair_rows = []

    for pair_idx in range(pairs):
        for p_idx, prompt in enumerate(prompts):
            # Control leg: clean serial uncompiled
            ctrl_toks, ctrl_st = generate(
                model,
                prompt,
                max_tokens=decode_tokens,
                temperature=0.0,
                eos_ids=(),
                speculative=False,
                compile_gdp=False,
            )
            # Candidate leg
            cand_toks, cand_st = generate(
                model,
                prompt,
                max_tokens=decode_tokens,
                temperature=0.0,
                eos_ids=(),
                **cand_kwargs,
            )
            matched = ctrl_toks == cand_toks
            total_checks += 1
            if matched:
                exact_matches += 1
            elif not allow_approx:
                raise RuntimeError(
                    f"Exact greedy mismatch on pair {pair_idx} prompt {p_idx}!"
                )
            p_gain = ctrl_st.prefill_ms / max(1e-6, cand_st.prefill_ms)
            d_gain = ctrl_st.decode_ms / max(1e-6, cand_st.decode_ms)
            comp = (p_gain**0.25) * (d_gain**0.75)
            prefill_gains.append(p_gain)
            decode_gains.append(d_gain)
            composites.append(comp)
            pair_rows.append(
                {
                    "pair": pair_idx,
                    "prompt": p_idx,
                    "exact_match": matched,
                    "ctrl_decode_tps": round(ctrl_st.decode_tps, 2),
                    "cand_decode_tps": round(cand_st.decode_tps, 2),
                    "decode_gain": round(d_gain, 4),
                    "prefill_gain": round(p_gain, 4),
                    "mlxfast_composite": round(comp, 4),
                    "tokens_per_round": round(cand_st.tokens_per_round, 2),
                    "acceptance_rate": cand_st.acceptance_rate,
                }
            )

    return {
        "mlxfast_composite_median": round(statistics.median(composites), 4),
        "mlxfast_composite_mean": round(statistics.mean(composites), 4),
        "decode_gain_median": round(statistics.median(decode_gains), 4),
        "prefill_gain_median": round(statistics.median(prefill_gains), 4),
        "exact_match_rate": f"{exact_matches}/{total_checks}",
        "active_bytes": model.estimate_active_bytes_per_token(),
        "runs": pair_rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GPU-locked paired benchmark harness for mistral-fast")
    ap.add_argument("--model", default=None, help="Path or HF repo for NemoChonk checkpoint")
    ap.add_argument("--synthetic", action="store_true", help="Run paired harness on a synthetic mini-NemoChonk model")
    ap.add_argument("--preset", choices=tuple(PRESETS), default="exact-fast-draft")
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--prefill-tokens", type=int, default=128)
    ap.add_argument("--decode-tokens", type=int, default=64)
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--no-pld", action="store_true")
    ap.add_argument("--allow-approx", action="store_true")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args(argv)

    lock_path = Path.home() / ".cache" / "mistral-fast" / "gpu.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        if args.synthetic or args.model is None:
            model = _build_synthetic_mini_model()
            model.apply_preset(get_preset(args.preset))
            base = list(range(10, 10 + args.prefill_tokens))
            # Prompt 0: varied sequence; Prompt 1: repeated passage (tests seam-aware PLD!)
            rep = list(range(50, 90))
            prompts = [base, (rep * 4)[: args.prefill_tokens]]
        else:
            model, tok, _ = load_model(
                args.model, preset=args.preset, load_mtp=not args.no_mtp, offline=args.offline
            )
            texts = [
                "Explain how Gated DeltaProduct linear attention uses rank-3 Householder reflections and why it pairs well with sparse multi-query attention.",
                "Repeat the following specification verbatim and then summarize it:\n"
                + ("alpha beta gamma delta epsilon zeta eta theta iota kappa\n" * 12),
            ]
            prompts = [
                tok.encode_chat([{"role": "user", "content": t}])[: args.prefill_tokens]
                for t in texts
            ]

        allow_approx = args.allow_approx or args.preset in ("lean", "turbo")
        summary = _run_paired(
            model,
            prompts,
            decode_tokens=args.decode_tokens,
            pairs=args.pairs,
            allow_approx=allow_approx,
            cand_kwargs={
                "speculative": True,
                "use_mtp": not args.no_mtp,
                "use_pld": not args.no_pld,
                "compile_gdp": True,
            },
        )
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
