"""End-to-end model, oQ2e schema alignment, speculative exactness, prefix cache, and HTTP server tests."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.request

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import pytest

from mistral_fast.cache import PrefixCache
from mistral_fast.config import ModelConfig, TextConfig, get_preset
from mistral_fast.models.loader import quantize_model_for_weights, sanitize_weights
from mistral_fast.models.nemochonk import NemoChonkModel, _re_quantize_linear
from mistral_fast.models.tokenizer import (
    MISTRAL5_CHAT_TEMPLATE,
    Mistral5Tokenizer,
    parse_mistral5_output,
)
from mistral_fast.server import MistralServer, ServerConfig
from mistral_fast.speculative import NativeMTPController, SeamAwareNgramDrafter, generate


def _make_mini_nemochonk(*, with_quant: bool = True) -> NemoChonkModel:
    cfg = TextConfig(
        vocab_size=512,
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
        index_topk=32,
        index_n_heads=4,
        index_head_dim=32,
        mtp_config={
            "n_layers": 1,
            "depth": 3,
            "norm_strategy": "megatron",
            "is_moe": True,
            "shortcut_moe": True,
            "dsa": {"topk": 32, "n_heads": 4, "head_dim": 32, "norm_eps": 1e-6},
        },
    )
    mx.random.seed(123)
    model = NemoChonkModel(cfg)
    model.attach_mtp()
    if with_quant:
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


def test_real_oq2e_schema_exact_key_alignment():
    """Verify NemoChonkModel matches EVERY non-vision tensor key of real oQ2e-mtp checkpoint."""
    model_dir = Path(__file__).resolve().parents[1] / "models" / "nemochonk-nano-oq2e"
    cfg_path = model_dir / "config.json"
    idx_path = model_dir / "model.safetensors.index.json"
    if not (cfg_path.exists() and idx_path.exists()):
        pytest.skip("requires local oQ2e checkpoint metadata")

    raw_cfg = json.loads(cfg_path.read_text())
    raw_idx = json.loads(idx_path.read_text())["weight_map"]
    mc = ModelConfig.from_dict(raw_cfg)
    # Build tiny-width model with the exact 40-layer NemoChonk hybrid pattern & MTP config!
    tc = mc.text_config
    tc.vocab_size = 128
    tc.hidden_size = 64
    tc.intermediate_size = 128
    tc.num_attention_heads = 2
    tc.head_dim = 32
    tc.v_head_dim = 32
    tc.linear_num_key_heads = 2
    tc.linear_num_value_heads = 2
    tc.linear_key_head_dim = 32
    tc.linear_value_head_dim = 32
    tc.n_routed_experts = 4
    tc.num_experts_per_tok = 2
    tc.moe_intermediate_size = 64
    tc.moe_latent_size = 64
    tc.index_head_dim = 32

    model = NemoChonkModel(tc)
    model.attach_mtp()
    dummy_weights = sanitize_weights(
        {k: mx.zeros((1,)) for k in raw_idx}, include_mtp=True
    )
    quantize_model_for_weights(model, dummy_weights, mc.quantization)
    model_keys = {k for k, _ in tree_flatten(model.parameters())}
    ckpt_keys = set(dummy_weights.keys())
    missing = ckpt_keys - model_keys
    unexpected = model_keys - ckpt_keys
    assert not missing, f"Missing keys in NemoChonkModel: {sorted(missing)[:10]}"
    assert not unexpected, f"Unexpected keys in NemoChonkModel: {sorted(unexpected)[:10]}"


def test_exact_greedy_parity_across_all_exact_modes():
    """Serial == Compiled GDP == Native MTP == Seam-Aware PLD == Combined == exact-fast-draft."""
    model = _make_mini_nemochonk(with_quant=True)
    # Repeated prompt to exercise both PLD wide copy + MTP fallback + GDP/MQA O(1) rollback!
    prompt = [5, 11, 22, 33, 44, 55, 66, 77] * 3 + [5, 11, 22, 33]

    ref_toks, ref_st = generate(
        model, prompt, max_tokens=28, eos_ids=(), speculative=False, compile_gdp=False
    )
    assert len(ref_toks) == 28

    comp_toks, _ = generate(
        model, prompt, max_tokens=28, eos_ids=(), speculative=False, compile_gdp=True
    )
    assert comp_toks == ref_toks, "Compiled GDP diverged from uncompiled serial!"

    mtp_toks, mtp_st = generate(
        model, prompt, max_tokens=28, eos_ids=(), speculative=True, use_mtp=True, use_pld=False, adaptive_k=False
    )
    assert mtp_toks == ref_toks, "Native MTP diverged from serial!"
    assert mtp_st.mtp_rounds > 0

    pld_toks, _ = generate(
        model, prompt, max_tokens=28, eos_ids=(), speculative=True, use_mtp=False, use_pld=True
    )
    assert pld_toks == ref_toks, "Seam-aware PLD diverged from serial!"

    both_toks, _ = generate(
        model, prompt, max_tokens=28, eos_ids=(), speculative=True, use_mtp=True, use_pld=True
    )
    assert both_toks == ref_toks, "Combined PLD + Native MTP diverged from serial!"

    # Apply exact-fast-draft (4-bit draft-only lm_head shadow): MUST still match target 100%!
    model.apply_preset(get_preset("exact-fast-draft"))
    assert model._draft_lm_head is not None
    fast_draft_toks, _ = generate(
        model, prompt, max_tokens=28, eos_ids=(), speculative=True, use_mtp=True, use_pld=True
    )
    assert fast_draft_toks == ref_toks, "exact-fast-draft changed target greedy tokens!"


def test_prefix_cache_exact_parity_with_mtp():
    model = _make_mini_nemochonk(with_quant=True)
    pc = PrefixCache(max_slots=4)
    p1 = [4, 8, 15, 16, 23, 42, 7, 9, 12, 18]
    p2 = p1 + [31, 32, 33, 34]

    # Cold reference for p2
    cold_toks, _ = generate(model, p2, max_tokens=16, eos_ids=(), speculative=False)

    # Populate prefix cache with p1, then run p2 (partial prefix hit + MTP sync!)
    _, _ = generate(model, p1, max_tokens=8, eos_ids=(), speculative=True, prefix_cache=pc)
    hit_toks, hit_st = generate(model, p2, max_tokens=16, eos_ids=(), speculative=True, prefix_cache=pc)
    assert hit_st.cached_prefix_tokens == len(p1)
    assert hit_toks == cold_toks, "PrefixCache partial hit with MTP diverged from cold prefill!"


def test_lean_and_turbo_presets_and_active_bytes():
    model = _make_mini_nemochonk(with_quant=True)
    before = model.estimate_active_bytes_per_token()
    model.apply_preset(get_preset("lean"))
    after_lean = model.estimate_active_bytes_per_token()
    assert after_lean["dense_mb"] < before["dense_mb"]

    toks_lean, _ = generate(model, [3, 6, 9, 12, 15, 18], max_tokens=10, eos_ids=(), speculative=True)
    assert len(toks_lean) == 10

    model.apply_preset(get_preset("turbo"))
    toks_turbo, _ = generate(model, [3, 6, 9, 12, 15, 18], max_tokens=10, eos_ids=(), speculative=True)
    assert len(toks_turbo) == 10


def test_seam_aware_ngram_drafter():
    # Passage of length 60 repeated twice, truncated at 40 tokens into the second copy
    passage = list(range(100, 160))
    history = passage + passage[:39]
    anchor = passage[39]  # matches index 39; M=40, T=60, runway = 60 - 40 - 2 = 18
    d = SeamAwareNgramDrafter(history, max_n=10, min_n=4)
    cand, match_n, runway = d.propose_with_seam(anchor, 25)
    assert cand == passage[40:60] + passage[:5]
    assert match_n == 40
    assert runway == 18


def test_output_parser_and_openai_http_server():
    parsed = parse_mistral5_output(
        "[THINK]Let's compute 6*7=42.[/THINK]The answer is 42.[TOOL_CALLS]calc[ARGS]{\"x\":42}"
    )
    assert parsed.reasoning == "Let's compute 6*7=42."
    assert parsed.content == "The answer is 42."
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0]["function"]["name"] == "calc"

    class _DummyInnerTok:
        bos_token_id = 1
        eos_token_id = 2
        bos_token = "<s>"
        eos_token = "</s>"
        chat_template = MISTRAL5_CHAT_TEMPLATE

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [10 + (ord(c) % 400) for c in text[:32]] or [10]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(chr(65 + (i % 26)) for i in ids)

    model = _make_mini_nemochonk(with_quant=True)
    tok = Mistral5Tokenizer(_DummyInnerTok())
    srv = MistralServer(
        model,
        tok,
        ServerConfig(host="127.0.0.1", port=0, speculative=True),
    )
    httpd = srv.make_httpd()
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
            health = json.loads(r.read().decode())
            assert health["status"] == "ok" and health["has_mtp"] is True

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(
                {
                    "messages": [{"role": "user", "content": "Hello Mistral 5"}],
                    "max_tokens": 12,
                    "stream": False,
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as r:
            body = json.loads(r.read().decode())
            assert body["usage"]["completion_tokens"] == 12
            assert body["timings"]["decode_tps"] > 0

        # Streaming SSE
        req_s = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(
                {
                    "messages": [{"role": "user", "content": "Hello Mistral 5"}],
                    "max_tokens": 8,
                    "stream": True,
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_s) as r:
            sse_raw = r.read().decode()
            assert "data: [DONE]" in sse_raw
            assert '"cached_prefix_tokens":' in sse_raw
    finally:
        httpd.shutdown()
        httpd.server_close()
        srv.worker.close()


# ---------------------------------------------------------------------------
# Fused lm_head argmax (argmax_only=True) & fused MTP draft step parity
# ---------------------------------------------------------------------------


def _copy_caches(caches):
    return [c.copy() for c in caches]


def _prefill(model: NemoChonkModel, prompt: list[int]):
    cache = model.make_cache()
    out = model(
        mx.array([prompt], dtype=mx.int32),
        cache=cache,
        last_only=True,
        return_hidden=True,
        compile_gdp=False,
    )
    mx.eval(out.logits, out.hidden_states)
    return cache, out


def _serial_full_logits_reference(model: NemoChonkModel, prompt: list[int], n: int) -> list[int]:
    """Uncompiled serial greedy decode over FULL FP32 logits (no fused argmax, no compile)."""
    cache, out = _prefill(model, prompt)
    toks = [int(mx.argmax(out.logits[0, -1]).item())]
    while len(toks) < n:
        out = model(
            mx.array([[toks[-1]]], dtype=mx.int32),
            cache=cache,
            last_only=True,
            compile_gdp=False,
        )
        assert out.argmax_ids is None and out.logits.shape[-1] == model.config.vocab_size
        toks.append(int(mx.argmax(out.logits[0, -1]).item()))
    return toks


@pytest.mark.parametrize("head_bits", [8, 6, 4])
def test_argmax_only_matches_full_logits(head_bits: int):
    model = _make_mini_nemochonk(with_quant=True)
    if head_bits != 8:
        model.lm_head = _re_quantize_linear(model.lm_head, bits=head_bits, group_size=64)
    prompt = [5, 11, 22, 33, 44, 55, 66, 77, 9, 13]
    cache, pre = _prefill(model, prompt)
    h = pre.hidden_states
    assert model._can_use_fused_head_argmax(h[:, -3:], model.lm_head, compute_prob=True)
    # M=4 is fused only for 8-bit heads (4/6-bit M=4 is faster via stock MLX qmm on M4 Pro)
    assert model._can_use_fused_head_argmax(h[:, -4:], model.lm_head, compute_prob=True) == (head_bits == 8)
    assert not model._can_use_fused_head_argmax(h, model.lm_head, compute_prob=True)  # M=10 > 4

    for m in (1, 2, 3, 4):
        toks = mx.array([[3 + j for j in range(m)]], dtype=mx.int32)
        c_full, c_fused = _copy_caches(cache), _copy_caches(cache)
        full = model(toks, cache=c_full, compile_gdp=False)
        fused = model(toks, cache=c_fused, argmax_only=True, compile_gdp=True)
        mx.eval(full.logits, fused.argmax_ids)
        assert fused.argmax_ids is not None and fused.argmax_ids.shape == (m,)
        assert fused.argmax_ids.tolist() == mx.argmax(full.logits[0], axis=-1).tolist()
        # last_only + argmax_only -> just the final row
        c_last = _copy_caches(cache)
        last = model(toks, cache=c_last, argmax_only=True, last_only=True)
        assert last.argmax_ids.tolist() == mx.argmax(full.logits[0, -1:], axis=-1).tolist()

        # project_argmax(compute_prob=True) == FP32 softmax over full logits, every M
        hm = mx.random.normal((1, m, model.config.hidden_size)).astype(mx.bfloat16) * 4.0
        for use_draft in (False, True):
            ids, probs = model.project_argmax(hm, use_draft_head=use_draft, compute_prob=True)
            lf = model._project_logits(hm, use_draft_head=use_draft)[0].astype(mx.float32)
            ref_p = mx.exp(mx.max(lf, axis=-1) - mx.logsumexp(lf, axis=-1))
            assert ids.tolist() == mx.argmax(lf, axis=-1).tolist()
            assert mx.max(mx.abs(probs - ref_p)).item() < 1e-5


def test_fused_head_gating_falls_back_exactly():
    model = _make_mini_nemochonk(with_quant=True)
    h = mx.random.normal((1, 5, model.config.hidden_size)).astype(mx.bfloat16)
    # M=5 (> 4) and bf16-logit models must use the full-logits fallback
    assert not model._can_use_fused_head_argmax(h, model.lm_head, compute_prob=False)
    ids, probs = model.project_argmax(h)
    assert ids.tolist() == mx.argmax(model._project_logits(h)[0], axis=-1).tolist()
    assert probs.tolist() == [1.0] * 5
    model.unemb_logits_in_fp32 = False
    assert not model._can_use_fused_head_argmax(h[:, :1], model.lm_head, compute_prob=False)
    ids1, _ = model.project_argmax(h[:, :1])
    assert ids1.tolist() == mx.argmax(model._project_logits(h[:, :1])[0], axis=-1).tolist()


def test_serial_and_speculative_fused_decode_match_full_logits_reference():
    model = _make_mini_nemochonk(with_quant=True)
    prompt = [5, 11, 22, 33, 44, 55, 66, 77] * 3 + [5, 11, 22, 33]
    n = 24
    ref = _serial_full_logits_reference(model, prompt, n)

    serial_fused, _ = generate(model, prompt, max_tokens=n, eos_ids=(), speculative=False, compile_gdp=True)
    assert serial_fused == ref, "argmax_only serial decode diverged from full-logits reference"
    serial_uncomp, _ = generate(model, prompt, max_tokens=n, eos_ids=(), speculative=False, compile_gdp=False)
    assert serial_uncomp == ref

    for preset in ("exact", "exact-fast-draft"):
        model.apply_preset(get_preset(preset))
        mtp_toks, mtp_st = generate(
            model, prompt, max_tokens=n, eos_ids=(), speculative=True, use_mtp=True, use_pld=False, adaptive_k=False
        )
        assert mtp_toks == ref, f"mtp_draft_step + fused verify diverged ({preset})"
        assert mtp_st.mtp_rounds > 0 and mtp_st.proposed_draft_tokens > 0
        both_toks, _ = generate(model, prompt, max_tokens=n, eos_ids=(), speculative=True)
        assert both_toks == ref, f"PLD + MTP fused verify diverged ({preset})"

    # Suppressed tokens disable every fused path and must match a masked full-logits decode
    sup = (ref[0],)
    sup_serial, _ = generate(model, prompt, max_tokens=8, eos_ids=(), speculative=False, suppressed=sup)
    sup_spec, _ = generate(model, prompt, max_tokens=8, eos_ids=(), speculative=True, suppressed=sup)
    assert sup_serial == sup_spec
    assert ref[0] not in sup_serial


@pytest.mark.parametrize("preset", ["exact", "exact-fast-draft"])
def test_mtp_draft_step_matches_uncompiled_full_logits(preset: str):
    model = _make_mini_nemochonk(with_quant=True)
    model.apply_preset(get_preset(preset))
    prompt = [4, 8, 15, 16, 23, 42, 7, 9, 12, 18, 30, 31]
    _, pre = _prefill(model, prompt)
    base_cache = model.make_mtp_cache()
    NativeMTPController(model, base_cache).prime_prompt(prompt, pre.hidden_states)
    anchor = int(mx.argmax(pre.logits[0, -1]).item())
    anchor_h = pre.hidden_states[:, -1:, :]

    for use_draft in (False, True):
        c_fast, c_ref = _copy_caches(base_cache), _copy_caches(base_cache)
        tok_f, h_f = anchor, anchor_h
        tok_r, h_r = anchor, anchor_h
        for _ in range(3):
            model.mtp.compile_decode = True
            t_id, p1, h_f = model.mtp_draft_step(
                h_f, mx.array([[tok_f]], dtype=mx.int32), cache=c_fast, use_draft_head=use_draft
            )
            model.mtp.compile_decode = False
            logits, h_r = model.mtp_forward(
                h_r, mx.array([[tok_r]], dtype=mx.int32), cache=c_ref, return_hidden=True, use_draft_head=use_draft
            )
            lf = logits[0, -1].astype(mx.float32)
            mx.eval(t_id, p1, h_f, lf, h_r)
            tok_f, tok_r = int(t_id.item()), int(mx.argmax(lf).item())
            assert t_id.dtype == mx.int32 and t_id.ndim == 0 and p1.ndim == 0
            assert tok_f == tok_r
            assert abs(p1.item() - mx.exp(mx.max(lf) - mx.logsumexp(lf)).item()) < 1e-5
            assert mx.allclose(h_f.astype(mx.float32), h_r.astype(mx.float32), atol=1e-2, rtol=1e-2).item()
        model.mtp.compile_decode = True
        assert model.mtp._compiled_pre is not None and model.mtp._compiled_tail is not None
        assert model.mtp.layers[0]._compiled_post is not None

    # Suppressed path: masked full-logits argmax, never returns a suppressed id
    c_sup = _copy_caches(base_cache)
    t_plain, _, _ = model.mtp_draft_step(anchor_h, mx.array([[anchor]], dtype=mx.int32), cache=_copy_caches(base_cache))
    sup = (int(t_plain.item()),)
    t_sup, p_sup, _ = model.mtp_draft_step(
        anchor_h, mx.array([[anchor]], dtype=mx.int32), cache=c_sup, suppressed=sup
    )
    assert int(t_sup.item()) not in sup and 0.0 < p_sup.item() <= 1.0


def test_apply_preset_clears_all_compiled_graphs():
    model = _make_mini_nemochonk(with_quant=True)
    generate(model, [3, 6, 9, 12, 15, 18], max_tokens=6, eos_ids=(), speculative=True)
    assert model.mtp._compiled_pre is not None
    assert any(layer._compiled_gdp for layer in model.layers)
    model.apply_preset(get_preset("turbo"))
    assert model.mtp._compiled_pre is None and model.mtp._compiled_tail is None
    assert all(layer._compiled_post is None for layer in model.mtp.layers)
    assert not any(layer._compiled_gdp for layer in model.layers)
    toks, _ = generate(model, [3, 6, 9, 12, 15, 18], max_tokens=6, eos_ids=(), speculative=True)
    assert len(toks) == 6
