"""Mistral 5 (NemoChonk) decoder model with compiled M4-Pro GDP decode/verify & MTP head."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import weakref

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask

from ..cache import GDPCache, KVQuantMode, MQACache
from ..config import MistralLarge5LayerSpec, PresetConfig, TextConfig
from ..kernels import (
    fused_affine_decode_head,
    fused_affine_lm_head_argmax,
    gdp_recurrence,
    wide_read2_rms_norm,
)
from .gdp import MistralGDPAttention
from .moe import (
    ClampedReLU2FeedForward,
    MistralLatentMoE,
    WideResidualConnection,
    WideResidualReadout,
)
from .mtp import MistralLarge5MTP
from .sparse_mqa import MistralSparseMQAAttention


@dataclass
class ForwardOutput:
    logits: mx.array
    hidden_states: mx.array | None = None
    gdn_states: list[Any] | None = None
    argmax_ids: mx.array | None = None


def _re_quantize_linear(module: nn.Module, *, bits: int, group_size: int = 64) -> nn.QuantizedLinear:
    """Re-quantize an existing Linear or QuantizedLinear to affine (bits, group_size)."""
    if isinstance(module, nn.QuantizedLinear):
        w = mx.dequantize(
            module.weight,
            module.scales,
            module.get("biases"),
            group_size=module.group_size,
            bits=module.bits,
            mode=module.mode,
        )
        bias = module.get("bias")
    else:
        w = module.weight
        bias = module.get("bias")
    wq, sc, bi = mx.quantize(w, group_size=group_size, bits=bits, mode="affine")
    out_dims, in_dims = w.shape
    ql = nn.QuantizedLinear(
        in_dims,
        out_dims,
        bias=(bias is not None),
        group_size=group_size,
        bits=bits,
        mode="affine",
    )
    ql.weight = wq
    ql.scales = sc
    ql.biases = bi
    if bias is not None:
        ql.bias = bias
    mx.eval(ql.weight, ql.scales, ql.biases)
    return ql


class MistralLarge5DecoderLayer(nn.Module):
    """One wide-residual hybrid block: GDP or SparseMQA mixer + optional Dense/MoE FFN."""

    def __init__(self, config: TextConfig, spec: MistralLarge5LayerSpec) -> None:
        super().__init__()
        self.spec = spec
        self.layer_idx = spec.layer_idx
        self.is_linear_attention = spec.is_linear_attention
        self.has_indexer = spec.has_indexer

        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention_wide_residual = WideResidualConnection(
            config.num_residual_streams, config.wide_residual_max_forget
        )

        if spec.is_linear_attention:
            self.self_attn: nn.Module = MistralGDPAttention(config)
        else:
            self.self_attn = MistralSparseMQAAttention(
                config, has_indexer=spec.has_indexer
            )

        self.post_attention_layernorm: nn.RMSNorm | None = None
        self.ffn_wide_residual: WideResidualConnection | None = None
        self.mlp: nn.Module | None = None

        if spec.has_ffn:
            self.post_attention_layernorm = nn.RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.ffn_wide_residual = WideResidualConnection(
                config.num_residual_streams, config.wide_residual_max_forget
            )
            if spec.is_moe:
                self.mlp = MistralLatentMoE(
                    config, has_shortcut=True, uses_wide_residual=True
                )
            else:
                self.mlp = ClampedReLU2FeedForward(
                    config.hidden_size,
                    config.intermediate_size,
                    config.activation_tanh_clamp_scale,
                )

        # Compiled fixed-shape GDP graphs (populated lazily on decode/verify!)
        self._compiled_gdp: dict[tuple[int, bool], Any] = {}
        # Disabled for NVMe-streamed MoE layers (routing needs a host sync for expert I/O)
        self.allow_compile = True

    def clear_compiled(self) -> None:
        self._compiled_gdp.clear()

    def _run_compiled_gdp(
        self,
        streams: mx.array,
        cache: GDPCache,
        gdn_sink: list[Any] | None,
    ) -> mx.array:
        seq_len = int(streams.shape[1])
        capture = gdn_sink is not None and 1 < seq_len <= 32
        key = (seq_len, capture)
        fn = self._compiled_gdp.get(key)
        if fn is None:
            layer_ref = weakref.ref(self)

            if capture:
                def step_cap(x: mx.array, conv: mx.array, state: mx.array):
                    layer = layer_ref()
                    assert layer is not None
                    local = GDPCache()
                    local.conv_state = conv
                    local.state = state
                    cap: list[Any] = []
                    y, _ = layer._forward(x, None, local, None, cap)
                    assert local.conv_state is not None and local.state is not None
                    _, state_hist, conv_in, _ = cap[0]
                    return y, local.conv_state, local.state, state_hist, conv_in

                fn = mx.compile(step_cap, inputs=self.children())
            else:
                def step_nocap(x: mx.array, conv: mx.array, state: mx.array):
                    layer = layer_ref()
                    assert layer is not None
                    local = GDPCache()
                    local.conv_state = conv
                    local.state = state
                    y, _ = layer._forward(x, None, local, None, None)
                    assert local.conv_state is not None and local.state is not None
                    return y, local.conv_state, local.state

                fn = mx.compile(step_nocap, inputs=self.children())
            self._compiled_gdp[key] = fn

        assert cache.conv_state is not None and cache.state is not None
        if capture:
            y, conv_out, state_out, state_hist, conv_in = fn(
                streams, cache.conv_state, cache.state
            )
            assert gdn_sink is not None
            assert isinstance(self.self_attn, MistralGDPAttention)
            gdn_sink.append(
                ("snapshot", state_hist, conv_in, self.self_attn.conv_kernel_size)
            )
        else:
            y, conv_out, state_out = fn(streams, cache.conv_state, cache.state)
        cache.conv_state = conv_out
        cache.state = state_out
        cache.advance(seq_len)
        return y

    def __call__(
        self,
        streams: mx.array,
        mask: Any | None = None,
        cache: GDPCache | MQACache | None = None,
        shared_topk_idx: mx.array | None = None,
        gdn_sink: list[Any] | None = None,
        compile_gdp: bool = True,
    ) -> tuple[mx.array, mx.array | None]:
        if (
            compile_gdp
            and self.allow_compile
            and self.is_linear_attention
            and not self.training
            and mask is None
            and isinstance(cache, GDPCache)
            and cache.conv_state is not None
            and cache.state is not None
            and streams.shape[0] == 1
            and 1 <= streams.shape[1] <= 8
            and (gdn_sink is None or streams.shape[1] > 1)
            and mx.default_device() == mx.gpu
        ):
            y = self._run_compiled_gdp(streams, cache, gdn_sink)
            return y, shared_topk_idx
        return self._forward(streams, mask, cache, shared_topk_idx, gdn_sink)

    def _forward(
        self,
        streams: mx.array,
        mask: Any | None,
        cache: GDPCache | MQACache | None,
        shared_topk_idx: mx.array | None,
        gdn_sink: list[Any] | None,
    ) -> tuple[mx.array, mx.array | None]:
        shortcut_in = None
        if isinstance(self.mlp, MistralLatentMoE):
            assert self.mlp.shortcut_wide_residual is not None
            assert self.mlp.shortcut_norm is not None
            mixer_in, shortcut_in = wide_read2_rms_norm(
                streams,
                self.attention_wide_residual.read_logit,
                self.input_layernorm.weight,
                self.mlp.shortcut_wide_residual.read_logit,
                self.mlp.shortcut_norm.weight,
                self.input_layernorm.eps,
            )
        else:
            mixer_in = self.attention_wide_residual.read_normed(
                streams, self.input_layernorm
            )

        if self.is_linear_attention:
            mixer_out = self.self_attn(
                mixer_in, mask=mask, cache=cache, gdn_sink=gdn_sink
            )
            next_topk = shared_topk_idx
        else:
            mixer_out, next_topk = self.self_attn(
                mixer_in, mask=mask, cache=cache, shared_topk_idx=shared_topk_idx
            )

        streams = self.attention_wide_residual.write(streams, mixer_out)

        if self.mlp is not None:
            assert self.ffn_wide_residual is not None
            assert self.post_attention_layernorm is not None
            ffn_in = self.ffn_wide_residual.read_normed(
                streams, self.post_attention_layernorm
            )
            if isinstance(self.mlp, MistralLatentMoE):
                assert shortcut_in is not None
                ffn_out = self.mlp(ffn_in, shortcut_in)
            else:
                ffn_out = self.mlp(ffn_in)
            streams = self.ffn_wide_residual.write(streams, ffn_out)

        return streams, next_topk


class MistralLarge5Model(nn.Module):
    """Mistral 5 trunk with 3-stream wide residuals and hybrid GDP/SparseMQA blocks."""

    def __init__(self, config: TextConfig) -> None:
        super().__init__()
        self.config = config
        self.specs = config.layer_specs()
        self.num_residual_streams = config.num_residual_streams

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [MistralLarge5DecoderLayer(config, spec) for spec in self.specs]
        self.wide_residual_readout = WideResidualReadout(config.num_residual_streams)
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.fa_idx = next(
            (i for i, spec in enumerate(self.specs) if not spec.is_linear_attention),
            None,
        )

    def __call__(
        self,
        inputs: mx.array,
        cache: list[GDPCache | MQACache] | None = None,
        gdn_sink: list[Any] | None = None,
        compile_gdp: bool = True,
    ) -> mx.array:
        h = self.embed_tokens(inputs)
        layer_caches: list[Any] = (
            cache if cache is not None else [None] * len(self.layers)
        )

        fa_mask: Any | None = None
        if self.fa_idx is not None:
            fa_mask = create_attention_mask(h, layer_caches[self.fa_idx])

        streams = mx.broadcast_to(
            mx.expand_dims(h, axis=-2),
            (h.shape[0], h.shape[1], self.num_residual_streams, h.shape[2]),
        )

        shared_topk: mx.array | None = None
        for layer, layer_cache in zip(self.layers, layer_caches, strict=False):
            mask = None if layer.is_linear_attention else fa_mask
            streams, shared_topk = layer(
                streams,
                mask=mask,
                cache=layer_cache,
                shared_topk_idx=shared_topk,
                gdn_sink=gdn_sink,
                compile_gdp=compile_gdp,
            )

        return self.wide_residual_readout.read_normed(streams, self.norm)


class NemoChonkModel(nn.Module):
    """Mistral 5 (NemoChonk-Nano-95B-A7B) CausalLM with native MTP & M4 Pro optimizations."""

    def __init__(self, config: TextConfig) -> None:
        super().__init__()
        self.config = config
        self.model = MistralLarge5Model(config)
        self.unemb_logits_in_fp32 = bool(config.unemb_logits_in_fp32)
        if not config.tie_word_embeddings:
            self.lm_head: nn.Module | None = nn.Linear(
                config.hidden_size, config.vocab_size, bias=False
            )
        else:
            self.lm_head = None
        # Optional fast 4-bit draft-only lm_head shadow (never affects exact target logits!)
        self._draft_lm_head: nn.QuantizedLinear | None = None
        self.preset_name: str = "exact"
        self.default_kv_quant: KVQuantMode = "bf16"

    @property
    def layers(self) -> list[MistralLarge5DecoderLayer]:
        return self.model.layers

    @property
    def has_mtp(self) -> bool:
        return "mtp" in self

    @property
    def mtp_depth(self) -> int:
        if not self.has_mtp:
            return 0
        return int(self.mtp.depth)

    def attach_mtp(self) -> None:
        if self.config.mtp_config and "mtp" not in self:
            self.mtp = MistralLarge5MTP(self.config, self.config.mtp_config)

    def make_cache(
        self,
        *,
        kv_quant: KVQuantMode | None = None,
        max_tokens: int | None = None,
    ) -> list[GDPCache | MQACache]:
        kvq = kv_quant or self.default_kv_quant
        caches: list[GDPCache | MQACache] = []
        for layer in self.model.layers:
            if layer.is_linear_attention:
                caches.append(GDPCache())
            else:
                caches.append(
                    MQACache(
                        kv_quant=kvq,
                        has_indexer=layer.has_indexer,
                        max_tokens=max_tokens,
                    )
                )
        return caches

    def make_mtp_cache(self, *, kv_quant: KVQuantMode | None = None) -> list[MQACache]:
        if not self.has_mtp:
            return []
        return self.mtp.make_cache(kv_quant=kv_quant or self.default_kv_quant)

    def apply_preset(self, preset: PresetConfig) -> dict[str, Any]:
        """Apply an optimization preset (exact, exact-fast-draft, lean, turbo)."""
        self.preset_name = preset.name
        self.default_kv_quant = preset.kv_quant
        report: dict[str, Any] = {"preset": preset.name, "kv_quant": preset.kv_quant}

        # 1. Lean dense quantization (8-bit -> 4-bit on non-expert dense projections, including MTP!)
        if preset.lean_dense_q4:
            converted = 0
            all_layers: list[Any] = list(self.model.layers)
            if self.has_mtp:
                all_layers.extend(self.mtp.layers)
            for layer in all_layers:
                attn = layer.self_attn
                for attr in ("wqkv_gate", "qkv_proj", "o_proj"):
                    mod = getattr(attn, attr, None)
                    if isinstance(mod, nn.QuantizedLinear) and mod.bits > 4 and mod.weight.shape[-1] >= 16:
                        setattr(attn, attr, _re_quantize_linear(mod, bits=4, group_size=64))
                        converted += 1
                mlp = layer.mlp
                if isinstance(mlp, ClampedReLU2FeedForward):
                    for attr in ("w1", "w2"):
                        mod = getattr(mlp, attr)
                        if isinstance(mod, nn.QuantizedLinear) and mod.bits > 4:
                            setattr(mlp, attr, _re_quantize_linear(mod, bits=4, group_size=64))
                            converted += 1
                elif isinstance(mlp, MistralLatentMoE):
                    for attr in ("w1", "w2"):
                        mod = getattr(mlp.shared_experts, attr)
                        if isinstance(mod, nn.QuantizedLinear) and mod.bits > 4:
                            setattr(mlp.shared_experts, attr, _re_quantize_linear(mod, bits=4, group_size=64))
                            converted += 1
                if hasattr(layer, "clear_compiled"):
                    layer.clear_compiled()
                mx.clear_cache()
            if self.has_mtp:
                self.mtp.clear_compiled()
            report["lean_dense_layers_converted"] = converted

        # 2. Optional lean target lm_head quantization
        if (
            preset.lean_lm_head_bits is not None
            and isinstance(self.lm_head, nn.QuantizedLinear)
            and self.lm_head.bits > preset.lean_lm_head_bits
        ):
            self.lm_head = _re_quantize_linear(self.lm_head, bits=preset.lean_lm_head_bits, group_size=64)
            report["lm_head_bits"] = preset.lean_lm_head_bits

        # 3. Draft-only 4-bit shadow lm_head (halves MTP draft bandwidth with 0% target loss!)
        if preset.draft_head_q4 and self.lm_head is not None:
            if isinstance(self.lm_head, nn.QuantizedLinear) and self.lm_head.bits <= 4:
                self._draft_lm_head = self.lm_head
            else:
                self._draft_lm_head = _re_quantize_linear(self.lm_head, bits=4, group_size=64)
            report["draft_head_q4"] = True
        else:
            self._draft_lm_head = None

        # 4. Dynamic top-p MoE routing & MXFP4 bit-plane tiering
        bp_layers = 0
        for layer in self.model.layers:
            if isinstance(layer.mlp, MistralLatentMoE):
                layer.mlp.top_p = float(preset.moe_top_p)
                layer.mlp.min_k = int(preset.moe_min_k)
                if (
                    preset.bitplane_mxfp4_full_m < layer.mlp.top_k
                    and layer.mlp.switch_mlp.enable_mxfp4_bitplane(preset.bitplane_mxfp4_full_m)
                ):
                    bp_layers += 1
        if self.has_mtp:
            for ml in self.mtp.layers:
                if (
                    isinstance(ml.mlp, MistralLatentMoE)
                    and preset.bitplane_mxfp4_full_m < ml.mlp.top_k
                    and ml.mlp.switch_mlp.enable_mxfp4_bitplane(preset.bitplane_mxfp4_full_m)
                ):
                    bp_layers += 1
        # top_p / min_k / bit-plane tiering are Python-level graph attributes captured by the
        # compiled GDP-layer and MTP fixed-shape graphs: drop every stale trace.
        for layer in self.model.layers:
            layer.clear_compiled()
        if self.has_mtp:
            self.mtp.clear_compiled()
        report["bitplane_mxfp4_layers"] = bp_layers
        return report

    def _can_use_fused_head_argmax(
        self,
        h: mx.array,
        head: nn.Module | None,
        *,
        compute_prob: bool,
    ) -> bool:
        """Whether ``project_argmax`` can use the fused kernel (``compute_prob`` works for any M)."""
        # The fused kernel always accumulates & compares in FP32; only use it when the
        # reference path also produces FP32 logits, so argmax ties resolve identically.
        if (
            head is None
            or self.training
            or not self.unemb_logits_in_fp32
            or mx.default_device() != mx.gpu
        ):
            return False
        if not (
            type(head) is nn.QuantizedLinear
            and head.mode == "affine"
            and head.bits in (4, 6, 8)
            and head.group_size == 64
            and head.weight.dtype == mx.uint32
            and "bias" not in head
        ):
            return False
        # Measured on M4 Pro (262144 x 3072): at M=4 the fused kernel turns ALU-bound for 4/6-bit
        # (q4 3.11 ms / q6 3.55 ms vs stock 2.53 / 3.13 ms), so M=4 uses it only for 8-bit heads.
        max_m = 4 if head.bits == 8 else 3
        return h.ndim == 3 and h.shape[0] == 1 and 1 <= h.shape[1] <= max_m and h.shape[2] % 64 == 0

    def project_argmax(
        self,
        h: mx.array,
        *,
        use_draft_head: bool = False,
        compute_prob: bool = False,
    ) -> tuple[mx.array, mx.array]:
        """Compute exact FP32 ``(argmax_ids [M], top1_probs [M])`` without 262k logit DRAM write."""
        head = (
            self._draft_lm_head
            if (use_draft_head and self._draft_lm_head is not None)
            else self.lm_head
        )
        if self._can_use_fused_head_argmax(h, head, compute_prob=compute_prob):
            assert isinstance(head, nn.QuantizedLinear)
            return fused_affine_lm_head_argmax(
                h,
                head.weight,
                head.scales,
                head.biases,
                bits=head.bits,
                compute_prob=compute_prob,
            )
        logits = self._project_logits(h, use_draft_head=use_draft_head)
        logits = logits.reshape(-1, logits.shape[-1])
        ids = mx.argmax(logits, axis=-1).astype(mx.int32)
        if compute_prob:
            lf = logits.astype(mx.float32)
            probs = mx.exp(mx.max(lf, axis=-1) - mx.logsumexp(lf, axis=-1))
        else:
            probs = mx.ones((logits.shape[0],), dtype=mx.float32)
        return ids, probs

    def _project_logits(self, h: mx.array, *, use_draft_head: bool = False) -> mx.array:
        if self.unemb_logits_in_fp32:
            h = h.astype(mx.float32)
        head = self._draft_lm_head if (use_draft_head and self._draft_lm_head is not None) else self.lm_head
        if head is not None:
            # On M4 Pro, MLX native QuantizedLinear already saturates DRAM bandwidth at M>=2 (~208 GB/s);
            # use our custom M4-tuned fused kernel on M=1 where it beats/matches with direct FP32 accum.
            if (
                not self.training
                and h.dtype == mx.float32
                and h.ndim == 3
                and h.shape[0] == 1
                and h.shape[1] == 1
                and h.shape[2] % 64 == 0
                and type(head) is nn.QuantizedLinear
                and head.mode == "affine"
                and head.bits in (4, 8)
                and head.group_size == 64
                and head.weight.dtype == mx.uint32
                and "bias" not in head
                and mx.default_device() == mx.gpu
            ):
                return fused_affine_decode_head(
                    h, head.weight, head.scales, head.biases, bits=head.bits
                )
            return head(h)
        return self.model.embed_tokens.as_linear(h)

    def mtp_draft_step(
        self,
        h: mx.array,
        input_ids: mx.array,
        cache: list[MQACache] | None = None,
        *,
        use_draft_head: bool = True,
        suppressed: tuple[int, ...] = (),
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Run one MTP draft step and directly return ``(tok_id, top1_prob, next_h)``.

        When ``suppressed`` is empty, fuses lm_head + online argmax/logsumexp in 2 stages
        without ever materializing the 262,144-element logits vector in DRAM.
        """
        if not self.has_mtp:
            raise RuntimeError("mtp_draft_step called without attached MTP module")
        inputs_embeds = self.model.embed_tokens(input_ids)
        out_h = self.mtp(inputs_embeds, h, cache=cache)
        last_h = out_h[:, -1:, :]
        if not suppressed:
            ids, probs = self.project_argmax(
                last_h, use_draft_head=use_draft_head, compute_prob=True
            )
            return ids[0], probs[0], out_h
        logits = self._project_logits(last_h, use_draft_head=use_draft_head)[0, -1]
        logits = mx.array(logits)
        logits[mx.array(suppressed, dtype=mx.int32)] = -mx.inf
        max_val = mx.max(logits)
        tok_id = mx.argmax(logits).astype(mx.int32)
        p1 = mx.exp(max_val - mx.logsumexp(logits))
        return tok_id, p1, out_h

    def mtp_forward(
        self,
        h: mx.array,
        input_ids: mx.array,
        cache: list[MQACache] | None = None,
        *,
        return_hidden: bool = False,
        logits_keep: int = 0,
        use_draft_head: bool = True,
    ) -> Any:
        """Run one sequential MTP draft step and project logits."""
        if not self.has_mtp:
            raise RuntimeError("mtp_forward called without attached MTP module")
        inputs_embeds = self.model.embed_tokens(input_ids)
        out_h = self.mtp(inputs_embeds, h, cache=cache)
        logits_src = (
            out_h[:, -logits_keep:, :]
            if logits_keep and out_h.shape[1] > logits_keep
            else out_h
        )
        logits = self._project_logits(logits_src, use_draft_head=use_draft_head)
        return (logits, out_h) if return_hidden else logits

    def rollback_speculative_cache(
        self,
        caches: list[GDPCache | MQACache],
        gdn_states: list[Any] | None,
        accepted: int,
        block_size: int,
    ) -> int:
        """Rewind MQA KV caches and restore GDP recurrent states in O(1) via snapshots."""
        accepted = int(accepted)
        n_keep = accepted + 1  # anchor + accepted drafts
        trim = int(block_size) - n_keep
        if trim <= 0:
            return accepted

        gdn_idx = 0
        for cache in caches:
            if isinstance(cache, GDPCache):
                assert gdn_states is not None and gdn_idx < len(gdn_states)
                entry = gdn_states[gdn_idx]
                gdn_idx += 1
                if entry[0] == "snapshot":
                    _, state_hist, conv_input, kernel_size = entry
                    cache.conv_state = mx.contiguous(
                        conv_input[:, n_keep : n_keep + kernel_size - 1]
                    )
                    cache.state = mx.contiguous(state_hist[:, n_keep - 1])
                    cache.advance(-trim)
                else:
                    _, q, k, v, g, beta, init_state, conv_input, kernel_size, mask = entry
                    _, state_n = gdp_recurrence(
                        q[:, :n_keep],
                        k[:, :n_keep],
                        v[:, :n_keep],
                        g[:, :n_keep],
                        beta[:, :n_keep],
                        state=init_state,
                        mask=mask[:, :n_keep] if mask is not None else None,
                    )
                    cache.conv_state = mx.contiguous(
                        conv_input[:, n_keep : n_keep + kernel_size - 1]
                    )
                    cache.state = state_n
                    cache.advance(-trim)
            else:
                cache.trim(trim)
        return accepted

    def estimate_active_bytes_per_token(self) -> dict[str, float]:
        """Compute exact active weight traffic (MB/tok) for single-token decode."""
        dense_b = 0
        moe_b = 0
        head_b = 0

        def _mod_bytes(mod: Any) -> int:
            if isinstance(mod, nn.QuantizedLinear):
                total = mod.weight.nbytes + mod.scales.nbytes
                if "biases" in mod:
                    total += mod.biases.nbytes
                return total
            if isinstance(mod, nn.Linear):
                return mod.weight.nbytes
            return 0

        for layer in self.model.layers:
            attn = layer.self_attn
            for attr in ("wqkv_gate", "w_decay_beta", "qkv_proj", "o_proj"):
                dense_b += _mod_bytes(getattr(attn, attr, None))
            mlp = layer.mlp
            if isinstance(mlp, ClampedReLU2FeedForward):
                dense_b += _mod_bytes(mlp.w1) + _mod_bytes(mlp.w2)
            elif isinstance(mlp, MistralLatentMoE):
                dense_b += _mod_bytes(mlp.gate)
                dense_b += _mod_bytes(mlp.routed_expert_down_proj)
                dense_b += _mod_bytes(mlp.routed_expert_up_proj)
                dense_b += _mod_bytes(mlp.shared_experts.w1) + _mod_bytes(mlp.shared_experts.w2)
                for sw in (mlp.switch_mlp.w1, mlp.switch_mlp.w2):
                    # streamed layers hold a (hot + cold)-row slab instead of all experts
                    n_rows = int(sw.weight.shape[0])
                    frac = min(mlp.top_k, n_rows) / max(1, n_rows)
                    sw_b = sw.weight.nbytes
                    if hasattr(sw, "scales"):
                        sw_b += sw.scales.nbytes
                    if hasattr(sw, "biases"):
                        sw_b += sw.biases.nbytes
                    moe_b += int(sw_b * frac)

        head_b = _mod_bytes(self.lm_head)
        total_b = dense_b + moe_b + head_b
        return {
            "dense_mb": round(dense_b / 1e6, 2),
            "routed_moe_mb": round(moe_b / 1e6, 2),
            "lm_head_mb": round(head_b / 1e6, 2),
            "total_mb": round(total_b / 1e6, 2),
            "dense_amortizable_pct": round(100.0 * (dense_b + head_b) / max(1, total_b), 1),
        }

    def __call__(
        self,
        inputs: mx.array,
        cache: list[GDPCache | MQACache] | None = None,
        *,
        skip_logits: bool = False,
        last_only: bool = False,
        argmax_only: bool = False,
        return_hidden: bool = False,
        capture_gdn: bool = False,
        compile_gdp: bool = True,
    ) -> ForwardOutput:
        gdn_sink: list[Any] | None = [] if capture_gdn else None
        out = self.model(inputs, cache=cache, gdn_sink=gdn_sink, compile_gdp=compile_gdp)
        argmax_ids: mx.array | None = None
        if skip_logits:
            logits = out[:, -1:, :1]
        elif argmax_only:
            h_src = out[:, -1:, :] if last_only else out
            argmax_ids, _ = self.project_argmax(
                h_src, use_draft_head=False, compute_prob=False
            )
            logits = out[:, -1:, :1]
        elif last_only:
            logits = self._project_logits(out[:, -1:, :])
        else:
            logits = self._project_logits(out)
        return ForwardOutput(
            logits=logits,
            hidden_states=out if return_hidden else None,
            gdn_states=gdn_sink,
            argmax_ids=argmax_ids,
        )
