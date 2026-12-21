"""Native sequential Multi-Token Prediction (MTP) drafter for Mistral 5 (NemoChonk)."""

from __future__ import annotations

from typing import Any
import weakref

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask

from ..cache import KVQuantMode, MQACache
from ..config import TextConfig
from .moe import ClampedReLU2FeedForward, MistralLatentMoE
from .sparse_mqa import MistralSparseMQAAttention


class MistralLarge5MTPDecoderLayer(nn.Module):
    """Single-residual-stream SparseMQA + ShortcutLatentMoE layer for Mistral 5 MTP."""

    def __init__(self, config: TextConfig, mtp_cfg: dict[str, Any]) -> None:
        super().__init__()
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        dsa = mtp_cfg.get("dsa") or {}
        self.self_attn = MistralSparseMQAAttention(
            config,
            has_indexer=bool(dsa.get("topk")),
            index_topk=int(dsa["topk"]) if dsa.get("topk") else None,
            index_n_heads=int(dsa.get("n_heads", config.index_n_heads)),
            index_head_dim=int(dsa.get("head_dim", config.index_head_dim)),
            indexer_norm_eps=float(dsa.get("norm_eps", config.indexer_norm_eps)),
        )
        self.has_shortcut = bool(mtp_cfg.get("shortcut_moe"))
        is_moe = bool(mtp_cfg.get("is_moe", True))
        if is_moe:
            self.mlp: nn.Module = MistralLatentMoE(
                config, has_shortcut=self.has_shortcut, uses_wide_residual=False
            )
        else:
            self.mlp = ClampedReLU2FeedForward(
                config.hidden_size,
                config.intermediate_size,
                config.activation_tanh_clamp_scale,
            )
        self._compiled_post: Any | None = None

    def clear_compiled(self) -> None:
        self._compiled_post = None

    def _post_attn(
        self,
        residual: mx.array,
        attn_out: mx.array,
        shortcut_in: mx.array,
    ) -> tuple[mx.array, mx.array]:
        residual = residual + attn_out
        normed_ffn = self.post_attention_layernorm(residual)
        if isinstance(self.mlp, MistralLatentMoE):
            if self.has_shortcut:
                assert self.mlp.shortcut_norm is not None
                routed_in = self.mlp.shortcut_norm(shortcut_in)
            else:
                routed_in = normed_ffn
            ffn_out = self.mlp(normed_ffn, routed_in)
        else:
            ffn_out = self.mlp(normed_ffn)
        return ffn_out, residual

    def __call__(
        self,
        hidden_states: mx.array,
        residual: mx.array | None,
        mask: Any | None = None,
        cache: MQACache | None = None,
        compile_post: bool = True,
    ) -> tuple[mx.array, mx.array]:
        residual = hidden_states if residual is None else residual + hidden_states
        normed_attn = self.input_layernorm(residual)

        shortcut_in = residual
        attn_out, _ = self.self_attn(normed_attn, mask=mask, cache=cache)
        if (
            compile_post
            and not self.training
            and residual.shape[0] == 1
            and residual.shape[1] == 1
            and mx.default_device() == mx.gpu
        ):
            if self._compiled_post is None:
                layer_ref = weakref.ref(self)

                def _fn(r: mx.array, a: mx.array, s: mx.array):
                    layer = layer_ref()
                    assert layer is not None
                    return layer._post_attn(r, a, s)

                self._compiled_post = mx.compile(_fn, inputs=self.children())
            return self._compiled_post(residual, attn_out, shortcut_in)
        return self._post_attn(residual, attn_out, shortcut_in)


class MistralLarge5MTP(nn.Module):
    """Shared sequential depth-3 Lightning MTP draft head for Mistral 5."""

    def __init__(self, config: TextConfig, mtp_cfg: dict[str, Any]) -> None:
        super().__init__()
        self.config = config
        self.mtp_cfg = mtp_cfg
        self.depth = int(mtp_cfg.get("depth", 3))
        self.num_layers = int(mtp_cfg.get("n_layers", 1))
        self.norm_strategy = str(mtp_cfg.get("norm_strategy", "megatron"))

        if self.norm_strategy == "megatron":
            self.norm_e: nn.RMSNorm | None = nn.RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.norm_h: nn.RMSNorm | None = nn.RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
        else:
            self.norm_e = None
            self.norm_h = None

        self.eagle_linear = nn.Linear(
            config.hidden_size * 2, config.hidden_size, bias=False
        )
        self.layers = [
            MistralLarge5MTPDecoderLayer(config, mtp_cfg)
            for _ in range(self.num_layers)
        ]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # Compile fixed-shape T=1 pre/post-attention subgraphs on GPU decode (toggleable for
        # uncompiled reference runs; every trace is dropped by ``clear_compiled``).
        self.compile_decode: bool = True
        self._compiled_pre: Any | None = None
        self._compiled_tail: Any | None = None

    def clear_compiled(self) -> None:
        self._compiled_pre = None
        self._compiled_tail = None
        for layer in self.layers:
            layer.clear_compiled()

    def make_cache(self, kv_quant: KVQuantMode = "bf16") -> list[MQACache]:
        return [
            MQACache(kv_quant=kv_quant, has_indexer=layer.self_attn.has_indexer)
            for layer in self.layers
        ]

    def _pre_proj(self, inputs_embeds: mx.array, hidden_states: mx.array) -> mx.array:
        if self.norm_e is not None and self.norm_h is not None:
            inputs_embeds = self.norm_e(inputs_embeds)
            hidden_states = self.norm_h(hidden_states)
        return self.eagle_linear(mx.concatenate([inputs_embeds, hidden_states], axis=-1))

    def _final_norm(self, residual: mx.array, x: mx.array) -> mx.array:
        return self.norm(residual + x)

    def __call__(
        self,
        inputs_embeds: mx.array,
        hidden_states: mx.array,
        cache: list[MQACache] | None = None,
    ) -> mx.array:
        is_decode_1 = (
            self.compile_decode
            and not self.training
            and inputs_embeds.shape[0] == 1
            and inputs_embeds.shape[1] == 1
            and mx.default_device() == mx.gpu
        )
        if is_decode_1:
            if self._compiled_pre is None:
                ref = weakref.ref(self)

                def _pre(e: mx.array, h: mx.array):
                    m = ref()
                    assert m is not None
                    return m._pre_proj(e, h)

                self._compiled_pre = mx.compile(_pre, inputs=self.children())
            x = self._compiled_pre(inputs_embeds, hidden_states)
        else:
            x = self._pre_proj(inputs_embeds, hidden_states)

        first_kv = cache[0] if cache else None
        mask = create_attention_mask(x, first_kv)

        residual: mx.array | None = None
        for idx, layer in enumerate(self.layers):
            layer_cache = cache[idx] if cache else None
            x, residual = layer(
                x, residual, mask=mask, cache=layer_cache, compile_post=is_decode_1
            )

        if residual is None:
            return self.norm(x)
        if is_decode_1:
            if self._compiled_tail is None:
                ref = weakref.ref(self)

                def _tail(r: mx.array, y: mx.array):
                    m = ref()
                    assert m is not None
                    return m._final_norm(r, y)

                self._compiled_tail = mx.compile(_tail, inputs=self.children())
            return self._compiled_tail(residual, x)
        return self.norm(residual + x)
