"""Gated DeltaProduct (GDP) linear-attention mixer for Mistral 5 (NemoChonk)."""

from __future__ import annotations

from functools import partial
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from ..cache import GDPCache
from ..config import TextConfig
from ..kernels import fused_gdp_conv1d_silu, gdp_recurrence, rms_norm_gated_64


@partial(mx.compile, shapeless=True)
def _gdp_gates(
    decay: mx.array,
    beta_logits: mx.array,
    a_log: mx.array,
    dt_bias: mx.array,
    lower_bound: float | None,
) -> tuple[mx.array, mx.array]:
    log_decay = -mx.exp(a_log.astype(mx.float32)) * nn.softplus(
        decay.astype(mx.float32) + dt_bias.astype(mx.float32)
    )
    if lower_bound is not None:
        log_decay = mx.maximum(log_decay, lower_bound)
    return mx.exp(log_decay), mx.sigmoid(beta_logits.astype(mx.float32))


class RMSNormGated(nn.Module):
    """Mamba2-style grouped RMSNorm with SiLU gating before normalization."""

    def __init__(self, hidden_size: int, group_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = mx.ones((hidden_size,))
        self.group_size = group_size
        self.eps = eps

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        if self.group_size == 64:
            return rms_norm_gated_64(x, gate, self.weight, self.eps)
        orig_dtype = x.dtype
        xf = x.astype(mx.float32) * nn.silu(gate.astype(mx.float32))
        shape = xf.shape
        xg = xf.reshape(*shape[:-1], -1, self.group_size)
        var = mx.mean(xg * xg, axis=-1, keepdims=True)
        normed = (xg * mx.rsqrt(var + self.eps)).reshape(shape)
        return (normed * self.weight.astype(mx.float32)).astype(orig_dtype)


class MistralGDPAttention(nn.Module):
    """Mistral 5 Gated DeltaProduct (rank-3 Householder) linear-attention mixer."""

    def __init__(self, config: TextConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.num_householder = config.linear_num_householder
        self.decay_lower_bound = config.linear_decay_lower_bound

        self.q_dim = self.num_k_heads * self.head_k_dim
        self.k_dim = self.num_k_heads * self.num_householder * self.head_k_dim
        self.v_dim = self.num_v_heads * self.num_householder * self.head_v_dim
        self.conv_dim = self.q_dim + self.k_dim + self.v_dim
        self.output_dim = self.num_v_heads * self.head_v_dim

        self.wqkv_gate = nn.Linear(
            self.hidden_size, self.conv_dim + self.output_dim, bias=False
        )
        self.w_decay_beta = nn.Linear(
            self.hidden_size,
            self.num_v_heads * (1 + self.num_householder),
            bias=False,
        )
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )
        self.A_log = mx.zeros((self.num_v_heads,), dtype=mx.float32)
        self.dt_bias = mx.zeros((self.num_v_heads,), dtype=mx.float32)
        self.o_norm = RMSNormGated(
            self.output_dim, group_size=self.head_v_dim, eps=config.rms_norm_eps
        )
        self.o_proj = nn.Linear(self.output_dim, self.hidden_size, bias=False)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: GDPCache | None = None,
        gdn_sink: list[Any] | None = None,
    ) -> mx.array:
        batch, seq_len, _ = x.shape

        qkv_gate = self.wqkv_gate(x)
        mixed_qkv = qkv_gate[..., : self.conv_dim]
        gate = qkv_gate[..., self.conv_dim :]

        decay_beta = self.w_decay_beta(x)
        decay = decay_beta[..., : self.num_v_heads]
        beta_logits = decay_beta[..., self.num_v_heads :].reshape(
            batch, seq_len, self.num_v_heads, self.num_householder
        )

        if cache is not None and cache.conv_state is not None:
            conv_state = cache.conv_state
        else:
            conv_state = mx.zeros(
                (batch, self.conv_kernel_size - 1, self.conv_dim), dtype=x.dtype
            )

        if mask is not None:
            mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)

        # Save full conv_input only when rollback tracing is requested
        capture_snapshot = gdn_sink is not None and 1 < seq_len <= 32
        if capture_snapshot or gdn_sink is not None:
            conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        else:
            conv_input = None

        if seq_len <= 8 and mask is None:
            mixed_qkv, new_conv_state = fused_gdp_conv1d_silu(
                conv_state, mixed_qkv, self.conv1d.weight
            )
            if cache is not None:
                cache.conv_state = new_conv_state
        else:
            if conv_input is None:
                conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
            if cache is not None:
                n_keep = self.conv_kernel_size - 1
                cache.conv_state = mx.contiguous(conv_input[:, -n_keep:, :])
            mixed_qkv = nn.silu(self.conv1d(conv_input))

        q, k, v = mx.split(mixed_qkv, [self.q_dim, self.q_dim + self.k_dim], axis=-1)
        q = q.reshape(batch, seq_len, self.num_k_heads, self.head_k_dim)
        k = k.reshape(
            batch, seq_len, self.num_k_heads, self.num_householder, self.head_k_dim
        )
        v = v.reshape(
            batch, seq_len, self.num_v_heads, self.num_householder, self.head_v_dim
        )

        g, beta = _gdp_gates(
            decay, beta_logits, self.A_log, self.dt_bias, self.decay_lower_bound
        )

        state = cache.state if cache is not None else None
        out, state_out = gdp_recurrence(
            q,
            k,
            v,
            g,
            beta,
            state=state,
            mask=mask,
            return_all_states=capture_snapshot,
        )
        if capture_snapshot:
            new_state = state_out[:, -1]
            assert gdn_sink is not None and conv_input is not None
            gdn_sink.append(("snapshot", state_out, conv_input, self.conv_kernel_size))
        else:
            new_state = state_out
            if gdn_sink is not None:
                assert conv_input is not None
                gdn_sink.append(
                    ("replay", q, k, v, g, beta, state, conv_input, self.conv_kernel_size, mask)
                )
        if cache is not None:
            cache.state = new_state
            cache.advance(seq_len)

        out = out.reshape(batch, seq_len, self.output_dim)
        out = self.o_norm(out, gate)
        return self.o_proj(out)
