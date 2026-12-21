"""Wide residuals, Clamped-ReLU2 FFN, and Latent Shortcut MoE for Mistral 5 (NemoChonk).

Hot-path accelerations on Apple Silicon (including M4 Pro without NAX):
  - Fused 1-SIMD-group 512-expert sigmoid/softmax router + bias + top-10 + optional top-p
  - Fused 2-bit affine (group 64) switch_mlp.w1 + clamped ReLU2 (oQ2e)
  - Fused 2-bit affine (group 64) switch_mlp.w2 + weighted sum across active experts (zero intermediate!)
  - Fused 4-bit MXFP4 (group 32) switch_mlp.w1 + clamped ReLU2 (MTP & oQ4e) + optional progressive bit-plane tiering
  - Sorted gather_qmm path for longer prefill sequences (T > 8)
"""

from __future__ import annotations

from functools import partial

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.switch_layers import (
    QuantizedSwitchLinear,
    SwitchLinear,
    _gather_sort,
    _scatter_unsort,
)

from ..config import TextConfig
from ..kernels import (
    clamped_relu2,
    fused_affine2_relu2_moe,
    fused_affine2_w2_weighted_sum,
    fused_router_topk,
    split_mxfp4_bitplanes,
    tiered_mxfp4_relu2_moe,
    wide_read_rms_norm,
    wide_write,
)


@partial(mx.compile, shapeless=True)
def _combine_experts(expert_outs: mx.array, scores: mx.array) -> mx.array:
    return mx.sum(expert_outs * scores[..., None].astype(expert_outs.dtype), axis=-2)


class WideResidualReadout(nn.Module):
    """Mix wide residual streams into one model-width tensor."""

    def __init__(self, num_residuals: int) -> None:
        super().__init__()
        self.num_residuals = num_residuals
        self.read_logit = mx.zeros((num_residuals,), dtype=mx.float32)

    def read_normed(self, streams: mx.array, norm: nn.RMSNorm) -> mx.array:
        return wide_read_rms_norm(streams, self.read_logit, norm.weight, norm.eps)


class WideResidualConnection(WideResidualReadout):
    """Wide residual stream reader + retention-discounted writer."""

    def __init__(self, num_residuals: int, max_forget: float) -> None:
        super().__init__(num_residuals)
        self.max_forget = float(max_forget)
        self.write_logit = mx.zeros((num_residuals,), dtype=mx.float32)
        self.retention_logit = mx.zeros((num_residuals,), dtype=mx.float32)

    def write(self, streams: mx.array, update: mx.array) -> mx.array:
        return wide_write(
            streams, update, self.write_logit, self.retention_logit, self.max_forget
        )


class ClampedReLU2FeedForward(nn.Module):
    """Non-gated feed-forward network with tanh-clamped squared ReLU."""

    def __init__(
        self, hidden_size: int, intermediate_size: int, clamp_scale: float
    ) -> None:
        super().__init__()
        self.clamp_scale = clamp_scale
        self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(clamped_relu2(self.w1(x), self.clamp_scale))


class SwitchClampedReLU2MLP(nn.Module):
    """Switched expert MLP with fused M4-Pro-native affine2/MXFP4 kernels & sorted prefill."""

    def __init__(
        self,
        input_dims: int,
        hidden_dims: int,
        num_experts: int,
        clamp_scale: float,
    ) -> None:
        super().__init__()
        self.clamp_scale = clamp_scale
        self.w1 = SwitchLinear(input_dims, hidden_dims, num_experts, bias=False)
        self.w2 = SwitchLinear(hidden_dims, input_dims, num_experts, bias=False)
        # Optional bit-plane split cache for MXFP4 tiered-bit mode
        self._bp_w1: tuple[mx.array, mx.array] | None = None
        self._bp_full_m: int = 10

    def enable_mxfp4_bitplane(self, full_m: int) -> bool:
        """Losslessly split MXFP4 w1 into (base2, refine2) planes (0 extra RAM)."""
        w = self.w1
        if (
            type(w) is QuantizedSwitchLinear
            and w.mode == "mxfp4"
            and w.bits == 4
            and w.group_size == 32
        ):
            base2, refine2 = split_mxfp4_bitplanes(w.weight)
            mx.eval(base2, refine2)
            self._bp_w1 = (base2, refine2)
            self._bp_full_m = int(full_m)
            return True
        return False

    def select_path(self, n_tok: int, top_k: int, in_dim: int) -> str:
        """Kernel choice for a routing step: ``"affine2"``, ``"bitplane"`` or ``"general"``."""
        w1 = self.w1
        w2 = self.w2
        if mx.default_device() != mx.gpu or self.training or not 1 <= n_tok <= 8:
            return "general"
        # Fast path 1: Fused 2-bit affine (g=64) W1+ReLU2 + Fused W2+WeightedSum (oQ2e decode/verify!)
        if (
            type(w1) is QuantizedSwitchLinear
            and w1.mode == "affine"
            and w1.bits == 2
            and w1.group_size == 64
            and "bias" not in w1
            and type(w2) is QuantizedSwitchLinear
            and w2.mode == "affine"
            and w2.bits == 2
            and w2.group_size == 64
            and "bias" not in w2
            and in_dim % 64 == 0
            and w2.weight.shape[2] * 16 % 64 == 0
        ):
            return "affine2"
        # Fast path 2: Progressive Bit-Plane MXFP4 (when bitplane tiering is active on MTP/oQ4e)
        if (
            self._bp_w1 is not None
            and self._bp_full_m < top_k
            and type(w1) is QuantizedSwitchLinear
            and w1.mode == "mxfp4"
            and w1.bits == 4
            and w1.group_size == 32
            and "bias" not in w1
        ):
            return "bitplane"
        return "general"

    def run_path(
        self,
        path: str,
        x: mx.array,
        indices: mx.array,
        scores: mx.array,
        *,
        do_sort: bool,
    ) -> mx.array:
        w1 = self.w1
        w2 = self.w2
        if path == "affine2":
            h = fused_affine2_relu2_moe(
                x, w1.weight, w1.scales, w1.biases, indices, self.clamp_scale, scores=scores
            )
            return fused_affine2_w2_weighted_sum(
                h, w2.weight, w2.scales, w2.biases, indices, scores
            )
        if path == "bitplane":
            assert self._bp_w1 is not None
            top_k = indices.shape[-1]
            ranks = mx.arange(top_k, dtype=mx.int32)
            tiers = mx.where(scores > 0.0, mx.where(ranks < self._bp_full_m, 2, 1), 0).astype(
                mx.uint8
            )
            h = tiered_mxfp4_relu2_moe(
                x,
                self._bp_w1[0],
                self._bp_w1[1],
                w1.scales,
                indices,
                tiers,
                self.clamp_scale,
            )
            y = w2(mx.expand_dims(h, -2), indices, sorted_indices=False).squeeze(-2)
            return _combine_experts(y, scores)

        # General / prefill path: sort by expert index for coalesced gather_qmm when batch is large
        x_exp = mx.expand_dims(x, (-2, -3))
        idx = indices
        inv_order = None
        if do_sort:
            x_exp, idx, inv_order = _gather_sort(x_exp, indices)
        h = clamped_relu2(w1(x_exp, idx, sorted_indices=do_sort), self.clamp_scale)
        y = w2(h, idx, sorted_indices=do_sort)
        if do_sort:
            y = _scatter_unsort(y, inv_order, indices.shape)
        return _combine_experts(y.squeeze(-2), scores)

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        scores: mx.array,
    ) -> mx.array:
        n_tok = x.shape[0] * x.shape[1]
        path = self.select_path(n_tok, indices.shape[-1], x.shape[-1])
        return self.run_path(path, x, indices, scores, do_sort=indices.size >= 64)


class MistralLatentMoE(nn.Module):
    """Shortcut latent MoE with clamped squared-ReLU routed and shared experts."""

    def __init__(
        self,
        config: TextConfig,
        *,
        has_shortcut: bool = True,
        uses_wide_residual: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.latent_size = config.moe_latent_size
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = float(config.routed_scaling_factor)
        self.scoring_func = config.scoring_func
        self.norm_topk_prob = config.norm_topk_prob
        self.router_bias_space = config.router_bias_space
        self.has_shortcut = has_shortcut
        self.uses_wide_residual = uses_wide_residual
        # Configurable dynamic top-p routing (defaults to exact top_p=1.0)
        self.top_p = 1.0
        self.min_k = self.top_k

        self.shortcut_wide_residual: WideResidualReadout | None = (
            WideResidualReadout(config.num_residual_streams) if uses_wide_residual else None
        )
        self.shortcut_norm: nn.RMSNorm | None = (
            nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps) if has_shortcut else None
        )
        self.gate = nn.Linear(config.hidden_size, self.num_experts, bias=False)
        self.router_biases: mx.array | None = (
            mx.zeros((self.num_experts,), dtype=mx.float32)
            if config.use_load_balancing_bias
            else None
        )
        self.routed_expert_down_proj = nn.Linear(
            config.hidden_size, self.latent_size, bias=False
        )
        self.routed_expert_norm = nn.RMSNorm(self.latent_size, eps=config.rms_norm_eps)
        self.routed_expert_up_proj = nn.Linear(
            self.latent_size, config.hidden_size, bias=False
        )
        self.switch_mlp = SwitchClampedReLU2MLP(
            self.latent_size,
            config.moe_intermediate_size,
            self.num_experts,
            config.activation_tanh_clamp_scale,
        )
        self.shared_experts = ClampedReLU2FeedForward(
            config.hidden_size,
            config.moe_intermediate_size * config.n_shared_experts,
            config.activation_tanh_clamp_scale,
        )

    def _route(self, router_input: mx.array) -> tuple[mx.array, mx.array]:
        logits = self.gate(router_input)
        return fused_router_topk(
            logits,
            self.router_biases,
            top_k=self.top_k,
            routed_scaling_factor=self.routed_scaling_factor,
            sigmoid=(self.scoring_func == "sigmoid"),
            bias_on_logits=(self.router_bias_space == "logit"),
            norm_topk_prob=self.norm_topk_prob,
            top_p=self.top_p,
            min_k=self.min_k,
        )

    def __call__(self, ffn_input: mx.array, shortcut_input: mx.array) -> mx.array:
        inds, weights = self._route(shortcut_input)
        routed_in = self.routed_expert_down_proj(shortcut_input)
        routed_out = self.switch_mlp(routed_in, inds, weights)
        routed_out = self.routed_expert_up_proj(self.routed_expert_norm(routed_out))
        shared_out = self.shared_experts(ffn_input)
        return routed_out + shared_out
