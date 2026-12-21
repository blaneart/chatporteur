"""Custom Apple Silicon Metal kernels for mistral-fast."""

from .bitplane_mxfp4 import split_mxfp4_bitplanes, tiered_mxfp4_relu2_moe
from .gdp_kernels import fused_gdp_conv1d_silu, gdp_recurrence, gdp_recurrence_ref
from .kv_sdpa import (
    dequantize_kv,
    fused_mqa_quant_sdpa,
    indexer_scores_h4_d128,
    quantize_kv_pair,
)
from .metal_ops import (
    clamped_relu2,
    fused_affine2_relu2_moe,
    fused_affine2_w2_weighted_sum,
    fused_affine_decode_head,
    fused_affine_lm_head_argmax,
    fused_mxfp4_relu2_moe,
    fused_router_topk,
    rms_norm_gated_64,
    wide_read2_rms_norm,
    wide_read_rms_norm,
    wide_write,
)

__all__ = [
    "clamped_relu2",
    "dequantize_kv",
    "fused_affine2_relu2_moe",
    "fused_affine2_w2_weighted_sum",
    "fused_affine_decode_head",
    "fused_affine_lm_head_argmax",
    "fused_gdp_conv1d_silu",
    "fused_mqa_quant_sdpa",
    "fused_mxfp4_relu2_moe",
    "fused_router_topk",
    "gdp_recurrence",
    "gdp_recurrence_ref",
    "indexer_scores_h4_d128",
    "quantize_kv_pair",
    "rms_norm_gated_64",
    "split_mxfp4_bitplanes",
    "tiered_mxfp4_relu2_moe",
    "wide_read2_rms_norm",
    "wide_read_rms_norm",
    "wide_write",
]
