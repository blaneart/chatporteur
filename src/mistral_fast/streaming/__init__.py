"""Hybrid NVMe MoE expert streaming (TurboFieldfare direct I/O + Colibri LFRU tiering)."""

from .lfru_cache import (
    LFRUExpertCache,
    LFRUTracker,
    RamBudgetPlan,
    ResolvePlan,
    expert_record_bytes_for,
    plan_ram_budget,
    resident_bytes_from_checkpoint,
)
from .native_io import StreamFile, lfru_score, lfru_should_promote, stream_native_available
from .packed_experts import (
    PackedLayer,
    PackedManifest,
    RangeClient,
    load_manifest,
    pack_model_experts,
    plan_remote_hf_repack,
    repack_remote_hf_experts,
)
from .streamer import (
    StreamingAttachInfo,
    StreamingPlaceholder,
    StreamingStats,
    StreamingSwitchClampedReLU2MLP,
    attach_streaming_experts,
    collect_streaming_stats,
    reset_streaming_stats,
    streaming_modules,
)

__all__ = [
    "LFRUExpertCache",
    "LFRUTracker",
    "PackedLayer",
    "PackedManifest",
    "RamBudgetPlan",
    "RangeClient",
    "ResolvePlan",
    "StreamFile",
    "StreamingAttachInfo",
    "StreamingPlaceholder",
    "StreamingStats",
    "StreamingSwitchClampedReLU2MLP",
    "attach_streaming_experts",
    "collect_streaming_stats",
    "expert_record_bytes_for",
    "lfru_score",
    "lfru_should_promote",
    "load_manifest",
    "pack_model_experts",
    "plan_ram_budget",
    "plan_remote_hf_repack",
    "repack_remote_hf_experts",
    "reset_streaming_stats",
    "resident_bytes_from_checkpoint",
    "stream_native_available",
    "streaming_modules",
]
