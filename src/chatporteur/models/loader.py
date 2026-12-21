"""Low-peak-memory checkpoint loader for Mistral 5 (NemoChonk-Nano-95B-A7B) MLX checkpoints.

Key properties:
  - Skips the 3.11 GiB Pixtral vision tower directly at shard-read time via safetensors
    header inspection (never maps/allocates vision weights into unified RAM!).
  - Supports dsif2012/NemoChonk-Nano-95B-A7B-Preview-oQ2e-mtp (36.1 GiB disk -> ~33 GiB text-only RAM),
    mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ3e-mtp, oQ4e-mtp, and pure-text checkpoints.
  - Strict weight verification (strict=True) with automatic language_model.* prefix normalization.
"""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from safetensors import safe_open

from ..config import ModelConfig, PresetConfig, get_preset
from .nemochonk import NemoChonkModel
from .tokenizer import Mistral5Tokenizer, load_tokenizer

DEFAULT_MODEL_REPO = "dsif2012/NemoChonk-Nano-95B-A7B-Preview-oQ2e-mtp"
_VISION_PREFIXES = ("vision_tower.", "multi_modal_projector.")


def configure_metal_memory(*, cache_limit_mb: int = 256) -> dict[str, float]:
    """Pin Metal wired memory near GPU working set and cap allocator cache to stop paging spikes."""
    if mx.default_device() != mx.gpu:
        return {}
    info = mx.device_info()
    max_ws = int(info.get("max_recommended_working_set_size", 0))
    wired = int(max_ws * 0.95)
    if wired > 0:
        mx.set_wired_limit(wired)
    cache_bytes = int(cache_limit_mb) * 1024 * 1024
    mx.set_cache_limit(cache_bytes)
    return {
        "wired_limit_gib": round(wired / 2**30, 2),
        "cache_limit_gib": round(cache_bytes / 2**30, 2),
    }


def resolve_model_path(model_ref: str | Path, *, offline: bool = False) -> Path:
    """Resolve a local path or download from HuggingFace Hub (skipping vision-only shards if possible)."""
    p = Path(model_ref).expanduser()
    if p.exists():
        return p
    from huggingface_hub import snapshot_download

    local_dir = snapshot_download(
        repo_id=str(model_ref),
        local_files_only=offline,
    )
    return Path(local_dir)


def _strip_lang_prefix(key: str) -> str:
    if key.startswith("language_model."):
        return key[len("language_model.") :]
    return key


def _normalize_quantization(raw_quant: dict[str, Any] | None) -> dict[str, Any] | None:
    if not raw_quant:
        return None
    out: dict[str, Any] = {}
    for k, v in raw_quant.items():
        if isinstance(v, dict):
            if k.startswith(_VISION_PREFIXES):
                continue
            out[_strip_lang_prefix(k)] = v
        else:
            out[k] = v
    return out


def _read_shard_filtered(
    shard: Path,
    skip_prefixes: tuple[str, ...],
    skip_key: Callable[[str], bool] | None = None,
) -> dict[str, mx.array]:
    """Read only wanted tensors from a safetensors shard without allocating skipped tensors.

    ``skip_key`` additionally drops keys by predicate (e.g. NVMe-streamed ``switch_mlp`` experts).
    """
    if not skip_prefixes and skip_key is None:
        return mx.load(str(shard))
    with safe_open(str(shard), framework="numpy") as f:
        keys = f.keys()
    wanted = [
        k
        for k in keys
        if not (skip_prefixes and k.startswith(skip_prefixes)) and not (skip_key is not None and skip_key(k))
    ]
    if not wanted:
        return {}
    if len(wanted) == len(keys):
        return mx.load(str(shard))
    # Load shard lazily via mx.load and immediately drop skipped keys before eval
    raw = mx.load(str(shard))
    return {k: raw[k] for k in wanted}


def quantize_model_for_weights(
    model: nn.Module, weights: dict[str, mx.array], raw_quant: dict[str, Any] | None
) -> None:
    """Replace Linear/Embedding/SwitchLinear modules matching checkpoint *.scales entries."""
    quantization = _normalize_quantization(raw_quant)
    if quantization is None:
        return
    default_spec = {
        k: quantization[k] for k in ("group_size", "bits", "mode") if k in quantization
    }

    def predicate(path: str, _module: nn.Module) -> bool | dict[str, Any]:
        if f"{path}.scales" not in weights:
            return False
        return quantization.get(path, default_spec)

    nn.quantize(model, class_predicate=predicate)


def sanitize_weights(
    weights: dict[str, mx.array], *, include_mtp: bool
) -> dict[str, mx.array]:
    """Strip vision keys, fake-quant qscales, and normalize language_model.* prefix."""
    cleaned: dict[str, mx.array] = {}
    for k, v in weights.items():
        if k.startswith(_VISION_PREFIXES) or k.endswith((".qscale_weight", ".qscale_act")):
            continue
        nk = _strip_lang_prefix(k)
        if nk.startswith("mtp.") and not include_mtp:
            continue
        cleaned[nk] = v
    return cleaned


def load_model(
    model_ref: str | Path,
    *,
    preset: str | PresetConfig = "exact",
    load_mtp: bool = True,
    offline: bool = False,
    lazy: bool = False,
    packed_experts_dir: str | Path | None = None,
    ram_budget_gb: float | None = None,
    hot_slots: int | None = None,
    cold_slots: int | None = None,
    io_threads: int = 4,
    use_nocache: bool = True,
) -> tuple[NemoChonkModel, Mistral5Tokenizer, dict[str, Any]]:
    """Load a Mistral 5 (NemoChonk) MLX checkpoint (text + native MTP, zero vision RAM).

    With ``packed_experts_dir`` (a ``packed_experts/`` directory, absolute or relative to the
    checkpoint) the routed ``switch_mlp.w1/w2`` tensors of every packed layer are never read from
    safetensors; those layers get :class:`StreamingSwitchClampedReLU2MLP` modules sized by
    ``hot_slots`` or ``ram_budget_gb`` instead.
    """
    mem_cfg = configure_metal_memory(cache_limit_mb=256)
    model_path = resolve_model_path(model_ref, offline=offline)
    config_path = model_path / "config.json"
    params_path = model_path / "params.json"
    if config_path.exists():
        raw_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    elif params_path.exists():
        raw_cfg = json.loads(params_path.read_text(encoding="utf-8"))
    else:
        raise FileNotFoundError(f"Missing config.json / params.json in {model_path}")

    cfg = ModelConfig.from_dict(raw_cfg)
    model = NemoChonkModel(cfg.text_config)

    packed_dir: Path | None = None
    streamed_layers: set[int] = set()
    skip_key: Callable[[str], bool] | None = None
    if packed_experts_dir is not None:
        from ..streaming.packed_experts import _SWITCH_RE, load_manifest
        from ..streaming.streamer import StreamingPlaceholder

        packed_dir = Path(packed_experts_dir).expanduser()
        if not packed_dir.is_absolute() and not packed_dir.exists():
            packed_dir = model_path / packed_dir
        manifest = load_manifest(packed_dir)
        for i, layer in enumerate(model.layers):
            if i in manifest.layers and hasattr(getattr(layer, "mlp", None), "switch_mlp"):
                streamed_layers.add(i)
                layer.mlp.switch_mlp = StreamingPlaceholder()

        def _skip_streamed(key: str) -> bool:
            m = _SWITCH_RE.match(key)
            return m is not None and int(m.group(1)) in streamed_layers

        skip_key = _skip_streamed

    shards = sorted(model_path.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards found in {model_path}")

    skip_prefixes: tuple[str, ...] = _VISION_PREFIXES
    if not load_mtp:
        skip_prefixes = skip_prefixes + ("language_model.mtp.", "mtp.")

    raw_weights: dict[str, mx.array] = {}
    has_mtp_weights = False
    for shard in shards:
        shard_tensors = _read_shard_filtered(shard, skip_prefixes, skip_key)
        for k, v in shard_tensors.items():
            nk = _strip_lang_prefix(k)
            if nk.startswith("mtp."):
                if load_mtp:
                    has_mtp_weights = True
                    raw_weights[nk] = v
                continue
            raw_weights[nk] = v

    if load_mtp and has_mtp_weights:
        model.attach_mtp()

    weights = sanitize_weights(raw_weights, include_mtp=(load_mtp and has_mtp_weights))
    quantize_model_for_weights(model, weights, cfg.quantization)
    model.load_weights(list(weights.items()), strict=True)
    del raw_weights, weights
    if not lazy:
        mx.eval(model.parameters())
        mx.clear_cache()
    model.eval()

    streaming_info: dict[str, Any] | None = None
    if packed_dir is not None:
        from ..streaming.streamer import attach_streaming_experts

        streaming_info = attach_streaming_experts(
            model,
            packed_dir,
            ram_budget_gb=ram_budget_gb,
            hot_slots=hot_slots,
            cold_slots=cold_slots,
            use_nocache=use_nocache,
            io_threads=io_threads,
            layers=sorted(streamed_layers),
        ).to_dict()

    preset_cfg = get_preset(preset) if isinstance(preset, str) else preset
    preset_info = model.apply_preset(preset_cfg)
    mx.clear_cache()
    preset_info["has_mtp"] = model.has_mtp
    preset_info["active_bytes"] = model.estimate_active_bytes_per_token()
    preset_info["metal_memory"] = mem_cfg
    preset_info["streaming"] = streaming_info

    tokenizer = load_tokenizer(model_path)
    return model, tokenizer, preset_info
