"""
Build a Nano checkpoint whose routed experts are Mistral's own 4-bit (MXFP4) weights, streamed from the SSD.

Mistral publishes the experts of NemoChonk-Nano-95B-A7B-Preview in MXFP4. The MLX checkpoint this project uses keeps
them at 2-bit. This script takes the experts from Mistral's files and everything else from the MLX checkpoint:

    python scripts/pack_native_nano.py NATIVE_DIR MLX_DIR OUT_DIR

No weight is converted. The engine's MXFP4 kernels read the published bytes, and the draft layer of the MLX checkpoint
already stores them that way, which is checked first. The result needs about 57 GiB.
"""
from __future__ import annotations

import argparse
import json
import mmap
import os
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__:
    from .stream_pack_flash_oqh2 import (
        parse_safetensors_header,
        round_up,
        save_manifest,
        write_aligned_safetensors,
    )
else:
    from stream_pack_flash_oqh2 import (
        parse_safetensors_header,
        round_up,
        save_manifest,
        write_aligned_safetensors,
    )

SOURCE = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
TRUNK_FILE = "model.safetensors"
# Engine segment, published tensor, engine dtype, bytes per element.
SEGMENTS = (
    ("w1.weight", "w1.weight", "uint32", 4),
    ("w1.scales", "w1.weight_scale", "uint8", 1),
    ("w2.weight", "w2.weight", "uint32", 4),
    ("w2.scales", "w2.weight_scale", "uint8", 1),
)
MLX_EXPERTS = re.compile(r"language_model\.model\.layers\.\d+\.mlp\.switch_mlp\.")


class Tensors:
    """Every tensor of a directory of safetensors files, memory-mapped."""

    def __init__(self, directory: Path):
        self.info: dict[str, tuple[memoryview, int, dict]] = {}
        for path in sorted(directory.glob("*.safetensors")):
            start, header = parse_safetensors_header(path)
            with open(path, "rb") as f:
                view = memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
            for name, meta in header.items():
                if name != "__metadata__":
                    self.info[name] = (view, start, meta)
        if not self.info:
            raise ValueError(f"no safetensors files in {directory}")

    def __contains__(self, name: str) -> bool:
        return name in self.info

    def bytes(self, name: str) -> memoryview:
        view, start, meta = self.info[name]
        a, b = meta["data_offsets"]
        return view[start + a : start + b]

    def shape(self, name: str) -> list[int]:
        return self.info[name][2]["shape"]

    def dtype(self, name: str) -> str:
        return self.info[name][2]["dtype"]


def pair_layers(native: Tensors, mlx: Tensors) -> list[tuple[int, int]]:
    """Mistral numbers attention and feed-forward blocks separately, MLX numbers them together. Pair the expert layers in
    order, then require the same router in both."""
    published = sorted({int(m[1]) for n in native.info if (m := re.match(r"layers\.(\d+)\.experts\.", n))})
    ours = sorted({int(m[1]) for n in mlx.info if (m := re.match(r"language_model\.model\.layers\.(\d+)\.mlp\.gate\.", n))})
    if not ours or len(published) != len(ours):
        raise ValueError(f"{len(published)} published expert layers, but {len(ours)} in the MLX checkpoint")
    for a, b in zip(published, ours):
        for name in ("gate.weight", "router_biases"):
            if native.bytes(f"layers.{a}.{name}") != mlx.bytes(f"language_model.model.layers.{b}.mlp.{name}"):
                raise ValueError(f"published layer {a} and MLX layer {b} have different routers ({name})")
    return list(zip(published, ours))


def check_draft_experts(native: Tensors, mlx: Tensors) -> int:
    """The MLX checkpoint stores the draft layer's experts in MXFP4. They must be the published bytes, unchanged."""
    count = 0
    for segment, published, _, _ in SEGMENTS:
        name = f"language_model.mtp.layers.0.mlp.switch_mlp.{segment}"
        if name not in mlx:
            raise ValueError(f"the MLX checkpoint has no {name} to check the format against")
        data, count = mlx.bytes(name), mlx.shape(name)[0]
        size = len(data) // count
        for e in range(count):
            if data[e * size : (e + 1) * size] != native.bytes(f"mtp_layers.0.experts.{e}.{published}"):
                raise ValueError(f"draft expert {e} ({segment}) differs from the published weights")
    return count


def layer_layout(native: Tensors, published: int, ours: int) -> dict:
    """The record layout `PackedLayer.problem` in PackValidation.swift expects for MXFP4 experts."""
    experts = 1 + max(int(m[1]) for n in native.info if (m := re.match(rf"layers\.{published}\.experts\.(\d+)\.", n)))
    hidden, half = native.shape(f"layers.{published}.experts.0.w1.weight")
    segments, offset = [], 0
    for segment, name, dtype, width in SEGMENTS:
        rows, row_bytes = native.shape(f"layers.{published}.experts.0.{name}")
        segments.append({"name": segment, "dtype": dtype, "shape": [rows, row_bytes // width], "offset": offset,
                         "nbytes": rows * row_bytes})
        offset += rows * row_bytes
    return {"layer_idx": ours, "file": f"layer_{ours:02d}.bin", "num_experts": experts, "record_bytes": round_up(offset),
            "payload_bytes": offset, "mode": "mxfp4", "bits": 4, "group_size": 32, "input_dims": half * 2,
            "hidden_dims": hidden, "segments": segments}


def records(native: Tensors, published: int, layout: dict):
    for e in range(layout["num_experts"]):
        parts = []
        for (_, name, _, _), segment in zip(SEGMENTS, layout["segments"]):
            tensor = f"layers.{published}.experts.{e}.{name}"
            data = native.bytes(tensor)
            if native.dtype(tensor) != "U8" or len(data) != segment["nbytes"]:
                raise ValueError(f"unexpected format of {tensor}")
            parts.append(data)
        parts.append(bytes(layout["record_bytes"] - layout["payload_bytes"]))
        yield parts


def pack_layer(native: Tensors, published: int, layout: dict, directory: Path) -> None:
    target = directory / layout["file"]
    temp = target.with_suffix(".tmp")
    with open(temp, "wb", buffering=0) as f:
        for parts in records(native, published, layout):
            block = b"".join(parts)
            if f.write(block) != len(block):
                raise OSError(f"short write to {temp}")
        os.fsync(f.fileno())
    # Read it back before it gets its final name.
    with open(temp, "rb") as f:
        for e, parts in enumerate(records(native, published, layout)):
            if f.read(layout["record_bytes"]) != b"".join(parts):
                raise OSError(f"expert {e} of {temp} does not match its source")
    os.replace(temp, target)


def build(native_dir: Path, mlx_dir: Path, out: Path, workers: int = 4) -> None:
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty")
    native, mlx = Tensors(native_dir), Tensors(mlx_dir)
    pairs = pair_layers(native, mlx)
    print(f"{check_draft_experts(native, mlx)} draft experts and {len(pairs)} routers match the published weights", flush=True)
    layouts = [layer_layout(native, a, b) for a, b in pairs]
    trunk = [n for n in mlx.info if not MLX_EXPERTS.match(n)]
    need = sum(x["record_bytes"] * x["num_experts"] for x in layouts) + sum(len(mlx.bytes(n)) for n in trunk)
    out.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(out).free < need + (5 << 30):
        raise OSError(f"needs {need / 2**30:.0f} GiB plus 5 GiB to spare")
    packed = out / "packed_experts"
    packed.mkdir()

    write_aligned_safetensors(out / TRUNK_FILE, [(n, mlx.dtype(n), mlx.shape(n), mlx.bytes(n)) for n in trunk], {"format": "mlx"})
    index = {"metadata": {}, "weight_map": dict.fromkeys(sorted(trunk), TRUNK_FILE)}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=1) + "\n")
    for path in mlx_dir.iterdir():
        if path.is_file() and path.suffix in (".json", ".jinja") and path.name not in (
            "model.safetensors.index.json", "oq_imatrix_report.json"
        ):
            shutil.copyfile(path, out / path.name)
    if (native_dir / "LICENSE.md").is_file():
        shutil.copyfile(native_dir / "LICENSE.md", out / "LICENSE.md")
    print(f"{len(trunk)} other tensors copied", flush=True)

    done = 0
    with ThreadPoolExecutor(workers) as pool:
        for _ in pool.map(lambda job: pack_layer(native, job[0][0], job[1], packed), zip(pairs, layouts)):
            done += 1
            print(f"packed and verified {done}/{len(pairs)} layers", flush=True)
    # Written last: without a manifest the folder does not count as a pack.
    save_manifest(packed, {str(x["layer_idx"]): x for x in layouts}, SOURCE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("native", type=Path, help=f"download of {SOURCE}")
    parser.add_argument("mlx", type=Path, help="the 2-bit MLX checkpoint")
    parser.add_argument("out", type=Path, help="new, empty folder")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    try:
        build(args.native, args.mlx, args.out, args.workers)
    except (ValueError, OSError) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
