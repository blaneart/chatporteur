#!/usr/bin/env python3
"""
Zero-duplication, resumable HuggingFace stream-packer for
MrKingLollipop/NemoChonk-Flash-422B-A24B-MLX-oQh2.

Downloads the 40 HF shards in a 2-shard sliding window (~5.4 GiB max temp disk),
keeps the 8.96 GiB shared trunk + 2.63 GiB resident MTP experts + 612 KB oqh_signs
in aligned safetensors shards, packs all 36 trunk MoE layers directly into `.mfpack`
(`packed_experts/layer_XX.bin`) with lossless dead-W1 neuron pruning (|rscale| < 2^-15)
on layers with >=10% dead rows, and deletes each raw HF shard immediately after use.

Peak extra disk overhead: ~5.4 GiB.
Final checkpoint size:    ~99.4 GiB (saves ~7.0 GiB vs raw 106.4 GiB).
"""
from __future__ import annotations

import argparse
import json
import mmap
import os
import shutil
import struct
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ID = "MrKingLollipop/NemoChonk-Flash-422B-A24B-MLX-oQh2"
# Keep the standalone installer in sync with CheckpointCatalog.swift.
FLASH_REVISION = "6d6216c972c02ac5249d0a32528d5325f453d226"
PAGE_SIZE = 4096
DEAD_BF16_THRESH = 0x3800  # abs(bf16) < 2^-15 = 3.0517578125e-5 -> ClampedReLU2(y) < 1e-15
PRUNE_MIN_DEAD_FRAC = 0.10
STREAMED_SEGS = {"w1.weight", "w1.rscale", "w2.weight", "w2.rscale"}
CONFIG_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "special_tokens_map.json",
]
REQUIRED_FILES = {"config.json", "tokenizer.json"}  # the engine can't load the checkpoint without them

DTYPE_NBYTES = {
    "BOOL": 1, "U8": 1, "I8": 1,
    "F16": 2, "BF16": 2, "U16": 2, "I16": 2,
    "F32": 4, "U32": 4, "I32": 4,
    "F64": 8, "U64": 8, "I64": 8,
}
NUMPY_NAMES = {
    "BF16": "bfloat16", "F16": "float16", "F32": "float32",
    "U8": "uint8", "I8": "int8", "U16": "uint16", "I16": "int16",
    "U32": "uint32", "I32": "int32", "U64": "uint64", "I64": "int64",
    "F64": "float64", "BOOL": "bool",
}


def round_up(n: int, align: int = PAGE_SIZE) -> int:
    return (n + align - 1) // align * align


def parse_safetensors_header(path: Path) -> Tuple[int, Dict[str, dict]]:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return 8 + hlen, hdr


def write_aligned_safetensors(
    out_path: Path,
    tensors: List[Tuple[str, str, List[int], bytes | memoryview]],
    metadata: Optional[Dict[str, str]] = None,
    align: int = 16,
) -> None:
    """Write a safetensors file whose data start and every tensor are `align`-byte aligned
    so Swift Metal zero-copy mmap requires zero aligned copies."""
    header: Dict[str, object] = {}
    if metadata:
        header["__metadata__"] = metadata
    # Build initial offsets (every tensor padded to `align`? Safetensors allows contiguous only if
    # offsets match byte length! So align header end to 16 bytes — and all MLX U32/BF16 tensors
    # of even dim are already 16-byte multiples, or we sort 16-byte-multiple tensors first!).
    def sort_key(item):
        name, dt, shape, buf = item
        n = len(buf)
        return (0 if n % 16 == 0 else (1 if n % 8 == 0 else 2), name)

    ordered = sorted(tensors, key=sort_key)
    off = 0
    for name, dt, shape, buf in ordered:
        n = len(buf)
        header[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + n]}
        off += n

    # Pad JSON header with trailing spaces so (8 + len(hdr_bytes)) % 16 == 0!
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    rem = (8 + len(hdr_bytes)) % align
    if rem != 0:
        hdr_bytes += b" " * (align - rem)

    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for _, _, _, buf in ordered:
            f.write(buf)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, out_path)


def extract_tensors_from_shard(
    shard_path: Path,
    keep_names: List[str],
    out_path: Path,
    align: int = 16,
) -> Dict[str, int]:
    """Stream selected tensors from `shard_path` into a new aligned safetensors file."""
    data_start, hdr = parse_safetensors_header(shard_path)
    meta = hdr.get("__metadata__") if isinstance(hdr.get("__metadata__"), dict) else None
    keep_set = set(keep_names)
    items = []
    for k, v in hdr.items():
        if k == "__metadata__" or k not in keep_set:
            continue
        s, e = v["data_offsets"]
        items.append((k, v["dtype"], v["shape"], s, e - s))

    def sort_key(it):
        n = it[4]
        return (0 if n % 16 == 0 else (1 if n % 8 == 0 else 2), it[0])

    items.sort(key=sort_key)
    new_hdr: Dict[str, object] = {}
    if meta:
        new_hdr["__metadata__"] = meta
    off = 0
    sizes: Dict[str, int] = {}
    for k, dt, shape, _, n in items:
        new_hdr[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + n]}
        sizes[k] = n
        off += n

    hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
    rem = (8 + len(hdr_bytes)) % align
    if rem != 0:
        hdr_bytes += b" " * (align - rem)

    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(shard_path, "rb") as src, open(tmp, "wb") as dst:
        dst.write(struct.pack("<Q", len(hdr_bytes)))
        dst.write(hdr_bytes)
        buf_sz = 16 * 1024 * 1024
        for _, _, _, s, n in items:
            src.seek(data_start + s)
            rem_n = n
            while rem_n > 0:
                chunk = src.read(min(buf_sz, rem_n))
                if not chunk:
                    raise IOError(f"unexpected EOF in {shard_path}")
                dst.write(chunk)
                rem_n -= len(chunk)
        dst.flush()
        os.fsync(dst.fileno())
    os.replace(tmp, out_path)
    return sizes


def hf_download_file(repo_id: str, filename: str, dest: Path, token: Optional[str] = None) -> Path:
    """Download a single HF file using huggingface_hub (if installed, supports Xet/fast resume)
    or streaming urllib fallback."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    revision = FLASH_REVISION if repo_id == REPO_ID else "main"
    try:
        from huggingface_hub import hf_hub_download
        # Download directly into temp staging dir (no duplicate cache copy!)
        local_dir = dest.parent
        got = hf_hub_download(
            repo_id=repo_id,
            revision=revision,
            filename=filename,
            local_dir=str(local_dir),
            token=token,
        )
        # The model directory may already contain the user's own .cache.
        return Path(got)
    except ImportError:
        pass

    # Fallback: resumable HTTP stream
    url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{filename}"
    tmp = dest.with_suffix(dest.suffix + ".part")
    existing = tmp.stat().st_size if tmp.exists() else 0
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        resumed = existing > 0 and resp.status == 206
        sent = resp.headers.get("Content-Range") or ""
        if resumed and not sent.startswith(f"bytes {existing}-"):
            raise IOError(f"{filename}: asked for bytes {existing}-, got {sent!r}")
        length = resp.headers.get("Content-Length")
        with open(tmp, "ab" if resumed else "wb") as f:
            while True:
                chunk = resp.read(8 * 1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
    # A dropped connection ends the loop without an error. Keep the part, so that the next run resumes it.
    if length is not None and tmp.stat().st_size != (existing if resumed else 0) + int(length):
        raise IOError(f"{filename}: the connection closed early, run the script again to resume")
    os.replace(tmp, dest)
    return dest


def pack_oqh2_layer(
    layer_idx: int,
    w1_shard: Path,
    w2_shard: Path,
    out_dir: Path,
    prune_dead: bool = True,
) -> Tuple[dict, dict]:
    """Pack one trunk MoE oQh2 layer from its w1 & w2 safetensors shards into
    `out_dir/layer_XX.bin`, optionally pruning dead W1 rows (|rscale| < 2^-15)."""
    pfx = f"model.layers.{layer_idx}.mlp.experts."
    ds1, hdr1 = parse_safetensors_header(w1_shard)
    ds2, hdr2 = parse_safetensors_header(w2_shard)

    m_w1 = hdr1[pfx + "w1.weight"]
    m_rs1 = hdr1[pfx + "w1.rscale"]
    m_w2 = hdr2[pfx + "w2.weight"]
    m_rs2 = hdr2[pfx + "w2.rscale"]

    E, hidden_dim, w1_u32 = m_w1["shape"]
    _, L, w2_u32 = m_w2["shape"]
    assert m_rs1["shape"] == [E, hidden_dim]
    assert m_rs2["shape"] == [E, L]

    w1_row_bytes = w1_u32 * 4
    w2_nbytes = L * w2_u32 * 4
    rs2_nbytes = L * 2

    with open(w1_shard, "rb") as f1, open(w2_shard, "rb") as f2:
        mm1 = mmap.mmap(f1.fileno(), 0, access=mmap.ACCESS_READ)
        mm2 = mmap.mmap(f2.fileno(), 0, access=mmap.ACCESS_READ)
        rs1_u16 = w1_arr = w2_arr = rs2_arr = None
        try:
            s_rs1, e_rs1 = m_rs1["data_offsets"]
            rs1_u16 = np.frombuffer(mm1, dtype=np.uint16, count=E * hidden_dim, offset=ds1 + s_rs1).reshape(E, hidden_dim)
            alive_mask = (rs1_u16 & np.uint16(0x7FFF)) >= np.uint16(DEAD_BF16_THRESH)
            alive_counts = alive_mask.sum(axis=1)
            avg_dead_frac = 1.0 - float(alive_counts.mean()) / float(hidden_dim)
            do_prune = prune_dead and (avg_dead_frac >= PRUNE_MIN_DEAD_FRAC)

            s_w1, _ = m_w1["data_offsets"]
            s_w2, _ = m_w2["data_offsets"]
            s_rs2, _ = m_rs2["data_offsets"]

            w1_arr = np.frombuffer(mm1, dtype=np.uint8, count=E * hidden_dim * w1_row_bytes, offset=ds1 + s_w1).reshape(E, hidden_dim, w1_row_bytes)
            w2_arr = np.frombuffer(mm2, dtype=np.uint8, count=E * w2_nbytes, offset=ds2 + s_w2).reshape(E, w2_nbytes)
            rs2_arr = np.frombuffer(mm2, dtype=np.uint8, count=E * rs2_nbytes, offset=ds2 + s_rs2).reshape(E, rs2_nbytes)

            fname = f"layer_{layer_idx:02d}.bin"
            out_path = out_dir / fname
            tmp_path = out_dir / (fname + ".tmp")

            if do_prune:
                max_alive = int(alive_counts.max())
                packed_rows = round_up(max(16, max_alive), 16)
                rs1_nbytes = packed_rows * 2
                idx_nbytes = packed_rows * 2
                w1_max_nbytes = packed_rows * w1_row_bytes

                off_w2 = 0
                off_rs2 = round_up(off_w2 + w2_nbytes, 16)
                off_rs1 = round_up(off_rs2 + rs2_nbytes, 16)
                off_idx = round_up(off_rs1 + rs1_nbytes, 16)
                off_w1 = round_up(off_idx + idx_nbytes, 16)
                payload_bytes = off_w1 + w1_max_nbytes
                record_bytes = round_up(payload_bytes, PAGE_SIZE)

                expert_offsets: List[int] = []
                expert_bytes: List[int] = []
                cur_off = 0

                with open(tmp_path, "wb") as dst:
                    for e in range(E):
                        live_idx = np.flatnonzero(alive_mask[e]).astype(np.uint16)
                        n_live = len(live_idx)
                        rec_len = round_up(off_w1 + n_live * w1_row_bytes, PAGE_SIZE)
                        buf = bytearray(rec_len)
                        buf[off_w2 : off_w2 + w2_nbytes] = w2_arr[e].tobytes()
                        buf[off_rs2 : off_rs2 + rs2_nbytes] = rs2_arr[e].tobytes()

                        rs_pad = np.zeros(packed_rows, dtype=np.uint16)
                        idx_pad = np.full(packed_rows, 0xFFFF, dtype=np.uint16)
                        if n_live > 0:
                            rs_pad[:n_live] = rs1_u16[e, live_idx]
                            idx_pad[:n_live] = live_idx
                            buf[off_w1 : off_w1 + n_live * w1_row_bytes] = w1_arr[e, live_idx].tobytes()
                        buf[off_rs1 : off_rs1 + rs1_nbytes] = rs_pad.tobytes()
                        buf[off_idx : off_idx + idx_nbytes] = idx_pad.tobytes()

                        dst.write(buf)
                        expert_offsets.append(cur_off)
                        expert_bytes.append(rec_len)
                        cur_off += rec_len
                    dst.flush()
                    os.fsync(dst.fileno())

                os.replace(tmp_path, out_path)
                segments = [
                    {"name": "w2.weight", "dtype": "uint32", "shape": [L, w2_u32], "offset": off_w2, "nbytes": w2_nbytes},
                    {"name": "w2.rscale", "dtype": "bfloat16", "shape": [L], "offset": off_rs2, "nbytes": rs2_nbytes},
                    {"name": "w1.rscale", "dtype": "bfloat16", "shape": [packed_rows], "offset": off_rs1, "nbytes": rs1_nbytes},
                    {"name": "w1.row_idx", "dtype": "uint16", "shape": [packed_rows], "offset": off_idx, "nbytes": idx_nbytes},
                    {"name": "w1.weight", "dtype": "uint32", "shape": [packed_rows, w1_u32], "offset": off_w1, "nbytes": w1_max_nbytes},
                ]
                layer_entry = {
                    "layer_idx": layer_idx,
                    "file": fname,
                    "num_experts": E,
                    "record_bytes": record_bytes,
                    "payload_bytes": payload_bytes,
                    "mode": "oqh2",
                    "bits": 2,
                    "group_size": 256,
                    "input_dims": L,
                    "hidden_dims": hidden_dim,
                    "packed_hidden_dims": packed_rows,
                    "segments": segments,
                    "expert_offsets": expert_offsets,
                    "expert_bytes": expert_bytes,
                }
                raw_bytes = round_up(w2_nbytes + rs2_nbytes + hidden_dim * 2 + hidden_dim * w1_row_bytes, PAGE_SIZE) * E
                stats = {
                    "pruned": True,
                    "avg_dead_pct": avg_dead_frac * 100.0,
                    "packed_rows": packed_rows,
                    "file_bytes": cur_off,
                    "saved_bytes": raw_bytes - cur_off,
                }
                return layer_entry, stats
            else:
                rs1_nbytes = hidden_dim * 2
                w1_nbytes = hidden_dim * w1_row_bytes
                off_w2 = 0
                off_rs2 = round_up(off_w2 + w2_nbytes, 16)
                off_rs1 = round_up(off_rs2 + rs2_nbytes, 16)
                off_w1 = round_up(off_rs1 + rs1_nbytes, 16)
                payload_bytes = off_w1 + w1_nbytes
                record_bytes = round_up(payload_bytes, PAGE_SIZE)

                with open(tmp_path, "wb") as dst:
                    buf = bytearray(record_bytes)
                    for e in range(E):
                        buf[off_w2 : off_w2 + w2_nbytes] = w2_arr[e].tobytes()
                        buf[off_rs2 : off_rs2 + rs2_nbytes] = rs2_arr[e].tobytes()
                        buf[off_rs1 : off_rs1 + rs1_nbytes] = rs1_u16[e].tobytes()
                        buf[off_w1 : off_w1 + w1_nbytes] = w1_arr[e].tobytes()
                        dst.write(buf)
                    dst.flush()
                    os.fsync(dst.fileno())

                os.replace(tmp_path, out_path)
                segments = [
                    {"name": "w2.weight", "dtype": "uint32", "shape": [L, w2_u32], "offset": off_w2, "nbytes": w2_nbytes},
                    {"name": "w2.rscale", "dtype": "bfloat16", "shape": [L], "offset": off_rs2, "nbytes": rs2_nbytes},
                    {"name": "w1.rscale", "dtype": "bfloat16", "shape": [hidden_dim], "offset": off_rs1, "nbytes": rs1_nbytes},
                    {"name": "w1.weight", "dtype": "uint32", "shape": [hidden_dim, w1_u32], "offset": off_w1, "nbytes": w1_nbytes},
                ]
                layer_entry = {
                    "layer_idx": layer_idx,
                    "file": fname,
                    "num_experts": E,
                    "record_bytes": record_bytes,
                    "payload_bytes": payload_bytes,
                    "mode": "oqh2",
                    "bits": 2,
                    "group_size": 256,
                    "input_dims": L,
                    "hidden_dims": hidden_dim,
                    "segments": segments,
                }
                stats = {
                    "pruned": False,
                    "avg_dead_pct": avg_dead_frac * 100.0,
                    "packed_rows": hidden_dim,
                    "file_bytes": record_bytes * E,
                    "saved_bytes": 0,
                }
                return layer_entry, stats
        finally:
            del rs1_u16, w1_arr, w2_arr, rs2_arr
            mm1.close()
            mm2.close()


def read_small_tensors(shard_path: Path, names: List[str]) -> List[Tuple[str, str, List[int], bytes]]:
    ds, hdr = parse_safetensors_header(shard_path)
    out = []
    with open(shard_path, "rb") as f:
        for k in names:
            v = hdr[k]
            s, e = v["data_offsets"]
            f.seek(ds + s)
            out.append((k, v["dtype"], v["shape"], f.read(e - s)))
    return out


def save_manifest(pack_dir: Path, layers_map: Dict[str, dict], source: str) -> None:
    manifest = {
        "format": "mfpack",
        "version": 1,
        "page_size": PAGE_SIZE,
        "source": source,
        "layers": layers_map,
    }
    tmp = pack_dir / "manifest.json.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    os.replace(tmp, pack_dir / "manifest.json")


def save_progress_state(state_path: Path, state: dict) -> None:
    tmp = state_path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, sort_keys=True)
    os.replace(tmp, state_path)


def prepare_output(out_dir: Path, repo: str, prune: bool) -> None:
    """Only resume a pack started here with the same weights and options."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stage = out_dir / ".hf_staging"
    marker = stage / "source.json"
    source = {"repo": repo, "revision": FLASH_REVISION if repo == REPO_ID else "main", "prune": prune}
    if stage.is_symlink() or (out_dir / "packed_experts").is_symlink():
        raise ValueError("Choose a model directory without symlinked staging or expert folders")
    if marker.is_file():
        if json.loads(marker.read_text()) != source:
            raise ValueError("Staged weights or packing options differ. Choose a new --out directory.")
        return
    # Allow a pre-downloaded tokenizer and its metadata. Never combine models.
    allowed = {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja", ".cache", ".DS_Store"}
    if any(p.name not in allowed for p in out_dir.iterdir()):
        raise ValueError("Choose an empty --out directory or one containing only tokenizer files")
    if shutil.disk_usage(out_dir).free < 110 * 1024**3:
        raise OSError("Flash preparation requires 110 GiB of free space on the destination volume")
    stage.mkdir()
    marker.write_text(json.dumps(source))


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-duplication HF stream-packer for NemoChonk-Flash-422B oQh2")
    ap.add_argument("--out", default="./models/nemochonk-flash-oqh2", help="Output model directory")
    ap.add_argument("--repo", default=REPO_ID, help="HuggingFace repo id")
    ap.add_argument("--no-prune", action="store_true", help="Disable lossless dead-W1 neuron pruning")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"), help="Optional HF token")
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    pack_dir = out_dir / "packed_experts"
    stage_dir = out_dir / ".hf_staging"
    prepare_output(out_dir, args.repo, not args.no_prune)
    pack_dir.mkdir(parents=True, exist_ok=True)

    # Isolate HF/Xet caches inside stage_dir so zero bytes leak into ~/.cache/huggingface,
    # and enable Xet high-performance mode for maximum download throughput.
    xet_cache = stage_dir / "xet_cache"
    xet_cache.mkdir(exist_ok=True)
    os.environ["HF_XET_CACHE"] = str(xet_cache)
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    os.environ["HF_HUB_CACHE"] = str(stage_dir / "hub_cache")
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

    t_start = time.time()
    print(f"=== Stream-packing {args.repo} -> {out_dir} (prune_dead={not args.no_prune}) ===", flush=True)

    # 1. Fetch small config & tokenizer files
    for fname in CONFIG_FILES:
        dest = out_dir / fname
        if not dest.exists():
            try:
                hf_download_file(args.repo, fname, dest, token=args.token)
                print(f"  fetched {fname}", flush=True)
            except Exception as e:
                if fname == "tokenizer.json":  # not in the Flash repository
                    raise RuntimeError(f"Could not download {fname} from {args.repo}. Copy Nano's into {out_dir} first "
                                       "(README.md, 'Download the models without the app'), then run this again.") from e
                if fname in REQUIRED_FILES:
                    raise RuntimeError(f"Could not download {fname}. Run the same command again to continue.") from e
                print(f"  (optional {fname} skipped: {e})", flush=True)

    # 2. Fetch HF index.json (saved to stage_dir, NOT out_dir until final clean index is built)
    hf_download_file(args.repo, "model.safetensors.index.json", stage_dir / "model.safetensors.index.json", token=args.token)
    with open(stage_dir / "model.safetensors.index.json", "r", encoding="utf-8") as f:
        hf_index = json.load(f)
    wmap: Dict[str, str] = hf_index["weight_map"]

    # Partition tensors by shard
    shards = sorted(set(wmap.values()))
    shard_tensors: Dict[str, List[str]] = {sh: [] for sh in shards}
    for k, sh in wmap.items():
        shard_tensors[sh].append(k)

    # Identify trunk MoE layers and their (w1_shard, w2_shard)
    layer_w1_shard: Dict[int, str] = {}
    layer_w2_shard: Dict[int, str] = {}
    for k, sh in wmap.items():
        if k.startswith("model.layers.") and ".mlp.experts." in k:
            parts = k.split(".")
            li = int(parts[2])
            tail = ".".join(parts[5:])
            if tail == "w1.weight":
                layer_w1_shard[li] = sh
            elif tail == "w2.weight":
                layer_w2_shard[li] = sh

    # Map each shard `k` to any layer completed once shard `k` is downloaded (both w1 & w2 ready)
    shard_pos = {sh: i for i, sh in enumerate(shards)}
    layers_completed_at: Dict[str, List[int]] = {sh: [] for sh in shards}
    shard_last_needed_at: Dict[str, int] = {sh: i for i, sh in enumerate(shards)}
    for li in sorted(layer_w1_shard):
        s1, s2 = layer_w1_shard[li], layer_w2_shard[li]
        end_i = max(shard_pos[s1], shard_pos[s2])
        layers_completed_at[shards[end_i]].append(li)
        shard_last_needed_at[s1] = max(shard_last_needed_at[s1], end_i)
        shard_last_needed_at[s2] = max(shard_last_needed_at[s2], end_i)

    # Also keep shard 39 until shard 40 finishes so MTP experts can be merged cleanly
    mtp_shards = sorted({wmap[k] for k in wmap if k.startswith("mtp.layers.0.mlp.experts.")})
    if len(mtp_shards) > 1:
        end_mtp = max(shard_pos[s] for s in mtp_shards)
        for s in mtp_shards:
            shard_last_needed_at[s] = max(shard_last_needed_at[s], end_mtp)

    # Load resumable state
    manifest_path = pack_dir / "manifest.json"
    packed_layers: Dict[str, dict] = {}
    if manifest_path.exists():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            for k, lay in old.get("layers", {}).items():
                fp = pack_dir / lay["file"]
                expected_sz = (lay["expert_offsets"][-1] + lay["expert_bytes"][-1]) if "expert_offsets" in lay else lay["record_bytes"] * lay["num_experts"]
                if fp.exists() and fp.stat().st_size == expected_sz:
                    packed_layers[k] = lay
        except Exception:
            pass

    signs_dir = stage_dir / "signs"
    signs_dir.mkdir(exist_ok=True)
    state_path = stage_dir / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"done_shards": [], "total_saved_bytes": 0}
    done_shards = set(state.get("done_shards", []))
    total_saved = int(state.get("total_saved_bytes", 0))

    # Determine which shards are actually still needed to resume!
    needed_shards = set()
    # Trunk shards 1, 2, 3
    for idx_i, sh in enumerate(shards):
        if sh in ("model-00001-of-00040.safetensors", "model-00002-of-00040.safetensors"):
            if not (out_dir / f"trunk-{idx_i+1:02d}.safetensors").exists():
                needed_shards.add(sh)
        elif sh == "model-00003-of-00040.safetensors" and not (out_dir / "trunk-03.safetensors").exists():
            needed_shards.add(sh)
    # Any incomplete MoE layer needs both its w1 and w2 shards
    for li in sorted(layer_w1_shard):
        if str(li) not in packed_layers:
            needed_shards.add(layer_w1_shard[li])
            needed_shards.add(layer_w2_shard[li])
    # Any missing oqh_signs shard
    for sh in shards:
        sign_keys = [k for k in shard_tensors[sh] if k.endswith(".oqh_signs") and k.startswith("model.layers.")]
        if sign_keys and not (signs_dir / f"{sh}.safetensors").exists():
            needed_shards.add(sh)
    # MTP experts
    if not (out_dir / "mtp_experts.safetensors").exists():
        for s in mtp_shards:
            needed_shards.add(s)

    ordered_needed = [sh for sh in shards if sh in needed_shards]
    print(f"  {len(packed_layers)}/36 layers already packed; {len(ordered_needed)}/{len(shards)} shards to process", flush=True)

    # Background prefetch of next shard (window size = 2 shards on disk!)
    dl_pool = ThreadPoolExecutor(max_workers=1)
    prefetch_fut = None
    if ordered_needed:
        first_sh = ordered_needed[0]
        prefetch_fut = (first_sh, dl_pool.submit(hf_download_file, args.repo, first_sh, stage_dir / first_sh, args.token))

    live_staged: Dict[str, Path] = {}
    for pos_in_list, sh in enumerate(ordered_needed):
        # Wait for current shard download (before prefetching next, clear Xet chunk cache safely)
        assert prefetch_fut is not None and prefetch_fut[0] == sh
        sh_path = prefetch_fut[1].result()
        live_staged[sh] = sh_path
        if xet_cache.exists():
            shutil.rmtree(xet_cache, ignore_errors=True)
            xet_cache.mkdir(exist_ok=True)
        hub_cache = stage_dir / "hub_cache"
        if hub_cache.exists():
            shutil.rmtree(hub_cache, ignore_errors=True)

        # Start prefetching next shard immediately while we process this one!
        if pos_in_list + 1 < len(ordered_needed):
            nxt = ordered_needed[pos_in_list + 1]
            prefetch_fut = (nxt, dl_pool.submit(hf_download_file, args.repo, nxt, stage_dir / nxt, args.token))
        else:
            prefetch_fut = None

        sh_i = shard_pos[sh]
        free_gb = shutil.disk_usage(out_dir).free / (1024 ** 3)
        print(f"[{sh_i+1:02d}/{len(shards)}] ready {sh} ({sh_path.stat().st_size / 1e9:.2f} GB, free disk {free_gb:.1f} GiB)", flush=True)

        # A. Extract trunk tensors from shards 01, 02, 03
        if sh == "model-00001-of-00040.safetensors":
            dst = out_dir / "trunk-01.safetensors"
            if not dst.exists():
                extract_tensors_from_shard(sh_path, shard_tensors[sh], dst)
                print(f"    -> wrote {dst.name} ({dst.stat().st_size / 1e9:.2f} GB)", flush=True)
        elif sh == "model-00002-of-00040.safetensors":
            dst = out_dir / "trunk-02.safetensors"
            if not dst.exists():
                extract_tensors_from_shard(sh_path, shard_tensors[sh], dst)
                print(f"    -> wrote {dst.name} ({dst.stat().st_size / 1e9:.2f} GB)", flush=True)
        elif sh == "model-00003-of-00040.safetensors":
            dst = out_dir / "trunk-03.safetensors"
            if not dst.exists():
                non_exp = [
                    k for k in shard_tensors[sh]
                    if not (k.startswith("model.layers.") and ".mlp.experts." in k and ".".join(k.split(".")[5:]) in STREAMED_SEGS)
                ]
                extract_tensors_from_shard(sh_path, non_exp, dst)
                print(f"    -> wrote {dst.name} ({dst.stat().st_size / 1e9:.2f} GB, {len(non_exp)} tensors)", flush=True)

        # B. Extract tiny trunk oqh_signs from this shard
        sign_keys = [k for k in shard_tensors[sh] if k.endswith(".oqh_signs") and k.startswith("model.layers.")]
        if sign_keys:
            sf = signs_dir / f"{sh}.safetensors"
            if not sf.exists():
                small = read_small_tensors(sh_path, sign_keys)
                write_aligned_safetensors(sf, small)

        # C. Pack any trunk MoE layers whose w1 & w2 shards are both available
        for li in layers_completed_at[sh]:
            if str(li) in packed_layers:
                continue
            s1, s2 = layer_w1_shard[li], layer_w2_shard[li]
            p1, p2 = stage_dir / s1, stage_dir / s2
            t_pk = time.time()
            entry, st = pack_oqh2_layer(li, p1, p2, pack_dir, prune_dead=not args.no_prune)
            packed_layers[str(li)] = entry
            total_saved += st["saved_bytes"]
            save_manifest(pack_dir, packed_layers, str(out_dir))
            tag = f"PRUNED {st['avg_dead_pct']:.1f}% dead -> {st['packed_rows']}/7168 (-{st['saved_bytes']/1e6:.0f} MB)" if st["pruned"] else f"unpruned ({st['avg_dead_pct']:.1f}% dead)"
            print(f"    -> packed L{li:02d} ({st['file_bytes']/1e9:.2f} GB, {tag}) in {time.time()-t_pk:.1f}s [{len(packed_layers)}/36]", flush=True)

        # D. Once all MTP shards are present, build mtp_experts.safetensors
        if mtp_shards and sh == mtp_shards[-1] and not (out_dir / "mtp_experts.safetensors").exists():
            mtp_keys = sorted(k for k in wmap if k.startswith("mtp.layers.0.mlp.experts."))
            mtp_tensors = []
            for k in mtp_keys:
                mtp_tensors.extend(read_small_tensors(stage_dir / wmap[k], [k]))
            write_aligned_safetensors(out_dir / "mtp_experts.safetensors", mtp_tensors)
            print(f"    -> wrote mtp_experts.safetensors ({(out_dir / 'mtp_experts.safetensors').stat().st_size / 1e9:.2f} GB)", flush=True)

        # E. Immediately delete any staged shard that is no longer needed!
        for staged_sh in list(live_staged.keys()):
            if shard_last_needed_at[staged_sh] <= sh_i:
                p = live_staged.pop(staged_sh)
                if p.exists():
                    p.unlink()
                    print(f"    x deleted temp shard {staged_sh}", flush=True)

        done_shards.add(sh)
        save_progress_state(state_path, {"done_shards": sorted(done_shards), "total_saved_bytes": total_saved})

    dl_pool.shutdown(wait=True)

    # 3. Combine all tiny per-shard oqh_signs into one `oqh_signs.safetensors` (~612 KB)
    oqh_signs_path = out_dir / "oqh_signs.safetensors"
    all_signs: List[Tuple[str, str, List[int], bytes]] = []
    for sf in sorted(signs_dir.glob("*.safetensors")):
        _, hdr = parse_safetensors_header(sf)
        keys = [k for k in hdr if k != "__metadata__"]
        all_signs.extend(read_small_tensors(sf, keys))
    if all_signs:
        # Deduplicate in case trunk-03 already has L11.w1.oqh_signs
        _, hdr3 = parse_safetensors_header(out_dir / "trunk-03.safetensors")
        already_in_t3 = set(hdr3.keys())
        dedup = [t for t in all_signs if t[0] not in already_in_t3]
        if dedup:
            write_aligned_safetensors(oqh_signs_path, dedup)
            print(f"  wrote oqh_signs.safetensors ({len(dedup)} tensors, {oqh_signs_path.stat().st_size / 1e3:.1f} KB)", flush=True)

    # 4. Build final clean `model.safetensors.index.json` over only the resident shards
    final_shards = sorted(p.name for p in out_dir.glob("*.safetensors"))
    final_wmap: Dict[str, str] = {}
    total_resident_bytes = 0
    for sname in final_shards:
        _, hdr = parse_safetensors_header(out_dir / sname)
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            final_wmap[k] = sname
            s, e = v["data_offsets"]
            total_resident_bytes += e - s

    idx_out = {"metadata": {"total_size": total_resident_bytes}, "weight_map": final_wmap}
    with open(out_dir / "model.safetensors.index.json", "w", encoding="utf-8") as f:
        json.dump(idx_out, f, indent=2, sort_keys=True)

    # Verify all 36 trunk MoE layers + all 72 oqh_signs are accounted for
    assert len(packed_layers) == 36, f"expected 36 packed layers, got {len(packed_layers)}"
    sign_count = sum(1 for k in final_wmap if k.endswith(".oqh_signs"))
    assert sign_count == 74, f"expected 74 oqh_signs (72 trunk + 2 mtp), got {sign_count}"

    # Remove staging dir now that everything is verified!
    shutil.rmtree(stage_dir, ignore_errors=True)

    packed_total = sum((pack_dir / lay["file"]).stat().st_size for lay in packed_layers.values())
    free_gb = shutil.disk_usage(out_dir).free / (1024 ** 3)
    elapsed = time.time() - t_start
    print(
        f"\n=== DONE in {elapsed/60:.1f} min ===\n"
        f"  Resident trunk + MTP + signs: {total_resident_bytes / 1024**3:.2f} GiB ({len(final_wmap)} tensors)\n"
        f"  Packed NVMe experts (36 L):   {packed_total / 1024**3:.2f} GiB (saved {total_saved / 1024**3:.2f} GiB via dead-W1 pruning)\n"
        f"  Total checkpoint on disk:     {(total_resident_bytes + packed_total) / 1024**3:.2f} GiB\n"
        f"  Free disk remaining:          {free_gb:.1f} GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
