#!/usr/bin/env python3
"""
Download the official Pixtral vision encoder + multimodal projector weights (3.16 GiB, 276 BF16 tensors)
for NemoChonk-Flash-422B from mistralai/NemoChonk-Flash-422B-A24B-Preview using HTTP Range requests,
converting Mistral consolidated tensor names/layouts to HF/MLX sidecar format (`vision.safetensors` +
`vision_config.json`) inside an existing `models/nemochonk-flash-oqh2` checkpoint directory.

Only downloads the 2 contiguous vision byte ranges (~3.39 GB) out of the 18.3 GB shard 13, with <64 MB RAM
and zero external Python dependencies (stdlib only).
"""
from __future__ import annotations

import argparse
import array
import json
import os
import re
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ID = "mistralai/NemoChonk-Flash-422B-A24B-Preview"
REVISION = "5941d164b2d55751022d52304750b9878eafac29"
SHARD = "consolidated-00013-of-00013.safetensors"
CHUNK_SIZE = 1024 * 1024  # 1 MiB
ALIGN = 4096


def hf_url(filename: str) -> str:
    return f"https://huggingface.co/{REPO_ID}/resolve/{REVISION}/{filename}"


def make_headers(byte_range: Optional[Tuple[int, int]] = None, token: Optional[str] = None) -> Dict[str, str]:
    headers = {"User-Agent": "Chatporteur-FlashVision/1.0"}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def check_range(resp, start: int, end_inclusive: int) -> None:
    """A server may ignore `Range` and send the file from its first byte, which would pass every size check."""
    sent = resp.headers.get("Content-Range") or ""
    m = re.match(r"bytes (\d+)-(\d+)/", sent, re.IGNORECASE)
    if resp.status != 206 or not m or int(m[1]) != start or int(m[2]) > end_inclusive:
        raise IOError(f"asked for bytes {start}-{end_inclusive}, got HTTP {resp.status} with Content-Range {sent!r}")


def fetch_bytes(url: str, start: int, end_inclusive: int, token: Optional[str] = None, retries: int = 5) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=make_headers((start, end_inclusive), token))
            with urllib.request.urlopen(req, timeout=60) as resp:
                check_range(resp, start, end_inclusive)
                data = resp.read()
                expected = end_inclusive - start + 1
                if len(data) != expected:
                    raise IOError(f"short range read: got {len(data)}, expected {expected}")
                return data
        except Exception as e:
            if attempt + 1 == retries:
                raise
            wait = min(2 ** attempt, 16)
            print(f"\n  retry {attempt + 1}/{retries} after error: {e} (waiting {wait}s)", file=sys.stderr)
            time.sleep(wait)
    raise AssertionError("unreachable")


def fetch_json(url: str, token: Optional[str] = None) -> dict:
    req = urllib.request.Request(url, headers=make_headers(None, token))
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def map_vision_name(raw_name: str) -> Optional[str]:
    if raw_name == "vision_encoder.patch_conv.weight":
        return "vision_tower.patch_conv.weight"
    if raw_name == "vision_encoder.ln_pre.weight":
        return "vision_tower.ln_pre.weight"
    if raw_name == "pre_mm_projector_norm.weight":
        return "multi_modal_projector.norm.weight"
    if raw_name == "patch_merger.merging_layer.weight":
        return "multi_modal_projector.patch_merger.merging_layer.weight"
    if raw_name == "vision_language_adapter.w_in.weight":
        return "multi_modal_projector.linear_1.weight"
    if raw_name == "vision_language_adapter.w_out.weight":
        return "multi_modal_projector.linear_2.weight"
    prefix = "vision_encoder.transformer.layers."
    if raw_name.startswith(prefix):
        rest = raw_name[len(prefix):]
        for src, dst in (
            (".attention.wq.weight", ".attention.q_proj.weight"),
            (".attention.wk.weight", ".attention.k_proj.weight"),
            (".attention.wv.weight", ".attention.v_proj.weight"),
            (".attention.wo.weight", ".attention.o_proj.weight"),
            (".feed_forward.w1.weight", ".feed_forward.gate_proj.weight"),
            (".feed_forward.w2.weight", ".feed_forward.down_proj.weight"),
            (".feed_forward.w3.weight", ".feed_forward.up_proj.weight"),
        ):
            if rest.endswith(src):
                rest = rest[:-len(src)] + dst
                break
        return "vision_tower.transformer.layers." + rest
    return None


def transpose_patch_conv_nchw_to_nhwc(raw: bytes, shape: List[int]) -> Tuple[bytes, List[int]]:
    """Transpose BF16 [O, C, kH, kW] -> [O, kH, kW, C] (bit-exact uint16 element permutation)."""
    o_dim, c_dim, kh, kw = shape
    src = array.array("H")
    src.frombytes(raw)
    hw = kh * kw
    chw = c_dim * hw
    dst = array.array("H", [0]) * len(src)
    for o in range(o_dim):
        base = o * chw
        for y in range(kh):
            for x in range(kw):
                yx = y * kw + x
                out_base = base + yx * c_dim
                for c in range(c_dim):
                    dst[out_base + c] = src[base + c * hw + yx]
    return dst.tobytes(), [o_dim, kh, kw, c_dim]


def unpermute_rope_qk(raw: bytes, shape: List[int], num_heads: int) -> bytes:
    """Convert Mistral interleaved RoPE Q/K weights [H, head_dim//2, 2, in_dim]
    to HF/MLX split-half RoPE [H, 2, head_dim//2, in_dim] (BF16 = 2 bytes/elem)."""
    out_dim, in_dim = shape
    head_dim = out_dim // num_heads
    half = head_dim // 2
    row_bytes = in_dim * 2
    mv = memoryview(raw)
    out = bytearray(len(raw))
    dst_pos = 0
    for h in range(num_heads):
        h_base = h * head_dim * row_bytes
        for parity in (0, 1):
            for r in range(half):
                src_pos = h_base + (r * 2 + parity) * row_bytes
                out[dst_pos:dst_pos + row_bytes] = mv[src_pos:src_pos + row_bytes]
                dst_pos += row_bytes
    return bytes(out)


class RangeStream:
    """Resumable HTTP Range byte stream over a contiguous byte interval [abs_start, abs_end)."""

    def __init__(self, url: str, abs_start: int, abs_end: int, token: Optional[str] = None):
        self.url = url
        self.abs_start = abs_start
        self.abs_end = abs_end
        self.pos = abs_start
        self.token = token
        self.resp = None

    def _open(self) -> None:
        self.close()
        req = urllib.request.Request(
            self.url,
            headers=make_headers((self.pos, self.abs_end - 1), self.token),
        )
        self.resp = urllib.request.urlopen(req, timeout=60)
        check_range(self.resp, self.pos, self.abs_end - 1)

    def read_exact(self, n: int, progress_cb=None) -> bytes:
        buf = bytearray()
        retries = 0
        while len(buf) < n:
            try:
                if self.resp is None:
                    self._open()
                need = min(CHUNK_SIZE, n - len(buf))
                chunk = self.resp.read(need)
                if not chunk:
                    raise IOError(f"unexpected EOF at byte {self.pos}/{self.abs_end}")
                buf += chunk
                self.pos += len(chunk)
                retries = 0
                if progress_cb:
                    progress_cb(len(chunk))
            except Exception as e:
                self.close()
                retries += 1
                if retries > 8:
                    raise
                wait = min(2 ** (retries - 1), 20)
                print(f"\n  stream retry {retries}/8 at offset {self.pos:,}: {e} (waiting {wait}s)", file=sys.stderr)
                time.sleep(wait)
        return bytes(buf)

    def stream_to_file(self, dst_file, n: int, progress_cb=None) -> None:
        rem = n
        retries = 0
        while rem > 0:
            try:
                if self.resp is None:
                    self._open()
                chunk = self.resp.read(min(CHUNK_SIZE, rem))
                if not chunk:
                    raise IOError(f"unexpected EOF at byte {self.pos}/{self.abs_end}")
                dst_file.write(chunk)
                self.pos += len(chunk)
                rem -= len(chunk)
                retries = 0
                if progress_cb:
                    progress_cb(len(chunk))
            except Exception as e:
                self.close()
                retries += 1
                if retries > 8:
                    raise
                wait = min(2 ** (retries - 1), 20)
                print(f"\n  stream retry {retries}/8 at offset {self.pos:,}: {e} (waiting {wait}s)", file=sys.stderr)
                time.sleep(wait)

    def close(self) -> None:
        if self.resp is not None:
            try:
                self.resp.close()
            except Exception:
                pass
            self.resp = None


def verify_existing(out_dir: Path) -> bool:
    st_path = out_dir / "vision.safetensors"
    cfg_path = out_dir / "vision_config.json"
    if not st_path.exists() or not cfg_path.exists():
        return False
    try:
        with open(st_path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}
        if len(tensors) != 276:
            return False
        max_end = max(v["data_offsets"][1] for v in tensors.values())
        return st_path.stat().st_size == 8 + hlen + max_end
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description="Download official Flash 422B Pixtral vision weights (3.16 GiB).")
    ap.add_argument("--out", default="models/nemochonk-flash-oqh2", help="Flash checkpoint directory")
    ap.add_argument("--force", action="store_true", help="Re-download even if vision.safetensors is already valid")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"), help="Optional Hugging Face token")
    args = ap.parse_args()

    out_dir = Path(args.out)
    if not out_dir.is_dir():
        print(f"error: checkpoint directory does not exist: {out_dir}", file=sys.stderr)
        return 1

    if not args.force and verify_existing(out_dir):
        print(f"Flash vision weights already installed and verified in {out_dir}/vision.safetensors")
        return 0

    print(f"Fetching params.json and shard header from {REPO_ID}@{REVISION[:12]}...")
    params = fetch_json(hf_url("params.json"), token=args.token)
    ve = params["vision_encoder"]
    num_heads = int(ve["num_attention_heads"])

    shard_url = hf_url(SHARD)
    hlen = struct.unpack("<Q", fetch_bytes(shard_url, 0, 7, token=args.token))[0]
    remote_hdr = json.loads(fetch_bytes(shard_url, 8, 8 + hlen - 1, token=args.token).decode("utf-8"))
    remote_data_start = 8 + hlen

    # Collect all 276 vision tensors sorted by remote offset
    items = []
    for raw_name, info in remote_hdr.items():
        if raw_name == "__metadata__":
            continue
        mapped = map_vision_name(raw_name)
        if mapped is None:
            continue
        s, e = info["data_offsets"]
        items.append((s, e, raw_name, mapped, info["dtype"], list(info["shape"])))

    if len(items) != 276:
        print(f"error: expected 276 vision tensors, found {len(items)}", file=sys.stderr)
        return 1

    items.sort(key=lambda it: it[0])

    # Group into contiguous spans for zero-waste HTTP Range streaming
    spans: List[List[tuple]] = []
    for it in items:
        if spans and spans[-1][-1][1] == it[0]:
            spans[-1].append(it)
        else:
            spans.append([it])

    total_bytes = sum(it[1] - it[0] for it in items)
    print(f"Found {len(items)} BF16 vision tensors in {len(spans)} contiguous ranges ({total_bytes / (1024**3):.3f} GiB):")
    for idx, sp in enumerate(spans, 1):
        sp_bytes = sp[-1][1] - sp[0][0]
        print(f"  span {idx}: {len(sp)} tensors, {sp_bytes / 1e6:.2f} MB")

    # Build output safetensors header (padded to 4096-byte alignment)
    out_hdr: Dict[str, object] = {
        "__metadata__": {
            "source_repo": REPO_ID,
            "source_revision": REVISION,
            "source_shard": SHARD,
            "format": "hf_mlx_pixtral_vision",
        }
    }
    off = 0
    for s, e, raw_name, mapped, dt, sh in items:
        nbytes = e - s
        out_shape = [sh[0], sh[2], sh[3], sh[1]] if raw_name == "vision_encoder.patch_conv.weight" else sh
        out_hdr[mapped] = {"dtype": dt, "shape": out_shape, "data_offsets": [off, off + nbytes]}
        off += nbytes

    hdr_bytes = json.dumps(out_hdr, separators=(",", ":")).encode("utf-8")
    rem = (8 + len(hdr_bytes)) % ALIGN
    if rem != 0:
        hdr_bytes += b" " * (ALIGN - rem)

    tmp_path = out_dir / "vision.safetensors.tmp"
    final_path = out_dir / "vision.safetensors"

    t0 = time.monotonic()
    done_bytes = 0
    last_print = 0.0

    def on_progress(delta: int) -> None:
        nonlocal done_bytes, last_print
        done_bytes += delta
        now = time.monotonic()
        if now - last_print >= 0.5 or done_bytes == total_bytes:
            last_print = now
            dt_s = max(now - t0, 1e-3)
            mbps = done_bytes / (1024 * 1024) / dt_s
            pct = 100.0 * done_bytes / total_bytes
            eta = (total_bytes - done_bytes) / max(done_bytes / dt_s, 1.0)
            sys.stdout.write(
                f"\r  {done_bytes / (1024**3):.2f} / {total_bytes / (1024**3):.2f} GiB "
                f"({pct:5.1f}%) · {mbps:5.1f} MiB/s · ETA {eta:4.0f}s   "
            )
            sys.stdout.flush()

    with open(tmp_path, "wb") as dst:
        dst.write(struct.pack("<Q", len(hdr_bytes)))
        dst.write(hdr_bytes)
        for sp in spans:
            span_start = remote_data_start + sp[0][0]
            span_end = remote_data_start + sp[-1][1]
            stream = RangeStream(shard_url, span_start, span_end, token=args.token)
            try:
                for s, e, raw_name, mapped, dt, sh in sp:
                    nbytes = e - s
                    if raw_name == "vision_encoder.patch_conv.weight":
                        raw = stream.read_exact(nbytes, on_progress)
                        conv, _ = transpose_patch_conv_nchw_to_nhwc(raw, sh)
                        dst.write(conv)
                    elif raw_name.endswith((".attention.wq.weight", ".attention.wk.weight")):
                        raw = stream.read_exact(nbytes, on_progress)
                        dst.write(unpermute_rope_qk(raw, sh, num_heads))
                    else:
                        stream.stream_to_file(dst, nbytes, on_progress)
            finally:
                stream.close()
        dst.flush()
        os.fsync(dst.fileno())

    print()
    os.replace(tmp_path, final_path)

    # Write sidecar vision_config.json matching MistralModelConfig schema
    vision_cfg = {
        "vision_config": {
            "hidden_size": int(ve["hidden_size"]),
            "intermediate_size": int(ve["intermediate_size"]),
            "num_hidden_layers": int(ve["num_hidden_layers"]),
            "num_attention_heads": int(ve["num_attention_heads"]),
            "head_dim": int(ve["hidden_size"]) // int(ve["num_attention_heads"]),
            "num_channels": int(ve.get("num_channels", 3)),
            "image_size": int(ve.get("image_size", 1540)),
            "patch_size": int(ve.get("patch_size", 14)),
            "rope_theta": float(ve.get("rope_theta", 10000.0)),
            "hidden_act": "silu",
        },
        "spatial_merge_size": int(ve.get("spatial_merge_size", 2)),
        "image_token_index": int(ve.get("image_token_id", 10)),
        "image_break_token_id": int(ve.get("image_break_token_id", 12)),
        "image_end_token_id": int(ve.get("image_end_token_id", 13)),
        "projector_gelu_tanh_approximate": bool(ve.get("projector_gelu_tanh_approximate", True)),
        "add_pre_mm_projector_layer_norm": bool(ve.get("add_pre_mm_projector_layer_norm", True)),
        "adapter_bias": bool(ve.get("adapter_bias", False)),
        "source": {
            "repo": REPO_ID,
            "revision": REVISION,
            "shard": SHARD,
        },
    }
    cfg_tmp = out_dir / "vision_config.json.tmp"
    cfg_tmp.write_text(json.dumps(vision_cfg, indent=2) + "\n", encoding="utf-8")
    os.replace(cfg_tmp, out_dir / "vision_config.json")

    if not verify_existing(out_dir):
        print("error: post-write verification failed!", file=sys.stderr)
        return 1

    elapsed = time.monotonic() - t0
    print(f"Installed Flash vision weights in {elapsed:.1f}s -> {final_path} ({final_path.stat().st_size / (1024**3):.3f} GiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
