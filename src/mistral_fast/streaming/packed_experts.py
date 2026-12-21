"""TurboFieldfare-style ``packed_experts/`` format: one page-aligned record per routed expert.

Layout::

    packed_experts/
      manifest.json
      layer_03.bin   # expert e lives at [e * record_bytes, e * record_bytes + payload_bytes)
      layer_04.bin
      ...

Every record concatenates ``w1.weight, w1.scales, [w1.biases], w2.weight, w2.scales, [w2.biases]``
for ONE expert, padded to a 4096-byte multiple, so a cold expert costs exactly one ``preadv``
syscall that scatters the payload straight into the GPU slab tensors.

Supports ``affine`` (2/4/8-bit, with ``biases``) and ``mxfp4`` (4-bit, no ``biases``) experts.

Two producers:
  * :func:`pack_model_experts` — local safetensors shards -> ``packed_experts/`` (bounded RAM,
    optional ``layers=[...]`` subset).
  * :func:`plan_remote_hf_repack` / :func:`repack_remote_hf_experts` — HTTP byte-range repacker that
    reads the safetensors index + headers with ``Range`` requests and writes ``packed_experts/``
    (+ an optional dense-only safetensors file) with <= 4 MiB scratch RAM and no 2x disk.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import struct
from typing import Any
import urllib.request

PAGE_SIZE = 4096
MANIFEST_NAME = "manifest.json"
FORMAT_NAME = "mfpack"
FORMAT_VERSION = 1
DEFAULT_SCRATCH_BYTES = 4 * 1024 * 1024

_DTYPE_BYTES = {
    "U8": 1,
    "I8": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}
_DTYPE_NAMES = {
    "U8": "uint8",
    "I8": "int8",
    "U16": "uint16",
    "I16": "int16",
    "F16": "float16",
    "BF16": "bfloat16",
    "U32": "uint32",
    "I32": "int32",
    "F32": "float32",
    "U64": "uint64",
    "I64": "int64",
    "F64": "float64",
}
_SWITCH_RE = re.compile(
    r"^(?:language_model\.)?model\.layers\.(\d+)\.mlp\.switch_mlp\.(w1|w2)\.(weight|scales|biases)$"
)
_SEGMENT_ORDER = (
    "w1.weight",
    "w1.scales",
    "w1.biases",
    "w2.weight",
    "w2.scales",
    "w2.biases",
)
_VISION_PREFIXES = ("vision_tower.", "multi_modal_projector.")


def _round_up(n: int, a: int = PAGE_SIZE) -> int:
    return (n + a - 1) // a * a


# ---------------------------------------------------------------------------
# Manifest data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PackedSegment:
    """One tensor slice inside an expert record."""

    name: str  # e.g. "w1.weight"
    dtype: str  # numpy-style name: uint32 / bfloat16 / uint8 / float16
    shape: tuple[int, ...]  # per-expert shape (without leading expert dim)
    offset: int  # byte offset inside the record
    nbytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "offset": self.offset,
            "nbytes": self.nbytes,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> PackedSegment:
        return PackedSegment(
            name=str(d["name"]),
            dtype=str(d["dtype"]),
            shape=tuple(int(x) for x in d["shape"]),
            offset=int(d["offset"]),
            nbytes=int(d["nbytes"]),
        )


@dataclass(frozen=True)
class PackedLayer:
    layer_idx: int
    file: str
    num_experts: int
    record_bytes: int
    payload_bytes: int
    mode: str
    bits: int
    group_size: int
    input_dims: int
    hidden_dims: int
    segments: tuple[PackedSegment, ...]

    @property
    def has_biases(self) -> bool:
        return any(s.name.endswith(".biases") for s in self.segments)

    def segment(self, name: str) -> PackedSegment:
        for s in self.segments:
            if s.name == name:
                return s
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "file": self.file,
            "num_experts": self.num_experts,
            "record_bytes": self.record_bytes,
            "payload_bytes": self.payload_bytes,
            "mode": self.mode,
            "bits": self.bits,
            "group_size": self.group_size,
            "input_dims": self.input_dims,
            "hidden_dims": self.hidden_dims,
            "segments": [s.to_dict() for s in self.segments],
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> PackedLayer:
        return PackedLayer(
            layer_idx=int(d["layer_idx"]),
            file=str(d["file"]),
            num_experts=int(d["num_experts"]),
            record_bytes=int(d["record_bytes"]),
            payload_bytes=int(d["payload_bytes"]),
            mode=str(d["mode"]),
            bits=int(d["bits"]),
            group_size=int(d["group_size"]),
            input_dims=int(d["input_dims"]),
            hidden_dims=int(d["hidden_dims"]),
            segments=tuple(PackedSegment.from_dict(s) for s in d["segments"]),
        )


@dataclass
class PackedManifest:
    layers: dict[int, PackedLayer]
    source: str = ""
    page_size: int = PAGE_SIZE
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def record_bytes(self) -> int:
        return max((ly.record_bytes for ly in self.layers.values()), default=0)

    @property
    def total_bytes(self) -> int:
        return sum(ly.record_bytes * ly.num_experts for ly in self.layers.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": FORMAT_NAME,
            "version": FORMAT_VERSION,
            "page_size": self.page_size,
            "source": self.source,
            "layers": {str(k): v.to_dict() for k, v in sorted(self.layers.items())},
            **({"extra": self.extra} if self.extra else {}),
        }

    def save(self, out_dir: str | Path) -> Path:
        p = Path(out_dir) / MANIFEST_NAME
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(p)
        return p


def load_manifest(packed_dir: str | Path) -> PackedManifest:
    p = Path(packed_dir) / MANIFEST_NAME
    raw = json.loads(p.read_text(encoding="utf-8"))
    if raw.get("format") != FORMAT_NAME:
        raise ValueError(f"{p} is not an {FORMAT_NAME} manifest")
    if int(raw.get("version", 0)) != FORMAT_VERSION:
        raise ValueError(f"Unsupported {FORMAT_NAME} version {raw.get('version')}")
    layers = {int(k): PackedLayer.from_dict(v) for k, v in raw["layers"].items()}
    return PackedManifest(
        layers=layers,
        source=str(raw.get("source", "")),
        page_size=int(raw.get("page_size", PAGE_SIZE)),
        extra=dict(raw.get("extra", {})),
    )


# ---------------------------------------------------------------------------
# safetensors header helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TensorLocation:
    """Absolute byte location of one full tensor inside a safetensors shard."""

    file: str
    dtype: str  # safetensors dtype code (U32 / BF16 / U8 ...)
    shape: tuple[int, ...]
    start: int  # absolute file offset of tensor data
    nbytes: int


def parse_safetensors_header(raw_header: bytes, header_len: int) -> dict[str, dict[str, Any]]:
    hdr = json.loads(raw_header.decode("utf-8"))
    hdr.pop("__metadata__", None)
    base = 8 + header_len
    out: dict[str, dict[str, Any]] = {}
    for k, v in hdr.items():
        s, e = v["data_offsets"]
        out[k] = {"dtype": v["dtype"], "shape": tuple(v["shape"]), "start": base + int(s), "nbytes": int(e) - int(s)}
    return out


def read_local_safetensors_header(path: str | Path) -> dict[str, dict[str, Any]]:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return parse_safetensors_header(f.read(n), n)


def _quant_for(quant: dict[str, Any] | None, layer_idx: int, proj: str) -> dict[str, Any]:
    quant = quant or {}
    for prefix in ("language_model.model", "model"):
        spec = quant.get(f"{prefix}.layers.{layer_idx}.mlp.switch_mlp.{proj}")
        if isinstance(spec, dict):
            return spec
    return {k: quant[k] for k in ("group_size", "bits", "mode") if k in quant}


def _build_layer_layout(
    layer_idx: int,
    tensors: dict[str, TensorLocation],
    quant: dict[str, Any] | None,
) -> PackedLayer:
    """Derive the per-expert record layout for one MoE layer from its full-tensor locations."""
    missing = [n for n in ("w1.weight", "w1.scales", "w2.weight", "w2.scales") if n not in tensors]
    if missing:
        raise ValueError(f"layer {layer_idx}: missing switch_mlp tensors {missing}")
    num_experts = int(tensors["w1.weight"].shape[0])
    q1 = _quant_for(quant, layer_idx, "w1")
    q2 = _quant_for(quant, layer_idx, "w2")
    has_bias = "w1.biases" in tensors
    mode = str(q1.get("mode", "affine" if has_bias else "mxfp4"))
    if mode == "mxfp4" and has_bias:
        raise ValueError(f"layer {layer_idx}: mxfp4 experts must not have biases")
    if mode == "affine" and not has_bias:
        raise ValueError(f"layer {layer_idx}: affine experts require biases")
    group_size = int(q1.get("group_size", 32 if mode == "mxfp4" else 64))
    w1 = tensors["w1.weight"]
    hidden_dims = int(w1.shape[1])
    input_dims = int(tensors["w1.scales"].shape[2]) * group_size
    bits = int(q1.get("bits", (int(w1.shape[2]) * 32) // input_dims))
    if (int(w1.shape[2]) * 32) // input_dims != bits:
        raise ValueError(f"layer {layer_idx}: w1 packing {w1.shape} inconsistent with {bits}-bit")
    if q2 and (q2.get("mode", mode) != mode or int(q2.get("bits", bits)) != bits):
        raise ValueError(f"layer {layer_idx}: w1/w2 quantization mismatch ({q1} vs {q2})")

    segments: list[PackedSegment] = []
    off = 0
    for name in _SEGMENT_ORDER:
        loc = tensors.get(name)
        if loc is None:
            continue
        if int(loc.shape[0]) != num_experts:
            raise ValueError(f"layer {layer_idx}: {name} has {loc.shape[0]} experts, expected {num_experts}")
        if loc.nbytes % num_experts:
            raise ValueError(f"layer {layer_idx}: {name} not evenly split across experts")
        per = loc.nbytes // num_experts
        segments.append(
            PackedSegment(
                name=name,
                dtype=_DTYPE_NAMES[loc.dtype],
                shape=tuple(int(x) for x in loc.shape[1:]),
                offset=off,
                nbytes=per,
            )
        )
        off += per
    return PackedLayer(
        layer_idx=layer_idx,
        file=f"layer_{layer_idx:02d}.bin",
        num_experts=num_experts,
        record_bytes=_round_up(off),
        payload_bytes=off,
        mode=mode,
        bits=bits,
        group_size=group_size,
        input_dims=input_dims,
        hidden_dims=hidden_dims,
        segments=tuple(segments),
    )


def collect_switch_tensors(
    headers: dict[str, dict[str, dict[str, Any]]],
) -> dict[int, dict[str, TensorLocation]]:
    """Group ``switch_mlp`` tensors of main decoder layers (MTP excluded) by layer index."""
    out: dict[int, dict[str, TensorLocation]] = {}
    for fname, hdr in headers.items():
        for key, meta in hdr.items():
            m = _SWITCH_RE.match(key)
            if m is None:
                continue
            li = int(m.group(1))
            out.setdefault(li, {})[f"{m.group(2)}.{m.group(3)}"] = TensorLocation(
                file=fname,
                dtype=str(meta["dtype"]),
                shape=tuple(meta["shape"]),
                start=int(meta["start"]),
                nbytes=int(meta["nbytes"]),
            )
    return out


# ---------------------------------------------------------------------------
# Core bounded-memory packer (shared by local + remote producers)
# ---------------------------------------------------------------------------

ReadFn = Callable[[str, int, int], bytes]


def _pack_layer(
    read: ReadFn,
    layout: PackedLayer,
    tensors: dict[str, TensorLocation],
    out_path: Path,
    *,
    scratch_bytes: int,
) -> int:
    """Stream each tensor in <= ``scratch_bytes`` chunks and scatter its per-expert slices into records."""
    total = layout.record_bytes * layout.num_experts
    tmp = out_path.with_suffix(".bin.tmp")
    fd = os.open(str(tmp), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    written = 0
    try:
        os.ftruncate(fd, total)  # zero padding between records (sparse until written)
        for seg in layout.segments:
            loc = tensors[seg.name]
            per = seg.nbytes
            pos = 0  # byte offset inside the full tensor
            while pos < loc.nbytes:
                if per <= scratch_bytes:
                    n_exp = max(1, scratch_bytes // per)
                    n = min(n_exp * per, loc.nbytes - pos)
                else:
                    # tensor slice of a single expert larger than scratch: split inside the expert
                    within = pos % per
                    n = min(scratch_bytes, per - within)
                buf = read(loc.file, loc.start + pos, n)
                if len(buf) != n:
                    raise OSError(f"short read from {loc.file} @ {loc.start + pos} ({len(buf)} != {n})")
                mv = memoryview(buf)
                cur = 0
                while cur < n:
                    e, within = divmod(pos + cur, per)
                    take = min(per - within, n - cur)
                    os.pwrite(fd, mv[cur : cur + take], e * layout.record_bytes + seg.offset + within)
                    cur += take
                    written += take
                pos += n
        os.fsync(fd)
    finally:
        os.close(fd)
    tmp.replace(out_path)
    return written


def _local_reader() -> tuple[ReadFn, Callable[[], None]]:
    fds: dict[str, int] = {}

    def read(fname: str, off: int, n: int) -> bytes:
        fd = fds.get(fname)
        if fd is None:
            fd = os.open(fname, os.O_RDONLY)
            fds[fname] = fd
        out = bytearray()
        while len(out) < n:
            chunk = os.pread(fd, n - len(out), off + len(out))
            if not chunk:
                break
            out += chunk
        return bytes(out)

    def close() -> None:
        for fd in fds.values():
            os.close(fd)
        fds.clear()

    return read, close


def _read_quantization(model_dir: Path) -> dict[str, Any] | None:
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        return None
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    return raw.get("quantization") or raw.get("quantization_config")


def pack_model_experts(
    model_dir: str | Path,
    out_dir: str | Path,
    layers: Iterable[int] | None = None,
    *,
    scratch_bytes: int = DEFAULT_SCRATCH_BYTES,
    progress: Callable[[int, int, int], None] | None = None,
) -> PackedManifest:
    """Pack local safetensors MoE expert tensors into ``out_dir/layer_XX.bin`` + ``manifest.json``.

    ``layers`` optionally restricts packing to a subset of decoder layer indices (e.g. ``[3, 4]``)
    for fast single-layer benchmarking without ~26-45 GiB of extra disk.
    """
    model_dir = Path(model_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards in {model_dir}")
    headers = {str(s): read_local_safetensors_header(s) for s in shards}
    by_layer = collect_switch_tensors(headers)
    if not by_layer:
        raise ValueError(f"No switch_mlp expert tensors found in {model_dir}")
    wanted = sorted(by_layer) if layers is None else sorted(int(x) for x in layers)
    unknown = [li for li in wanted if li not in by_layer]
    if unknown:
        raise ValueError(f"Layers {unknown} have no switch_mlp tensors (available: {sorted(by_layer)})")
    quant = _read_quantization(model_dir)

    manifest_layers: dict[int, PackedLayer] = {}
    existing = out / MANIFEST_NAME
    if existing.exists():
        try:
            manifest_layers.update(load_manifest(out).layers)
        except (ValueError, KeyError, json.JSONDecodeError):
            manifest_layers = {}
    read, close = _local_reader()
    try:
        for i, li in enumerate(wanted):
            layout = _build_layer_layout(li, by_layer[li], quant)
            _pack_layer(read, layout, by_layer[li], out / layout.file, scratch_bytes=scratch_bytes)
            manifest_layers[li] = layout
            if progress is not None:
                progress(i + 1, len(wanted), li)
    finally:
        close()
    manifest = PackedManifest(layers=manifest_layers, source=str(model_dir.resolve()))
    manifest.save(out)
    return manifest


# ---------------------------------------------------------------------------
# Remote HuggingFace HTTP byte-range repacker
# ---------------------------------------------------------------------------

_SMALL_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "generation_config.json",
    "params.json",
)


class RangeClient:
    """Minimal HTTP ``Range`` client (urllib; follows HF ``resolve`` redirects)."""

    def __init__(
        self,
        base_url: str,
        *,
        token: str | None = None,
        timeout: float = 60.0,
        retries: int = 3,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.retries = retries
        self.requests = 0
        self.bytes_fetched = 0

    def _url(self, fname: str) -> str:
        return f"{self.base_url}/{fname}"

    def _open(self, fname: str, headers: dict[str, str]) -> Any:
        req = urllib.request.Request(self._url(fname), headers=headers)
        if self.token:
            req.add_header("Authorization", f"Bearer {self.token}")
        req.add_header("User-Agent", "mistral-fast-repacker/1")
        return urllib.request.urlopen(req, timeout=self.timeout)

    def get(self, fname: str) -> bytes:
        last: Exception | None = None
        for _ in range(self.retries):
            try:
                with self._open(fname, {}) as r:
                    data = r.read()
                self.requests += 1
                self.bytes_fetched += len(data)
                return data
            except OSError as exc:  # URLError / HTTPError / timeouts
                last = exc
        assert last is not None
        raise last

    def get_range(self, fname: str, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        last: Exception | None = None
        for _ in range(self.retries):
            try:
                with self._open(fname, {"Range": f"bytes={offset}-{offset + length - 1}"}) as r:
                    status = getattr(r, "status", 206)
                    data = r.read()
                if status == 200 and len(data) != length:
                    # server ignored Range: refuse instead of buffering whole shards in RAM
                    raise OSError(f"server ignored Range header for {fname}")
                self.requests += 1
                self.bytes_fetched += len(data)
                return data
            except OSError as exc:
                last = exc
        assert last is not None
        raise last


@dataclass
class RemoteRepackPlan:
    repo_id: str
    base_url: str
    config: dict[str, Any]
    weight_map: dict[str, str]
    headers: dict[str, dict[str, dict[str, Any]]]
    layers: dict[int, PackedLayer]
    tensors: dict[int, dict[str, TensorLocation]]
    dense_tensors: dict[str, TensorLocation]
    scratch_bytes: int

    @property
    def expert_bytes(self) -> int:
        return sum(ly.record_bytes * ly.num_experts for ly in self.layers.values())

    @property
    def dense_bytes(self) -> int:
        return sum(t.nbytes for t in self.dense_tensors.values())

    def summary(self) -> dict[str, Any]:
        first = next(iter(self.layers.values()), None)
        return {
            "repo_id": self.repo_id,
            "moe_layers": len(self.layers),
            "num_experts": first.num_experts if first else 0,
            "expert_mode": first.mode if first else None,
            "expert_bits": first.bits if first else None,
            "record_bytes": first.record_bytes if first else 0,
            "expert_gib": round(self.expert_bytes / 2**30, 3),
            "dense_text_gib": round(self.dense_bytes / 2**30, 3),
            "scratch_bytes": self.scratch_bytes,
            "shards": sorted(self.headers),
        }


def hf_resolve_url(repo_id: str, revision: str = "main", endpoint: str = "https://huggingface.co") -> str:
    return f"{endpoint.rstrip('/')}/{repo_id}/resolve/{revision}"


def plan_remote_hf_repack(
    repo_id: str,
    *,
    revision: str = "main",
    endpoint: str = "https://huggingface.co",
    base_url: str | None = None,
    token: str | None = None,
    layers: Iterable[int] | None = None,
    scratch_bytes: int = DEFAULT_SCRATCH_BYTES,
    client: RangeClient | None = None,
) -> RemoteRepackPlan:
    """Fetch index + every shard header via ``Range`` requests and derive the packed layout.

    No tensor data is downloaded: each shard costs two small range requests (8-byte length
    prefix + JSON header).
    """
    url = base_url or hf_resolve_url(repo_id, revision, endpoint)
    cli = client or RangeClient(url, token=token or os.environ.get("HF_TOKEN"))
    config = json.loads(cli.get("config.json"))
    try:
        index = json.loads(cli.get("model.safetensors.index.json"))
        weight_map: dict[str, str] = dict(index["weight_map"])
        shard_names = sorted(set(weight_map.values()))
    except OSError:
        weight_map = {}
        shard_names = ["model.safetensors"]
    headers: dict[str, dict[str, dict[str, Any]]] = {}
    for shard in shard_names:
        (n,) = struct.unpack("<Q", cli.get_range(shard, 0, 8))
        if n > 256 * 1024 * 1024:
            raise ValueError(f"{shard}: implausible safetensors header length {n}")
        headers[shard] = parse_safetensors_header(cli.get_range(shard, 8, n), n)
    by_layer = collect_switch_tensors(headers)
    wanted = sorted(by_layer) if layers is None else sorted(int(x) for x in layers)
    quant = config.get("quantization") or config.get("quantization_config")
    plan_layers = {li: _build_layer_layout(li, by_layer[li], quant) for li in wanted}
    dense: dict[str, TensorLocation] = {}
    for shard, hdr in headers.items():
        for key, meta in hdr.items():
            nk = key[len("language_model.") :] if key.startswith("language_model.") else key
            if key.startswith(_VISION_PREFIXES) or nk.startswith(_VISION_PREFIXES):
                continue
            if _SWITCH_RE.match(key):
                continue
            dense[key] = TensorLocation(
                file=shard,
                dtype=str(meta["dtype"]),
                shape=tuple(meta["shape"]),
                start=int(meta["start"]),
                nbytes=int(meta["nbytes"]),
            )
    return RemoteRepackPlan(
        repo_id=repo_id,
        base_url=url,
        config=config,
        weight_map=weight_map,
        headers=headers,
        layers=plan_layers,
        tensors={li: by_layer[li] for li in wanted},
        dense_tensors=dense,
        scratch_bytes=int(scratch_bytes),
    )


def _write_dense_safetensors(
    read: ReadFn, tensors: dict[str, TensorLocation], out_path: Path, *, scratch_bytes: int
) -> int:
    """Stream non-expert text tensors into one safetensors file (header precomputed, bounded RAM)."""
    names = sorted(tensors)
    hdr: dict[str, Any] = {"__metadata__": {"format": "mlx"}}
    off = 0
    for k in names:
        t = tensors[k]
        hdr[k] = {"dtype": t.dtype, "shape": list(t.shape), "data_offsets": [off, off + t.nbytes]}
        off += t.nbytes
    raw = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    raw += b" " * ((8 - len(raw) % 8) % 8)
    tmp = out_path.with_suffix(".safetensors.tmp")
    written = 0
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for k in names:
            t = tensors[k]
            pos = 0
            while pos < t.nbytes:
                n = min(scratch_bytes, t.nbytes - pos)
                buf = read(t.file, t.start + pos, n)
                if len(buf) != n:
                    raise OSError(f"short read for {k}")
                f.write(buf)
                pos += n
                written += n
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(out_path)
    return written


def repack_remote_hf_experts(
    plan_or_repo: RemoteRepackPlan | str,
    out_dir: str | Path,
    *,
    include_dense: bool = False,
    revision: str = "main",
    endpoint: str = "https://huggingface.co",
    base_url: str | None = None,
    token: str | None = None,
    layers: Iterable[int] | None = None,
    scratch_bytes: int = DEFAULT_SCRATCH_BYTES,
    client: RangeClient | None = None,
    progress: Callable[[int, int, int], None] | None = None,
) -> PackedManifest:
    """Download remote MoE experts straight into ``out_dir/packed_experts/layer_XX.bin``.

    Each HTTP Range request fetches <= ``scratch_bytes`` (default 4 MiB) of one tensor and is
    scattered into the per-expert records with ``pwrite``, so peak RAM stays ~4 MiB and the
    original shards never touch disk. With ``include_dense=True`` the remaining non-vision text
    tensors are streamed into ``out_dir/model-dense.safetensors`` alongside ``config.json`` and
    tokenizer files, producing a directory ``load_model(out_dir, packed_experts_dir=...)`` can run.
    """
    if isinstance(plan_or_repo, RemoteRepackPlan):
        plan = plan_or_repo
    else:
        plan = plan_remote_hf_repack(
            plan_or_repo,
            revision=revision,
            endpoint=endpoint,
            base_url=base_url,
            token=token,
            layers=layers,
            scratch_bytes=scratch_bytes,
            client=client,
        )
    cli = client or RangeClient(plan.base_url, token=token or os.environ.get("HF_TOKEN"))
    out_root = Path(out_dir)
    packed = out_root / "packed_experts"
    packed.mkdir(parents=True, exist_ok=True)

    def read(fname: str, off: int, n: int) -> bytes:
        return cli.get_range(fname, off, n)

    done: dict[int, PackedLayer] = {}
    for i, (li, layout) in enumerate(sorted(plan.layers.items())):
        _pack_layer(read, layout, plan.tensors[li], packed / layout.file, scratch_bytes=plan.scratch_bytes)
        done[li] = layout
        PackedManifest(layers=dict(done), source=f"hf://{plan.repo_id}").save(packed)
        if progress is not None:
            progress(i + 1, len(plan.layers), li)
    manifest = PackedManifest(layers=done, source=f"hf://{plan.repo_id}")
    manifest.save(packed)

    if include_dense:
        _write_dense_safetensors(
            read, plan.dense_tensors, out_root / "model-dense.safetensors", scratch_bytes=plan.scratch_bytes
        )
        for name in _SMALL_FILES:
            try:
                data = cli.get(name)
            except OSError:
                continue
            (out_root / name).write_bytes(data)
    return manifest
