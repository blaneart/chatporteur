"""ctypes bindings for the auto-compiled C11 ``mistral_stream.c`` NVMe streaming runtime.

Exposes ``F_RDADVISE`` read-ahead hints, a persistent-pthread-pool parallel ``pread`` /
``preadv`` batch reader, and the Colibri LFRU tiering tracker. Every entry point has a
pure-Python fallback (``os.pread`` + a Python LFRU) when no C compiler is available.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import threading

import numpy as np

_LIB: ctypes.CDLL | None = None
_LIB_TRIED = False
_LIB_LOCK = threading.Lock()

_I64P = ctypes.POINTER(ctypes.c_int64)
_I32P = ctypes.POINTER(ctypes.c_int32)
_U64P = ctypes.POINTER(ctypes.c_uint64)


def _source_path() -> Path:
    return Path(__file__).resolve().parent.parent / "csrc" / "mistral_stream.c"


def _compile() -> Path | None:
    src = _source_path()
    if not src.exists():
        return None
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    cache_dir = Path.home() / ".cache" / "chatporteur" / "native"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    out = cache_dir / f"libmistral_stream_{digest}{ext}"
    if out.exists():
        return out
    tmp = cache_dir / f"libmistral_stream_{digest}.{os.getpid()}.tmp{ext}"
    cmd = ["cc", "-O3", "-std=c11", "-shared", "-fPIC", "-pthread", str(src), "-o", str(tmp)]
    if sys.platform == "darwin":
        cmd.append("-Wl,-install_name,@rpath/libmistral_stream.dylib")
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError:
        return None
    if res.returncode != 0:
        return None
    tmp.replace(out)
    return out


def _bind(lib: ctypes.CDLL) -> None:
    c = ctypes
    lib.mf_stream_open.argtypes = [c.c_char_p, c.c_int]
    lib.mf_stream_open.restype = c.c_int
    lib.mf_stream_close.argtypes = [c.c_int]
    lib.mf_stream_close.restype = c.c_int
    lib.mf_stream_rdadvise.argtypes = [c.c_int, _I64P, _I64P, c.c_int]
    lib.mf_stream_rdadvise.restype = c.c_int
    lib.mf_stream_pread_batch.argtypes = [c.c_int, _I64P, _I64P, c.c_void_p, c.c_int, c.c_int]
    lib.mf_stream_pread_batch.restype = c.c_int64
    lib.mf_stream_preadv_batch.argtypes = [c.c_int, _I64P, c.c_void_p, _I64P, c.c_int, c.c_int, c.c_int]
    lib.mf_stream_preadv_batch.restype = c.c_int64
    lib.mf_lfru_score.argtypes = [c.c_uint32, c.c_uint32, c.c_uint32]
    lib.mf_lfru_score.restype = c.c_uint64
    lib.mf_lfru_should_promote.argtypes = [c.c_uint64, c.c_uint64]
    lib.mf_lfru_should_promote.restype = c.c_int
    lib.mf_lfru_create.argtypes = [c.c_int32, c.c_int32, c.c_uint32]
    lib.mf_lfru_create.restype = c.c_void_p
    lib.mf_lfru_destroy.argtypes = [c.c_void_p]
    lib.mf_lfru_destroy.restype = None
    lib.mf_lfru_slot_of.argtypes = [c.c_void_p, c.c_int32]
    lib.mf_lfru_slot_of.restype = c.c_int32
    lib.mf_lfru_expert_in.argtypes = [c.c_void_p, c.c_int32]
    lib.mf_lfru_expert_in.restype = c.c_int32
    lib.mf_lfru_heat.argtypes = [c.c_void_p, c.c_int32]
    lib.mf_lfru_heat.restype = c.c_uint32
    lib.mf_lfru_clock.argtypes = [c.c_void_p]
    lib.mf_lfru_clock.restype = c.c_uint32
    lib.mf_lfru_set.argtypes = [c.c_void_p, c.c_int32, c.c_uint32, c.c_uint32]
    lib.mf_lfru_set.restype = None
    lib.mf_lfru_set_clock.argtypes = [c.c_void_p, c.c_uint32]
    lib.mf_lfru_set_clock.restype = None
    lib.mf_lfru_stats.argtypes = [c.c_void_p, _U64P]
    lib.mf_lfru_stats.restype = None
    lib.mf_lfru_decay.argtypes = [c.c_void_p]
    lib.mf_lfru_decay.restype = None
    lib.mf_lfru_insert.argtypes = [c.c_void_p, c.c_int32, c.c_int32]
    lib.mf_lfru_insert.restype = c.c_int32
    lib.mf_lfru_access.argtypes = [c.c_void_p, _I32P, c.c_int32, _I32P, _I32P, _I32P]
    lib.mf_lfru_access.restype = c.c_int32


def get_stream_lib() -> ctypes.CDLL | None:
    """Compile (once, cached by source hash) and load ``libmistral_stream``; ``None`` if unavailable."""
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    with _LIB_LOCK:
        if _LIB_TRIED:
            return _LIB
        if os.environ.get("CHATPORTEUR_NO_NATIVE_STREAM", os.environ.get("MISTRAL_FAST_NO_NATIVE_STREAM")) == "1":
            _LIB_TRIED = True
            return None
        path = _compile()
        lib: ctypes.CDLL | None = None
        if path is not None:
            try:
                lib = ctypes.CDLL(str(path))
                _bind(lib)
            except (OSError, AttributeError):
                lib = None
        _LIB = lib
        _LIB_TRIED = True
    return _LIB


def stream_native_available() -> bool:
    return get_stream_lib() is not None


def _i64(a: np.ndarray) -> ctypes._Pointer:
    return a.ctypes.data_as(_I64P)


class StreamFile:
    """Read-only expert pack file handle (``F_NOCACHE`` optional) with batched parallel reads."""

    def __init__(self, path: str | Path, *, use_nocache: bool = True) -> None:
        self.path = str(path)
        self.use_nocache = bool(use_nocache)
        lib = get_stream_lib()
        self._native = lib is not None
        if lib is not None:
            fd = int(lib.mf_stream_open(self.path.encode(), 1 if use_nocache else 0))
            if fd < 0:
                raise OSError(-fd, os.strerror(-fd), self.path)
            self.fd = fd
        else:
            self.fd = os.open(self.path, os.O_RDONLY)
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        lib = get_stream_lib()
        if self._native and lib is not None:
            lib.mf_stream_close(self.fd)
        else:
            os.close(self.fd)

    def __enter__(self) -> StreamFile:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def rdadvise(self, offsets: np.ndarray, lengths: np.ndarray) -> int:
        """Batch ``F_RDADVISE`` read-ahead hints; returns the number of accepted hints."""
        offs = np.ascontiguousarray(offsets, dtype=np.int64)
        lens = np.ascontiguousarray(lengths, dtype=np.int64)
        if offs.size == 0:
            return 0
        lib = get_stream_lib()
        if self._native and lib is not None:
            return int(lib.mf_stream_rdadvise(self.fd, _i64(offs), _i64(lens), int(offs.size)))
        advise = getattr(os, "posix_fadvise", None)
        if advise is None:
            return 0
        for o, n in zip(offs.tolist(), lens.tolist(), strict=True):
            advise(self.fd, o, n, os.POSIX_FADV_WILLNEED)
        return int(offs.size)

    def pread_batch(
        self,
        offsets: np.ndarray,
        lengths: np.ndarray,
        dst_ptrs: np.ndarray,
        *,
        num_threads: int = 4,
    ) -> int:
        """Concurrently ``pread`` ``(offset, length)`` ranges into raw destination pointers."""
        offs = np.ascontiguousarray(offsets, dtype=np.int64)
        lens = np.ascontiguousarray(lengths, dtype=np.int64)
        ptrs = np.ascontiguousarray(dst_ptrs, dtype=np.uint64)
        n = int(offs.size)
        if n == 0:
            return 0
        lib = get_stream_lib()
        if self._native and lib is not None:
            r = int(
                lib.mf_stream_pread_batch(
                    self.fd, _i64(offs), _i64(lens), ptrs.ctypes.data, n, int(num_threads)
                )
            )
            if r < 0:
                raise OSError(-r, os.strerror(-r), self.path)
            return r
        total = 0
        for o, ln, p in zip(offs.tolist(), lens.tolist(), ptrs.tolist(), strict=True):
            data = os.pread(self.fd, ln, o)
            if len(data) != ln:
                raise OSError(5, "short read", self.path)
            ctypes.memmove(p, data, ln)
            total += ln
        return total

    def preadv_batch(
        self,
        offsets: np.ndarray,
        dst_ptrs: np.ndarray,
        seg_lens: np.ndarray,
        *,
        num_threads: int = 4,
    ) -> int:
        """ONE ``preadv`` per record: record ``i`` is scattered into ``dst_ptrs[i, s]`` segments."""
        offs = np.ascontiguousarray(offsets, dtype=np.int64)
        segs = np.ascontiguousarray(seg_lens, dtype=np.int64)
        ptrs = np.ascontiguousarray(dst_ptrs, dtype=np.uint64).reshape(offs.size, segs.size)
        n = int(offs.size)
        if n == 0:
            return 0
        lib = get_stream_lib()
        if self._native and lib is not None:
            r = int(
                lib.mf_stream_preadv_batch(
                    self.fd, _i64(offs), ptrs.ctypes.data, _i64(segs), int(segs.size), n, int(num_threads)
                )
            )
            if r < 0:
                raise OSError(-r, os.strerror(-r), self.path)
            return r
        total = 0
        rec = int(segs.sum())
        for i, o in enumerate(offs.tolist()):
            data = os.pread(self.fd, rec, o)
            if len(data) != rec:
                raise OSError(5, "short read", self.path)
            pos = 0
            for s, ln in enumerate(segs.tolist()):
                ctypes.memmove(int(ptrs[i, s]), data[pos : pos + ln], ln)
                pos += ln
            total += rec
        return total


# ---------------------------------------------------------------------------
# LFRU scoring helpers (identical semantics in C and Python)
# ---------------------------------------------------------------------------


def lfru_score(heat: int, last: int, clock: int) -> int:
    """Colibri ``tier.h`` score: ``(heat << 8) | (age < 255 ? 255 - age : 0)``."""
    lib = get_stream_lib()
    if lib is not None:
        return int(lib.mf_lfru_score(heat & 0xFFFFFFFF, last & 0xFFFFFFFF, clock & 0xFFFFFFFF))
    age = (clock - last) & 0xFFFFFFFF
    return ((heat & 0xFFFFFFFF) << 8) | (255 - age if age < 255 else 0)


def lfru_should_promote(hot_score: int, cold_score: int) -> bool:
    """25% + 4-frequency hysteresis: ``hs > cs + (cs >> 2) + (4 << 8)``."""
    lib = get_stream_lib()
    if lib is not None:
        return bool(lib.mf_lfru_should_promote(hot_score, cold_score))
    return hot_score > cold_score + (cold_score >> 2) + (4 << 8)
