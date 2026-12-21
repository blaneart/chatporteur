"""Auto-compiled C11 + ARM64 NEON native helpers (direct F_NOCACHE I/O & fast argmax)."""

from __future__ import annotations

import ctypes
import hashlib
from pathlib import Path
import subprocess
import sys

import numpy as np

_LIB: ctypes.CDLL | None = None
_LIB_TRIED = False


def _compile_native() -> Path | None:
    src = Path(__file__).parent / "csrc" / "mistral_native.c"
    if not src.exists():
        return None
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    cache_dir = Path.home() / ".cache" / "mistral-fast" / "native"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    out = cache_dir / f"libmistral_native_{digest}{ext}"
    if out.exists():
        return out
    tmp = cache_dir / f"libmistral_native_{digest}.tmp{ext}"
    cmd = ["cc", "-O3", "-std=c11", "-shared", "-fPIC", str(src), "-o", str(tmp)]
    if sys.platform == "darwin":
        cmd.extend(["-Wl,-install_name,@rpath/libmistral_native.dylib"])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return None
    tmp.replace(out)
    return out


def _get_lib() -> ctypes.CDLL | None:
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True
    path = _compile_native()
    if path is None:
        return None
    try:
        lib = ctypes.CDLL(str(path))
        lib.sample_argmax_f32.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int32]
        lib.sample_argmax_f32.restype = ctypes.c_int32
        lib.nocache_open.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.nocache_open.restype = ctypes.c_int
        lib.nocache_open_readonly.argtypes = [ctypes.c_char_p]
        lib.nocache_open_readonly.restype = ctypes.c_int
        lib.nocache_pread.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int64,
        ]
        lib.nocache_pread.restype = ctypes.c_int64
        lib.nocache_pwrite.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int64,
        ]
        lib.nocache_pwrite.restype = ctypes.c_int64
        lib.nocache_close.argtypes = [ctypes.c_int]
        lib.nocache_close.restype = ctypes.c_int
        lib.nocache_rdadvise.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_int64]
        lib.nocache_rdadvise.restype = ctypes.c_int
        _LIB = lib
    except OSError:
        _LIB = None
    return _LIB


def native_available() -> bool:
    return _get_lib() is not None


def fast_argmax_f32(arr: np.ndarray) -> int:
    """Fast ARM64 NEON greedy argmax over a contiguous 1D float32 logit vector.

    Semantics (identical for the native and NumPy fallback paths): first index of the maximum
    wins on ties, NaN never wins, and a NaN at index 0 keeps index 0 (serial ``>`` scan).
    """
    flat = np.ascontiguousarray(arr, dtype=np.float32).ravel()
    if flat.size == 0:
        raise ValueError("fast_argmax_f32 requires a non-empty array")
    lib = _get_lib()
    if lib is not None:
        ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        idx = int(lib.sample_argmax_f32(ptr, flat.size))
        if idx >= 0:
            return idx
    if np.isnan(flat[0]):
        return 0
    nan = np.isnan(flat)
    if nan.any():
        flat = np.where(nan, np.float32(-np.inf), flat)
    return int(np.argmax(flat))
