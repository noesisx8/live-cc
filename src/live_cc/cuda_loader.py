"""Safe CUDA shared-library preloader for pip-installed NVIDIA runtime wheels."""

from __future__ import annotations

import ctypes
import glob
import importlib.util
import os
import sys
from typing import Iterable

_LOADED = False

_NVIDIA_SUBPACKAGES: tuple[str, ...] = (
    "nvidia.cuda_runtime",
    "nvidia.cuda_nvrtc",
    "nvidia.cublas",
    "nvidia.cudnn",
)


def preload_nvidia_libs(packages: Iterable[str] = _NVIDIA_SUBPACKAGES) -> list[str]:
    """Preload pip-installed NVIDIA `.so` files with RTLD_GLOBAL if present.

    This allows CTranslate2 to discover `libcublas` and `libcudnn` without requiring
    system-wide CUDA toolkit packages or manual `LD_LIBRARY_PATH` exports.
    """
    global _LOADED
    if _LOADED or sys.platform == "darwin":
        _LOADED = True
        return []

    loaded: list[str] = []
    for pkg in packages:
        try:
            spec = importlib.util.find_spec(pkg)
        except (ImportError, ModuleNotFoundError, ValueError):
            continue
        if not spec or not spec.submodule_search_locations:
            continue
        for loc in spec.submodule_search_locations:
            lib_dir = os.path.join(loc, "lib")
            if not os.path.isdir(lib_dir):
                continue
            for so_path in sorted(glob.glob(os.path.join(lib_dir, "*.so*"))):
                try:
                    ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
                    loaded.append(so_path)
                except OSError:
                    # Some versioned symlinks or auxiliary libs may have unsatisfied
                    # sub-deps; CTranslate2 only needs cublas/cudnn core libs.
                    continue
    _LOADED = True
    return loaded


def has_cuda_runtime() -> bool:
    """Return True if CTranslate2 sees >=1 CUDA device and cuBLAS/cuDNN can load."""
    if sys.platform == "darwin":
        return False
    preload_nvidia_libs()
    try:
        import ctranslate2
    except Exception:
        return False
    try:
        if ctranslate2.get_cuda_device_count() <= 0:
            return False
    except Exception:
        return False

    # Verify libcublas.so.12 and at least one cuDNN runtime library are resolvable.
    try:
        ctypes.CDLL("libcublas.so.12")
    except OSError:
        return False

    for cudnn_name in ("libcudnn_ops.so.9", "libcudnn.so.9", "libcudnn_ops_infer.so.8"):
        try:
            ctypes.CDLL(cudnn_name)
            return True
        except OSError:
            continue
    return False


def has_mps_runtime() -> bool:
    """Return True if running on macOS and CTranslate2 supports the Metal (MPS) backend."""
    if sys.platform != "darwin":
        return False
    try:
        import ctranslate2

        return bool(ctranslate2.get_supported_compute_types("mps"))
    except Exception:
        return False
