"""
Device and GPU-memory helpers tuned for small consumer GPUs.

Target machine in the project: Windows + NVIDIA GTX 1650 (4 GB VRAM), so the
defaults here favour *low-VRAM* operation:

* CUDA is detected automatically, with a clean CPU fallback.
* Whisper defaults to ``int8_float16`` on CUDA (weights int8 + fp16 compute),
  which lets ``large-v3`` fit in ~2 GB instead of ~6 GB.
* Cohere is loaded in ``float16`` on CUDA.
* :func:`release_cuda_memory` performs ``gc.collect()`` +
  ``torch.cuda.empty_cache()`` so a model can be fully unloaded before the next
  one is loaded.

Nothing here imports ``torch`` at module import time, so the CPU-only parts of
the project (SNR, normalization, agreement rule, tests) keep working without it.
"""

from __future__ import annotations

import gc
import os
import sys
import sysconfig
from pathlib import Path
from typing import Any, Optional

#: Conservative VRAM budget (GB) used to pick low-VRAM defaults.
LOW_VRAM_LIMIT_GB: float = 6.0

#: Keep the ``os.add_dll_directory`` handles alive for the process lifetime.
#: Dropping them closes the directory handle and can make the DLLs disappear
#: again before CTranslate2 loads them.
_DLL_DIRECTORY_HANDLES: list[Any] = []


def prepare_windows_cuda_dlls(verbose: bool = False) -> None:
    """
    Make CUDA 12 DLLs discoverable by CTranslate2 / faster-whisper on Windows.

    PyTorch bundles ``cublas64_12.dll`` / ``cudnn64_9.dll`` in ``torch/lib``,
    and the ``nvidia-cublas-cu12`` / ``nvidia-cudnn-cu12`` wheels install more
    copies under ``site-packages/nvidia/<pkg>/bin``. CTranslate2 uses the
    Windows DLL search path (not Python's), so on a fresh machine Whisper dies
    with ``Library cublas64_12.dll is not found``. Adding those folders here
    before importing faster_whisper fixes it without editing the system PATH.

    No-op on non-Windows platforms and when the folders are absent.
    """
    if sys.platform != "win32":
        return

    paths = sysconfig.get_paths()
    site_packages = {
        Path(value)
        for value in (paths.get("purelib"), paths.get("platlib"))
        if value
    }
    site_packages.add(Path(sys.prefix) / "Lib" / "site-packages")

    candidates = []
    for root in sorted(site_packages):
        candidates.extend(
            [
                root / "torch" / "lib",
                root / "nvidia" / "cublas" / "bin",
                root / "nvidia" / "cudnn" / "bin",
            ]
        )

    added = []
    for directory in candidates:
        if not directory.is_dir():
            continue
        text = str(directory)
        if text.lower() not in os.environ.get("PATH", "").lower():
            os.environ["PATH"] = text + os.pathsep + os.environ.get("PATH", "")
        # Needed for DLLs loaded via LoadLibraryEx on Python 3.8+. Keep the
        # returned handle referenced, otherwise Python closes it immediately.
        add_dll_directory = getattr(os, "add_dll_directory", None)
        if add_dll_directory is not None:
            try:
                handle = add_dll_directory(text)
            except (FileNotFoundError, OSError):
                pass
            else:
                _DLL_DIRECTORY_HANDLES.append(handle)
        if text not in added:
            added.append(text)

    if verbose and added:
        print("[GPU] Windows CUDA DLL folders added to PATH:")
        for text in added:
            print(f"      {text}")


# Import-time on Windows only; idempotent and inert on Linux/macOS. This runs
# before any ML library is imported by the runner (src.utils is imported early).
prepare_windows_cuda_dlls()


def cuda_available() -> bool:
    """True when PyTorch is installed *and* a CUDA device is usable."""
    try:
        import torch
    except Exception:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_device(preferred: str = "auto") -> str:
    """
    Resolve the execution device.

    ``"auto"`` -> ``"cuda"`` when available, otherwise ``"cpu"``.
    Explicit ``"cuda"``/``"cpu"`` values are returned unchanged (an explicit
    ``"cuda"`` on a machine without CUDA is corrected to ``"cpu"`` with a note).
    """
    preferred = (preferred or "auto").strip().lower()
    if preferred in ("auto", ""):
        return "cuda" if cuda_available() else "cpu"
    if preferred.startswith("cuda"):
        if cuda_available():
            return preferred
        print("[WARNING] CUDA was requested but is not available; falling back to CPU.")
        return "cpu"
    if preferred == "cpu":
        return "cpu"
    raise ValueError(f"Unknown device '{preferred}' (use auto|cuda|cpu).")


def vram_total_gb(device_index: int = 0) -> Optional[float]:
    """Total VRAM of a CUDA device in GB, or ``None`` when unavailable."""
    if not cuda_available():
        return None
    import torch

    try:
        props = torch.cuda.get_device_properties(device_index)
        return round(props.total_memory / (1024 ** 3), 2)
    except Exception:
        return None


def is_low_vram(device: str, limit_gb: float = LOW_VRAM_LIMIT_GB) -> bool:
    """True when running on a GPU with less than ``limit_gb`` of VRAM."""
    if not (device or "").startswith("cuda"):
        return False
    total = vram_total_gb()
    return total is not None and total <= limit_gb


def device_label(device: str) -> str:
    """Human-readable device description for logs."""
    if not (device or "").startswith("cuda"):
        return "CPU"
    try:
        import torch

        name = torch.cuda.get_device_name(0)
        total = vram_total_gb()
        suffix = f", {total} GB VRAM" if total else ""
        return f"{device} ({name}{suffix})"
    except Exception:
        return device


def whisper_compute_type(device: str, requested: str = "auto") -> str:
    """
    Pick a faster-whisper ``compute_type``.

    ``int8_float16`` (int8 weights, fp16 activations) is the sweet spot for a
    4 GB card: mathematically close to fp16 quality at roughly half the memory.
    """
    requested = (requested or "auto").strip().lower()
    if requested and requested != "auto":
        return requested
    return "int8_float16" if (device or "").startswith("cuda") else "int8"


def default_torch_dtype(device: str) -> Any:
    """``torch.float16`` on CUDA, ``torch.float32`` on CPU (or if torch is absent)."""
    try:
        import torch
    except Exception:
        return None
    return torch.float16 if (device or "").startswith("cuda") else torch.float32


def release_cuda_memory(verbose: bool = False) -> None:
    """Drop Python garbage and return cached CUDA blocks to the driver."""
    gc.collect()
    if not cuda_available():
        return
    import torch

    try:
        if verbose:
            allocated = torch.cuda.memory_allocated() / (1024 ** 2)
            reserved = torch.cuda.memory_reserved() / (1024 ** 2)
            print(f"[GPU] releasing cache (allocated {allocated:.0f} MB, reserved {reserved:.0f} MB)")
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()
    except Exception:
        pass


def is_oom_error(exc: BaseException) -> bool:
    """Detect CUDA out-of-memory errors across PyTorch/CTranslate2 versions."""
    try:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except Exception:
        pass
    message = str(exc).lower()
    return "out of memory" in message or "cuda_error_out_of_memory" in message
