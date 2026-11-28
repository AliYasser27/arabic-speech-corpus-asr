"""
Environment diagnostic for the Labelled Speech Corpus pipeline (Steps 1-6).

Run it from the repository root after installing the dependencies:

    python check_setup.py

It prints the Python version, the status of every required library, and --
when PyTorch is present -- the CUDA device, VRAM and the low-VRAM settings the
Steps 5-6 runner will use.  It never downloads models or writes to the repo.
"""

from __future__ import annotations

import platform
import sys
from importlib import metadata
from pathlib import Path

#: (import name, pip name) pairs that must be importable.
REQUIRED_PACKAGES = [
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("pandas", "pandas"),
    ("soundfile", "soundfile"),
    ("librosa", "librosa"),
    ("matplotlib", "matplotlib"),
    ("sklearn", "scikit-learn"),
    ("yt_dlp", "yt-dlp"),
    ("panns_inference", "panns-inference"),
    ("torchlibrosa", "torchlibrosa"),
    ("silero_vad", "silero-vad"),
    ("jiwer", "jiwer"),
    ("faster_whisper", "faster-whisper"),
    ("transformers", "transformers"),
    ("accelerate", "accelerate"),
    ("bitsandbytes", "bitsandbytes"),
]

#: Importing these has side effects (panns_inference downloads weights via
#: ``wget`` at import time), so verify only that the distribution is installed.
METADATA_ONLY = {"panns-inference"}

OK = "[ OK ]"
MISSING = "[MISS]"


def _human_gb(value: float) -> float:
    return round(value / (1024 ** 3), 2)


def main() -> int:
    print("=" * 68)
    print("Labelled Speech Corpus - environment check")
    print("=" * 68)
    print(f"Python      : {sys.version.split()[0]} ({platform.machine()})")
    print(f"Platform    : {platform.system()} {platform.release()}")
    print(f"Repository  : {Path(__file__).resolve().parent}")
    print(f"Working dir : {Path.cwd()}")
    print()

    missing = []
    print("Libraries")
    print("-" * 68)
    for module_name, pip_name in REQUIRED_PACKAGES:
        if pip_name in METADATA_ONLY:
            try:
                version = metadata.version(pip_name)
                print(f"{OK}  {pip_name:<22} {version} (installed, not imported)")
            except Exception as exc:
                missing.append(pip_name)
                print(f"{MISSING}  {pip_name:<22} {type(exc).__name__}: {exc}")
            continue
        try:
            module = __import__(module_name)
            try:
                version = metadata.version(pip_name)
            except Exception:
                version = getattr(module, "__version__", "?")
            print(f"{OK}  {pip_name:<22} {version}")
        except Exception as exc:
            missing.append(pip_name)
            print(f"{MISSING}  {pip_name:<22} {type(exc).__name__}: {exc}")
    print()
    print("Note: PANNs weights (~327 MB) are downloaded on the first Step 3 run;")
    print("      Whisper and Cohere INT8 weights are downloaded on the first ASR run.")
    print()

    print("PyTorch / CUDA")
    print("-" * 68)
    try:
        import torch
    except ImportError:
        print(f"{MISSING}  torch is not installed.")
        print("        Install the CUDA wheel first, e.g.:")
        print("        pip install torch torchaudio --index-url "
              "https://download.pytorch.org/whl/cu126")
        torch = None
    else:
        print(f"{OK}  torch {torch.__version__}")
        cuda = bool(torch.cuda.is_available())
        print(f"{OK}  CUDA available       : {cuda}")
        if cuda:
            props = torch.cuda.get_device_properties(0)
            print(f"{OK}  GPU                  : {props.name}")
            print(f"{OK}  VRAM                 : {_human_gb(props.total_memory)} GB")
            print(f"{OK}  Compute capability   : {props.major}.{props.minor}")
            print(f"{OK}  cuDNN                : "
                  f"{torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else 'n/a'}")
        else:
            print("        No CUDA device visible. Whisper can run on CPU, but engine B")
            print("        (Cohere INT8) requires CUDA. Check nvidia-smi, then reinstall")
            print("        the CUDA torch wheel.")

    if torch is not None:
        try:
            from src.utils.device import (
                device_label,
                is_low_vram,
                resolve_device,
                whisper_compute_type,
            )

            device = resolve_device("auto")
            print()
            print("Steps 5-6 runtime")
            print("-" * 68)
            print(f"        device               : {device_label(device)}")
            print(f"        low-VRAM mode        : {is_low_vram(device)}")
            print(f"        Whisper compute_type : {whisper_compute_type(device)}")
            print("        strategy             : Whisper and Cohere INT8 load sequentially")
            print("        engine B             : CUDA required (bitsandbytes INT8 has no CPU fallback)")
        except Exception as exc:
            print(f"{MISSING}  Could not import src.utils.device: {exc}")
            print("        Run from the repo root with PYTHONPATH set "
                  "($env:PYTHONPATH = (Get-Location).Path).")
    else:
        print()
        print("Steps 5-6 cannot run without torch; Steps 1-4 still can.")
    print()

    print("CTranslate2 (faster-whisper backend)")
    print("-" * 68)
    try:
        import ctranslate2

        print(f"{OK}  ctranslate2 {ctranslate2.__version__}")
        try:
            count = ctranslate2.get_cuda_device_count()
            print(f"{OK}  CUDA devices visible  : {count}")
            if torch is not None and torch.cuda.is_available() and count == 0:
                print("        CUDA works in torch but not in CTranslate2:")
                print("        add ...\\torch\\lib to PATH or install "
                      "nvidia-cudnn-cu12 / nvidia-cublas-cu12.")
        except Exception as exc:
            print(f"{MISSING}  CUDA query failed: {type(exc).__name__}: {exc}")
    except ImportError:
        print(f"{MISSING}  ctranslate2 (installed with faster-whisper)")
    print()

    if missing:
        print(f"RESULT: {len(missing)} package(s) missing. "
              f"Run: pip install -r requirements.txt")
        return 1
    print("RESULT: all required libraries are importable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
