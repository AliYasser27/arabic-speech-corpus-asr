"""
ASR back-ends for Step 6, tuned for small GPUs (4 GB VRAM).

Two independent engines transcribe every 5–15 s segment:

* :class:`WhisperTranscriber`  — Whisper ``large-v3`` via ``faster-whisper``.
* :class:`CohereTranscriber`   — Cohere Arabic INT8 via ``transformers`` +
  ``bitsandbytes`` (engine B slot). :class:`MMSTranscriber` is kept only as a
  legacy CTC back-end for callers that still request ``"mms-legacy"``.

VRAM strategy for a GTX 1650 (4 GB)
-----------------------------------
* Only **one** engine is resident at a time. The runner processes all segments
  with Whisper, calls :meth:`unload` (which frees the model and the CUDA
  cache), and only then loads engine B (Cohere Arabic INT8).
* Whisper uses ``compute_type="int8_float16"`` on CUDA: int8 weights + fp16
  activations keep ``large-v3`` around ~2 GB.
* Cohere Arabic INT8 is loaded with bitsandbytes ``load_in_8bit`` and
  ``device_map="auto"`` (~2.35 GB of weights). It is **CUDA-only**; the
  legacy MMS back-end still supports the old CPU/OOM fallback.
* Whisper falls back to CPU on CUDA OOM. Engine B has no CPU fallback because
  bitsandbytes INT8 cannot run on CPU; an OOM is reported per segment instead.

Model libraries are imported lazily so the CPU-only parts of the project (SNR,
normalization, agreement rule, tests) work without torch installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from src.utils.device import (
    default_torch_dtype,
    device_label,
    is_oom_error,
    release_cuda_memory,
    resolve_device,
    whisper_compute_type,
)

DEFAULT_WHISPER_MODEL = "large-v3"

# Engine B (the second, independent ASR system).  The historical ``MMS_*``
# names are kept as aliases so existing commands, CSV columns and cached rows
# keep working without any schema change.
DEFAULT_COHERE_MODEL = "NAMAA-Space/cohere-transcribe-arabic-07-2026-int8"
DEFAULT_ASR_B_LANGUAGE = "ar"
DEFAULT_MMS_MODEL = DEFAULT_COHERE_MODEL
DEFAULT_MMS_LANGUAGE = DEFAULT_ASR_B_LANGUAGE
DEFAULT_LANGUAGE = "ar"        # Whisper language code

#: ISO-639-3 -> 2-letter mapping for the Cohere prompt language token.
_COHERE_LANGUAGE_CODES = {"ara": "ar", "arb": "ar", "ar": "ar", "eng": "en", "en": "en"}


def _as_mono_float32(audio: np.ndarray) -> np.ndarray:
    x = np.asarray(audio)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x.astype(np.float32, copy=False)


def _load_16k_mono(path: str | Path) -> np.ndarray:
    """
    Read a segment with soundfile and return mono float32 @ 16 kHz.

    Both engines use this instead of handing a filename to the model:
    faster-whisper would otherwise route file paths through PyAV's decoder,
    where newer PyAV versions raise
    ``open() got an unexpected keyword argument 'metadata_errors'``.
    Passing an ndarray bypasses that decoder entirely (verified in
    faster-whisper's ``transcribe.py``: ``decode_audio`` is only called for
    file paths / file objects).
    """
    import soundfile as sf

    waveform, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    if sample_rate != 16000:
        raise ValueError(f"Expected 16 kHz segment audio, got {sample_rate} Hz: {path}")
    return _as_mono_float32(waveform)


class WhisperTranscriber:
    """Whisper large-v3 via faster-whisper (CTranslate2)."""

    name = "whisper"

    def __init__(
        self,
        model_size: str = DEFAULT_WHISPER_MODEL,
        device: str = "auto",
        compute_type: str = "auto",
        language: str = DEFAULT_LANGUAGE,
        beam_size: int = 5,
        cpu_threads: int = 0,
        download_root: Optional[str] = None,
        cached_model: Any = None,
    ) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "faster-whisper is required for Step 6. "
                "Install it with: pip install -r requirements.txt"
            ) from exc

        self._whisper_model_cls = WhisperModel
        self.model_id = model_size
        self.language = language
        self.beam_size = beam_size
        self.cpu_threads = cpu_threads
        self.download_root = download_root
        self.device = resolve_device(device)
        self.compute_type = whisper_compute_type(self.device, compute_type)

        self._model = cached_model or self._load(self.device, self.compute_type)
        print(
            f"[INFO] Whisper {model_size} ready on {device_label(self.device)} "
            f"(compute_type={self.compute_type})",
            flush=True,
        )

    def _load(self, device: str, compute_type: str) -> Any:
        return self._whisper_model_cls(
            self.model_id,
            device=device,
            compute_type=compute_type,
            num_workers=1,
            cpu_threads=self.cpu_threads,
            download_root=self.download_root,
        )

    def _run(self, source: Any) -> Dict[str, Any]:
        segments, info = self._model.transcribe(
            source,
            language=self.language,
            task="transcribe",
            beam_size=self.beam_size,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=False,          # Student 1 already cut at VAD pauses
            word_timestamps=False,
            without_timestamps=True,   # less decoding work / memory
        )
        text = "".join(segment.text for segment in segments).strip()
        return {
            "text": text,
            "language": getattr(info, "language", self.language),
            "language_probability": round(float(getattr(info, "language_probability", 0.0)), 4),
            "model": f"faster-whisper/{self.model_id}",
        }

    def transcribe(self, audio: str | Path | np.ndarray, sr: Optional[int] = None) -> Dict[str, Any]:
        """
        Transcribe one segment.

        Args:
            audio: path to a WAV file, or a mono float32 waveform (16 kHz).
            sr: required when ``audio`` is a numpy array.
        """
        if isinstance(audio, (str, Path)):
            # ndarray input skips PyAV decoding (see _load_16k_mono).
            source: Any = _load_16k_mono(audio)
        else:
            source = _as_mono_float32(audio)
            if sr and sr != 16000:
                raise ValueError("faster-whisper expects 16 kHz audio; resample first.")

        try:
            return self._run(source)
        except Exception as exc:
            if self.device.startswith("cuda") and is_oom_error(exc):
                print(
                    f"[WARNING] Whisper ran out of VRAM; reloading on CPU "
                    f"({type(exc).__name__}).",
                    flush=True,
                )
                self._fallback_to_cpu()
                return self._run(source)
            raise

    def _fallback_to_cpu(self) -> None:
        self.unload()
        self.device = "cpu"
        self.compute_type = "int8"
        self._model = self._load("cpu", "int8")

    def unload(self) -> None:
        """Free the model and cached CUDA memory before the next engine loads."""
        self._model = None
        release_cuda_memory(verbose=True)


class MMSTranscriber:
    """Meta MMS (facebook/mms-1b-all) CTC model with the Arabic adapter."""

    name = "mms"

    def __init__(
        self,
        model_id: str = DEFAULT_MMS_MODEL,
        target_lang: str = DEFAULT_MMS_LANGUAGE,
        device: str = "auto",
        cache_dir: Optional[str] = None,
        cached_model: Any = None,
    ) -> None:
        try:
            import torch  # noqa: F401
            from transformers import AutoModelForCTC, AutoProcessor  # noqa: F401
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "transformers and torch are required for Step 6. "
                "Install them with: pip install -r requirements.txt"
            ) from exc

        self.model_id = model_id
        self.target_lang = target_lang
        self.cache_dir = cache_dir
        self.device = resolve_device(device)

        if cached_model is not None:
            self._processor, self._model = cached_model
            self.device = next(self._model.parameters()).device.type
        else:
            self._processor, self._model = self._load(self.device)

        print(
            f"[INFO] MMS {model_id} ready on {device_label(self.device)} "
            f"(adapter={self.target_lang}, dtype={self._model.dtype})",
            flush=True,
        )

    def _load(self, device: str) -> tuple[Any, Any]:
        import torch
        from transformers import AutoModelForCTC, AutoProcessor

        processor = AutoProcessor.from_pretrained(self.model_id, cache_dir=self.cache_dir)
        processor.tokenizer.set_target_lang(self.target_lang)

        target_dtype = default_torch_dtype(device)
        model = AutoModelForCTC.from_pretrained(
            self.model_id,
            cache_dir=self.cache_dir,
            torch_dtype=target_dtype,
            low_cpu_mem_usage=True,
        )
        if hasattr(model, "load_adapter"):
            model.load_adapter(self.target_lang)
        # load_adapter() injects newly initialised float32 adapter weights even
        # when the base model was loaded in float16. Cast the *whole* model so
        # inference does not fail with "Input type (float) and bias type
        # (c10::Half) should be the same" on a 4 GB GPU.
        if target_dtype is not None:
            model = model.to(dtype=target_dtype)

        model.to(device)
        model.eval()
        if (device or "").startswith("cuda"):
            torch.cuda.empty_cache()
        return processor, model

    def transcribe(self, audio: str | Path | np.ndarray, sr: Optional[int] = None) -> Dict[str, Any]:
        """
        Transcribe one segment.

        Args:
            audio: path to a WAV file, or a mono float32 waveform (16 kHz).
            sr: required when ``audio`` is a numpy array.
        """
        if isinstance(audio, (str, Path)):
            waveform = _load_16k_mono(audio)
        else:
            waveform = _as_mono_float32(audio)
            sample_rate = sr or 16000
            if sample_rate != 16000:
                raise ValueError(f"MMS expects 16 kHz audio, got {sample_rate} Hz.")

        try:
            return self._run(waveform)
        except Exception as exc:
            if self.device.startswith("cuda") and is_oom_error(exc):
                print(
                    f"[WARNING] MMS ran out of VRAM; reloading on CPU "
                    f"({type(exc).__name__}).",
                    flush=True,
                )
                self._fallback_to_cpu()
                return self._run(waveform)
            raise

    def _run(self, waveform: np.ndarray) -> Dict[str, Any]:
        import torch

        inputs = self._processor(waveform, sampling_rate=16000, return_tensors="pt")
        # float16 weights need float16 inputs; integer inputs (masks) stay integer.
        model_dtype = next(self._model.parameters()).dtype
        inputs = {
            key: (
                value.to(self.device, dtype=model_dtype)
                if value.is_floating_point()
                else value.to(self.device)
            )
            for key, value in inputs.items()
        }

        with torch.inference_mode():
            logits = self._model(**inputs).logits

        predicted_ids = torch.argmax(logits, dim=-1)
        text = self._processor.batch_decode(predicted_ids)[0].strip()
        return {
            "text": text,
            "language": self.target_lang,
            "language_probability": 1.0,
            "model": f"transformers/{self.model_id}@{self.target_lang}",
        }

    def _fallback_to_cpu(self) -> None:
        self.unload()
        self.device = "cpu"
        self._processor, self._model = self._load("cpu")

    def unload(self) -> None:
        """Free the model and cached CUDA memory before the next engine loads."""
        self._model = None
        self._processor = None
        release_cuda_memory(verbose=True)


class CohereTranscriber:
    """
    Engine B: Cohere Transcribe Arabic (INT8) via ``transformers``.

    This occupies the same slot as the old MMS engine: same CSV columns,
    same sequential VRAM strategy, same agreement rule.  The checkpoint is a
    bitsandbytes 8-bit quantisation, so loading requires CUDA + accelerate.
    There is deliberately no CPU fallback: ``_fallback_to_cpu()`` on the
    legacy MMS class cannot work with INT8 weights.  A CUDA OOM is reported
    per segment by the runner instead of silently changing model.
    """

    name = "cohere"

    def __init__(
        self,
        model_id: str = DEFAULT_COHERE_MODEL,
        target_lang: str = DEFAULT_ASR_B_LANGUAGE,
        device: str = "auto",
        cache_dir: Optional[str] = None,
        cached_model: Any = None,
        max_new_tokens: int = 256,
    ) -> None:
        self.model_id = model_id
        self.target_lang = target_lang
        self.language = self._normalise_language(target_lang)
        self.cache_dir = cache_dir
        self.max_new_tokens = max_new_tokens
        self.device = resolve_device(device)

        if cached_model is not None:
            self._processor, self._model = cached_model
            self.device = self._model_device_type()
        else:
            self._processor, self._model = self._load(self.device)

        print(
            f"[INFO] Cohere {model_id} ready on {device_label(self.device)} "
            f"(language={self.language}, quantization=int8)",
            flush=True,
        )

    @staticmethod
    def _normalise_language(language: str) -> str:
        """Accept both MMS-style (ara) and HF-style (ar) language codes."""
        code = (language or "ar").strip().lower()
        return _COHERE_LANGUAGE_CODES.get(code, code)

    def _model_device_type(self) -> str:
        try:
            return next(self._model.parameters()).device.type
        except (StopIteration, AttributeError):
            return self.device

    def _load(self, device: str) -> tuple[Any, Any]:
        if not device.startswith("cuda"):
            raise RuntimeError(
                "Cohere Arabic INT8 requires a CUDA GPU (bitsandbytes 8-bit "
                "weights cannot run on CPU). Use --device cuda; for CPU-only "
                "experiments use load_transcriber('mms-legacy') in code."
            )

        import logging
        import warnings
        import torch  # noqa: F401  (required by transformers/bitsandbytes)

        warnings.filterwarnings("ignore", message=".*MatMul8bitLt.*")
        logging.getLogger("bitsandbytes").setLevel(logging.ERROR)

        try:
            from transformers import AutoProcessor
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "transformers>=5.10 is required for the Cohere ASR engine. "
                "Install it with: pip install -r requirements.txt"
            ) from exc

        try:
            # Preferred explicit class named in the model card.
            from transformers import CohereAsrForConditionalGeneration as ModelClass
        except ImportError:  # pragma: no cover - older 5.x patch releases
            from transformers import AutoModelForSpeechSeq2Seq as ModelClass

        processor = AutoProcessor.from_pretrained(self.model_id, cache_dir=self.cache_dir)
        model = ModelClass.from_pretrained(
            self.model_id,
            cache_dir=self.cache_dir,
            device_map="auto",
            low_cpu_mem_usage=True,
        )
        model.eval()
        return processor, model

    @staticmethod
    def _input_dtype(model: Any, device: str) -> Any:
        """Pick a floating input dtype compatible with the GPU and checkpoint."""
        import torch

        config = getattr(model, "config", None)
        configured = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None)
        if configured is None or configured == "auto":
            return torch.float16 if device.startswith("cuda") else None
        dtype = getattr(torch, configured, None) if isinstance(configured, str) else configured
        if dtype is None:
            return None
        if dtype == torch.bfloat16 and device.startswith("cuda"):
            if not torch.cuda.is_bf16_supported():  # e.g. GTX 1650 (Turing)
                return torch.float16
        return dtype

    def transcribe(self, audio: str | Path | np.ndarray, sr: Optional[int] = None) -> Dict[str, Any]:
        """Transcribe one 16 kHz segment; returns the standard result dict."""
        if isinstance(audio, (str, Path)):
            waveform = _load_16k_mono(audio)
        else:
            waveform = _as_mono_float32(audio)
            if sr and sr != 16000:
                raise ValueError("Cohere expects 16 kHz audio; resample first.")
        return self._run(waveform)

    def _run(self, waveform: np.ndarray) -> Dict[str, Any]:
        import torch

        device = getattr(self._model, "device", None) or self.device
        inputs = self._processor(
            waveform,
            sampling_rate=16000,
            language=self.language,
            return_tensors="pt",
        )
        dtype = self._input_dtype(self._model, self.device)
        inputs = {
            key: (
                (value.to(device, dtype=dtype) if value.is_floating_point() else value.to(device))
                if hasattr(value, "is_floating_point")
                else value
            )
            for key, value in inputs.items()
        }

        with torch.inference_mode():
            generated = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens)

        if hasattr(self._processor, "batch_decode"):
            text = self._processor.batch_decode(generated, skip_special_tokens=True)[0]
        else:  # older processor implementations expose only decode()
            text = self._processor.decode(generated[0], skip_special_tokens=True)
        text = text.strip()
        return {
            "text": text,
            "language": self.language,
            "language_probability": 1.0,
            "model": f"transformers/{self.model_id}@{self.language}",
        }

    def unload(self) -> None:
        """Free the model and cached CUDA memory before Whisper/next run."""
        import gc

        self._model = None
        self._processor = None
        gc.collect()
        release_cuda_memory(verbose=True)


def load_transcriber(kind: str, **kwargs: Any) -> WhisperTranscriber | CohereTranscriber | MMSTranscriber:
    """
    Factory used by the runner.

    ``"whisper"`` is engine A.  ``"mms"`` is the historical name of engine B
    and now loads :class:`CohereTranscriber`; ``"cohere"`` is the explicit
    alias.  ``"mms-legacy"`` still loads the old CTC back-end.
    """
    kind = (kind or "").lower()
    if kind == "whisper":
        return WhisperTranscriber(**kwargs)
    if kind in ("mms", "cohere"):
        return CohereTranscriber(**kwargs)
    if kind == "mms-legacy":
        return MMSTranscriber(**kwargs)
    raise ValueError(f"Unknown ASR back-end '{kind}' (use whisper|mms|cohere|mms-legacy).")
