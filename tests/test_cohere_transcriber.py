"""
Tests for engine B's Cohere Arabic INT8 back-end.

No model weights, transformers or bitsandbytes are installed/loaded here; the
transformers objects and ``torch`` are mocked so the tests only pin the glue:
language mapping, CUDA guard, prompt construction, decoding and VRAM release.
"""

from __future__ import annotations

import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.asr.transcribers import CohereTranscriber, load_transcriber


class _FakeTensor:
    def __init__(self, floating: bool) -> None:
        self.floating = floating
        self.dtype = None
        self.device = None

    def is_floating_point(self) -> bool:
        return self.floating

    def to(self, device, dtype=None):
        self.device = device
        self.dtype = dtype
        return self


class _FakeProcessor:
    def __init__(self) -> None:
        self.calls = []
        self.decoded = []

    def __call__(self, waveform, sampling_rate, language, return_tensors):
        self.calls.append(
            {
                "samples": len(waveform),
                "sampling_rate": sampling_rate,
                "language": language,
                "return_tensors": return_tensors,
            }
        )
        self.last_inputs = {
            "input_features": _FakeTensor(True),
            "attention_mask": _FakeTensor(False),
        }
        return self.last_inputs

    def batch_decode(self, generated, skip_special_tokens):
        self.decoded.append((generated, skip_special_tokens))
        return ["  مرحبا بالعالم  "]


class _FakeModel:
    device = "cuda:0"

    def __init__(self) -> None:
        # bfloat16 config on a Turing GPU must be downgraded to float16.
        self.config = SimpleNamespace(dtype="bfloat16")
        self.generate_kwargs = None

    def parameters(self):
        return iter([SimpleNamespace(device=SimpleNamespace(type="cuda"))])

    def generate(self, **kwargs):
        self.generate_kwargs = kwargs
        return [[1, 2, 3]]


def _fake_torch() -> SimpleNamespace:
    return SimpleNamespace(
        float16="float16",
        bfloat16="bfloat16",
        inference_mode=nullcontext,
        cuda=SimpleNamespace(is_bf16_supported=lambda: False),
    )


class TestCohereTranscriber(unittest.TestCase):
    def test_language_codes_are_normalised(self):
        self.assertEqual(CohereTranscriber._normalise_language("ara"), "ar")
        self.assertEqual(CohereTranscriber._normalise_language("ar"), "ar")
        self.assertEqual(CohereTranscriber._normalise_language("eng"), "en")
        self.assertEqual(CohereTranscriber._normalise_language(None), "ar")

    def test_loading_without_cuda_fails_with_clear_message(self):
        with patch("src.asr.transcribers.resolve_device", return_value="cpu"):
            with self.assertRaisesRegex(RuntimeError, "requires a CUDA GPU"):
                CohereTranscriber(model_id="dummy", device="auto")

    def test_transcribe_builds_arabic_prompt_and_decodes(self):
        processor, model = _FakeProcessor(), _FakeModel()
        engine = CohereTranscriber(
            model_id="dummy/model",
            target_lang="ara",
            device="cuda",
            cached_model=(processor, model),
        )
        waveform = np.zeros(1600, dtype=np.float32)

        with patch.dict(sys.modules, {"torch": _fake_torch()}):
            result = engine.transcribe(waveform, sr=16000)

        self.assertEqual(processor.calls[0]["sampling_rate"], 16000)
        self.assertEqual(processor.calls[0]["language"], "ar")
        self.assertEqual(processor.calls[0]["return_tensors"], "pt")
        self.assertEqual(result["text"], "مرحبا بالعالم")
        self.assertEqual(result["language"], "ar")
        self.assertEqual(result["model"], "transformers/dummy/model@ar")
        self.assertEqual(model.generate_kwargs["max_new_tokens"], 256)
        # Single result dict, same shape the runner writes to transcript_b.
        self.assertEqual(set(result), {"text", "language", "language_probability", "model"})

    def test_bfloat16_config_uses_float16_inputs_on_turing(self):
        processor, model = _FakeProcessor(), _FakeModel()
        engine = CohereTranscriber(
            model_id="dummy/model", cached_model=(processor, model), device="cuda"
        )
        with patch.dict(sys.modules, {"torch": _fake_torch()}):
            engine.transcribe(np.zeros(1600, dtype=np.float32), sr=16000)
        self.assertEqual(processor.calls[0]["language"], "ar")
        self.assertEqual(processor.last_inputs["input_features"].dtype, "float16")

    def test_unload_releases_cuda_cache(self):
        processor, model = _FakeProcessor(), _FakeModel()
        engine = CohereTranscriber(cached_model=(processor, model), device="cuda")
        release = Mock()
        with patch("src.asr.transcribers.release_cuda_memory", release), patch.dict(
            sys.modules, {"torch": _fake_torch()}
        ):
            engine.unload()
        release.assert_called_once()
        self.assertIsNone(engine._model)
        self.assertIsNone(engine._processor)

    def test_factory_maps_engine_b_without_breaking_old_flag(self):
        processor, model = _FakeProcessor(), _FakeModel()
        engine = load_transcriber(
            "cohere", model_id="dummy/model", cached_model=(processor, model), device="cuda"
        )
        self.assertIsInstance(engine, CohereTranscriber)


if __name__ == "__main__":
    unittest.main()
