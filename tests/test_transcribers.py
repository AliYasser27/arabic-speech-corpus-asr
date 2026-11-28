"""
Lightweight tests for the ASR audio-loading path.

These do not import faster-whisper or transformers. They pin the fix for the
Windows PyAV crash: segment WAVs are decoded with soundfile and passed to the
models as mono float32 ndarrays, so faster-whisper never calls its PyAV decoder.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from src.asr.transcribers import _load_16k_mono


class TestSegmentAudioLoading(unittest.TestCase):
    def test_stereo_wav_is_converted_to_mono_float32(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stereo.wav"
            samples = np.stack(
                [np.linspace(-0.5, 0.5, 1600), np.linspace(0.5, -0.5, 1600)],
                axis=1,
            ).astype(np.float32)
            sf.write(path, samples, 16000, subtype="PCM_16")

            waveform = _load_16k_mono(path)

        self.assertEqual(waveform.ndim, 1)
        self.assertEqual(waveform.dtype, np.float32)
        self.assertEqual(waveform.size, 1600)

    def test_non_16_khz_audio_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "eight_k.wav"
            sf.write(path, np.zeros(800, dtype=np.float32), 8000, subtype="PCM_16")

            with self.assertRaises(ValueError):
                _load_16k_mono(path)


if __name__ == "__main__":
    unittest.main()
