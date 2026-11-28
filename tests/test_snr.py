"""Unit tests for Step 5 SNR estimation and clean/noisy labelling."""

import unittest

import numpy as np

from src.snr.snr_estimator import (
    DEFAULT_CLEAN_THRESHOLD_DB,
    SNR_CEILING_DB,
    SNR_FLOOR_DB,
    energy_snr,
    estimate_segment_snr,
    frame_powers,
    label_quality,
    wada_snr,
)

SR = 16000


def _speech_like(seconds: float = 8.0, seed: int = 0) -> np.ndarray:
    """Harmonic 'speech' with a syllabic envelope, roughly unit RMS."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    envelope = 0.5 * (1.0 - np.cos(2 * np.pi * 3.5 * t)) ** 1.5 + 0.05
    harmonics = sum(np.sin(2 * np.pi * f * t) for f in (140, 280, 420, 700, 1400)) / 5.0
    speech = envelope * harmonics + 0.01 * rng.normal(size=t.size)
    return (speech / np.sqrt(np.mean(speech ** 2))).astype(np.float32)


def _mix_at_snr(clean: np.ndarray, snr_db: float, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=clean.size)
    noise = noise / np.sqrt(np.mean(noise ** 2)) * 10 ** (-snr_db / 20.0)
    mixed = clean + noise
    return (mixed / np.sqrt(np.mean(mixed ** 2))).astype(np.float32)


class TestSnrEstimators(unittest.TestCase):
    def test_frame_powers_shape(self):
        powers = frame_powers(np.zeros(SR, dtype=np.float32), SR)
        self.assertGreater(len(powers), 90)  # 1 s @ 10 ms hop
        self.assertTrue(np.all(powers >= 0.0))

    def test_energy_snr_orders_clean_above_noisy(self):
        clean = energy_snr(_mix_at_snr(_speech_like(), 40), SR)
        noisy = energy_snr(_mix_at_snr(_speech_like(), 0), SR)
        self.assertGreater(clean, noisy + 15.0)

    def test_energy_snr_tracks_relative_noise_level(self):
        louder_noise = energy_snr(_mix_at_snr(_speech_like(), 5), SR)
        quieter_noise = energy_snr(_mix_at_snr(_speech_like(), 25), SR)
        self.assertAlmostEqual(quieter_noise - louder_noise, 20.0, delta=6.0)

    def test_wada_snr_orders_clean_above_noisy(self):
        clean = wada_snr(_mix_at_snr(_speech_like(), 40))
        noisy = wada_snr(_mix_at_snr(_speech_like(), 0))
        self.assertGreater(clean, noisy + 10.0)

    def test_silence_returns_floor(self):
        silence = np.zeros(5 * SR, dtype=np.float32)
        self.assertEqual(energy_snr(silence, SR), SNR_FLOOR_DB)
        self.assertEqual(wada_snr(silence), SNR_FLOOR_DB)

    def test_values_are_clamped(self):
        clean = _mix_at_snr(_speech_like(), 60)
        self.assertLessEqual(energy_snr(clean, SR), SNR_CEILING_DB)
        self.assertLessEqual(wada_snr(clean), SNR_CEILING_DB)

    def test_estimate_segment_snr_schema(self):
        result = estimate_segment_snr(_mix_at_snr(_speech_like(), 10), SR)
        for key in ("snr_energy_db", "snr_wada_db", "snr", "quality",
                    "snr_threshold_db", "snr_aggregation"):
            self.assertIn(key, result)
        self.assertIn(result["quality"], ("clean", "noisy"))
        self.assertEqual(result["snr_threshold_db"], DEFAULT_CLEAN_THRESHOLD_DB)
        self.assertLessEqual(result["snr"], SNR_CEILING_DB)
        self.assertGreaterEqual(result["snr"], SNR_FLOOR_DB)

    def test_aggregation_modes(self):
        audio = _mix_at_snr(_speech_like(), 10)
        mean = estimate_segment_snr(audio, SR, aggregation="mean")
        energy = estimate_segment_snr(audio, SR, aggregation="energy")
        wada = estimate_segment_snr(audio, SR, aggregation="wada")
        self.assertAlmostEqual(mean["snr"], (energy["snr"] + wada["snr"]) / 2.0, delta=0.05)

    def test_invalid_aggregation_raises(self):
        with self.assertRaises(ValueError):
            estimate_segment_snr(_speech_like(), SR, aggregation="magic")


class TestQualityLabel(unittest.TestCase):
    def test_threshold_boundary(self):
        self.assertEqual(label_quality(20.0), "clean")
        self.assertEqual(label_quality(19.99), "noisy")

    def test_threshold_is_tunable(self):
        self.assertEqual(label_quality(25.0, threshold_db=30.0), "noisy")
        self.assertEqual(label_quality(25.0, threshold_db=15.0), "clean")

    def test_default_threshold_is_course_value(self):
        self.assertEqual(DEFAULT_CLEAN_THRESHOLD_DB, 20.0)


if __name__ == "__main__":
    unittest.main()
