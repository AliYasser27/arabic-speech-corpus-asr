"""
Unit tests for the device / VRAM helpers.

These run with or without PyTorch installed: the helpers are designed to fall
back to CPU cleanly, and the assertions adapt to the host.
"""

import os
import unittest
from unittest.mock import patch

from src.utils.device import (
    cuda_available,
    default_torch_dtype,
    device_label,
    is_low_vram,
    is_oom_error,
    prepare_windows_cuda_dlls,
    release_cuda_memory,
    resolve_device,
    vram_total_gb,
    whisper_compute_type,
)


class TestResolveDevice(unittest.TestCase):
    def test_explicit_cpu_is_respected(self):
        self.assertEqual(resolve_device("cpu"), "cpu")

    def test_auto_matches_availability(self):
        expected = "cuda" if cuda_available() else "cpu"
        self.assertEqual(resolve_device("auto"), expected)

    def test_explicit_cuda_falls_back_without_gpu(self):
        result = resolve_device("cuda")
        if cuda_available():
            self.assertTrue(result.startswith("cuda"))
        else:
            self.assertEqual(result, "cpu")

    def test_unknown_device_raises(self):
        with self.assertRaises(ValueError):
            resolve_device("tpu")


class TestComputeType(unittest.TestCase):
    def test_cpu_uses_int8(self):
        self.assertEqual(whisper_compute_type("cpu"), "int8")

    def test_cuda_uses_int8_float16(self):
        self.assertEqual(whisper_compute_type("cuda"), "int8_float16")

    def test_explicit_value_wins(self):
        self.assertEqual(whisper_compute_type("cuda", "float16"), "float16")
        self.assertEqual(whisper_compute_type("cpu", "float32"), "float32")

    def test_auto_is_treated_as_default(self):
        self.assertEqual(whisper_compute_type("cpu", "auto"), "int8")


class TestWindowsDllSetup(unittest.TestCase):
    def test_is_a_noop_off_windows(self):
        before = os.environ.get("PATH", "")
        with patch("src.utils.device.sys.platform", "linux"):
            prepare_windows_cuda_dlls(verbose=True)   # must not print or mutate PATH
        self.assertEqual(os.environ.get("PATH", ""), before)


class TestMemoryHelpers(unittest.TestCase):
    def test_release_is_safe_without_cuda(self):
        release_cuda_memory()          # must never raise
        release_cuda_memory(verbose=False)

    def test_cpu_is_never_low_vram(self):
        self.assertFalse(is_low_vram("cpu"))

    def test_device_label(self):
        self.assertEqual(device_label("cpu"), "CPU")

    def test_vram_query_is_optional(self):
        total = vram_total_gb()
        if cuda_available():
            self.assertIsInstance(total, float)
            self.assertGreater(total, 0.0)
        else:
            self.assertIsNone(total)

    def test_dtype_matches_device(self):
        try:
            import torch
        except ImportError:
            self.assertIsNone(default_torch_dtype("cpu"))
            return
        self.assertEqual(default_torch_dtype("cpu"), torch.float32)


class TestOomDetection(unittest.TestCase):
    def test_detects_ctranslate2_message(self):
        exc = RuntimeError("CUDA failed with error out of memory")
        self.assertTrue(is_oom_error(exc))

    def test_detects_cuda_error_code(self):
        exc = RuntimeError("CUDA_ERROR_OUT_OF_MEMORY: alloc failed")
        self.assertTrue(is_oom_error(exc))

    def test_ignores_other_errors(self):
        self.assertFalse(is_oom_error(RuntimeError("file not found")))


if __name__ == "__main__":
    unittest.main()
