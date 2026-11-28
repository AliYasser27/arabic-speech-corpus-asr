"""Shared helpers used across Student 1–3 modules."""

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
from src.utils.segment_io import (
    CSV_COLUMNS,
    build_output_paths,
    is_record_complete,
    load_existing_records,
    load_segment_manifest,
    resolve_segment_path,
    write_corpus_csv,
    write_corpus_json,
)

__all__ = [
    "CSV_COLUMNS",
    "build_output_paths",
    "cuda_available",
    "default_torch_dtype",
    "device_label",
    "is_low_vram",
    "is_oom_error",
    "is_record_complete",
    "load_existing_records",
    "load_segment_manifest",
    "prepare_windows_cuda_dlls",
    "release_cuda_memory",
    "resolve_device",
    "resolve_segment_path",
    "vram_total_gb",
    "whisper_compute_type",
    "write_corpus_csv",
    "write_corpus_json",
]
