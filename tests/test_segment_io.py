"""Unit tests for the shared corpus I/O helpers (handoff to Steps 7–8)."""

import json
import tempfile
import unittest
from pathlib import Path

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


def _record(segment_id: str = "vid_001_seg_0001") -> dict:
    return {
        "segment_id": segment_id,
        "video_id": "vid_001",
        "segment_path": f"data/segments/vid_001/{segment_id}.wav",
        "start": 12.45,
        "end": 21.8,
        "duration": 9.35,
        "region_label": "speech",
        "region_confidence": 0.9142,
        "snr": 22.4,
        "snr_energy_db": 24.1,
        "snr_wada_db": 20.7,
        "snr_threshold_db": 20.0,
        "quality": "clean",
        "transcript_a": "مرحبا بالعالم",
        "transcript_b": "مرحبا يا عالم",
        "transcript_a_normalized": "مرحبا بالعالم",
        "transcript_b_normalized": "مرحبا يا عالم",
        "wer": 0.3333,
        "cer": 0.1538,
        "word_diff_count": 2,
        "final_transcript": "",
        "status": "manual_review",
        "decision_reason": "few_word_differences",
        "asr_a_model": "faster-whisper/large-v3",
        "asr_b_model": "transformers/NAMAA-Space/cohere-transcribe-arabic-07-2026-int8@ar",
        "annotation_source": "auto",
        "human_modified": False,
        "reviewed_by": "",
        "review_notes": "",
        "asr_a_error": "",
        "asr_b_error": "",
    }


class TestCorpusIO(unittest.TestCase):
    def test_csv_json_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "vid_001_corpus.csv"
            json_path = Path(tmp) / "vid_001_corpus.json"

            write_corpus_csv([_record()], csv_path)
            write_corpus_json([_record()], json_path)

            with open(json_path, encoding="utf-8") as f:
                self.assertEqual(json.load(f)[0]["transcript_a"], "مرحبا بالعالم")

            loaded = load_existing_records(csv_path)
            self.assertIn("vid_001_seg_0001", loaded)
            row = loaded["vid_001_seg_0001"]
            self.assertEqual(row["transcript_a"], "مرحبا بالعالم")
            self.assertAlmostEqual(row["snr"], 22.4)
            self.assertEqual(row["status"], "manual_review")
            self.assertFalse(row["human_modified"])

    def test_csv_uses_stable_columns_and_utf8_bom(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "corpus.csv"
            write_corpus_csv([_record()], csv_path)
            header = csv_path.read_text(encoding="utf-8-sig").splitlines()[0]
            for column in CSV_COLUMNS:
                self.assertIn(column, header.split(","))
            self.assertTrue(csv_path.read_bytes().startswith(b"\xef\xbb\xbf"))

    def test_completeness_checks(self):
        record = _record()
        self.assertTrue(is_record_complete(record))
        del record["status"]
        self.assertFalse(is_record_complete(record, require_asr=True))
        self.assertTrue(is_record_complete(record, require_asr=False))
        del record["snr"]
        self.assertFalse(is_record_complete(record, require_snr=True, require_asr=False))

    def test_empty_status_is_not_complete(self):
        """Rows from an SNR-only run must not be skipped by a later ASR run."""
        record = _record()
        record["status"] = ""
        record["transcript_a"] = ""
        record["transcript_b"] = ""
        self.assertFalse(is_record_complete(record, require_asr=True))
        self.assertTrue(is_record_complete(record, require_snr=True, require_asr=False))

    def test_build_output_paths(self):
        csv_path, json_path = build_output_paths("video_1")
        self.assertEqual(csv_path, Path("results/video_1/video_1_corpus.csv"))
        self.assertEqual(json_path, Path("results/video_1/video_1_corpus.json"))

        csv_path, _ = build_output_paths("video_1", output_dir="/tmp/out")
        self.assertEqual(csv_path, Path("/tmp/out/video_1_corpus.csv"))

    def test_load_segment_manifest_missing(self):
        with self.assertRaises(FileNotFoundError):
            load_segment_manifest("does/not/exist.json")

    def test_resolve_segment_path_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            segments_root = Path(tmp) / "segments"
            target = segments_root / "vid_001" / "vid_001_seg_0001.wav"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"RIFF")

            record = {"segment_id": "vid_001_seg_0001", "video_id": "vid_001",
                      "segment_path": "./data/segments/vid_001/vid_001_seg_0001.wav"}
            self.assertEqual(resolve_segment_path(record, segments_root=segments_root), target)


if __name__ == "__main__":
    unittest.main()
