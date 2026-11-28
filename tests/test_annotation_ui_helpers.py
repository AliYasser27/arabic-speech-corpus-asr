"""Tests for pure Streamlit UI helpers (no Streamlit import required)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from src.annotation.corpus_manager import (
    build_full_transcript,
    export_final_dataset,
    format_timestamp,
    get_segment_audio_bytes,
    load_video_source_url,
)
from src.annotation.ui_helpers import audio_widget_key, parse_pipeline_progress, state_key


class TestProgressParsing(unittest.TestCase):
    def test_yt_dlp_percent_maps_into_step_one(self):
        parsed = parse_pipeline_progress("[download]  50.0% of 10.00MiB")
        self.assertIsNotNone(parsed)
        pct, message = parsed
        self.assertAlmostEqual(pct, 22.5)
        self.assertIn("50%", message)

    def test_download_speed_is_included_in_message(self):
        parsed = parse_pipeline_progress(
            "[download]  50.0% of 10.00MiB at  3.42MiB/s ETA 00:05"
        )
        self.assertIsNotNone(parsed)
        pct, message = parsed
        self.assertAlmostEqual(pct, 22.5)
        self.assertEqual(message, "Downloading video — 50% · 3.42MiB/s")

    def test_unknown_download_speed_is_kept(self):
        parsed = parse_pipeline_progress(
            "[download]  10.0% of 10.00MiB at  Unknown B/s ETA Unknown"
        )
        self.assertIsNotNone(parsed)
        self.assertIn("Unknown B/s", parsed[1])

    def test_explicit_progress_and_steps(self):
        self.assertEqual(parse_pipeline_progress("[PROGRESS] 12.5 | SNR done"), (12.5, "SNR done"))
        pct, message = parse_pipeline_progress("[Step 2/4] Extracting 16 kHz mono WAV audio...")
        self.assertEqual(pct, 45.0)
        self.assertIn("Step 2/4", message)

    def test_complete_and_noise(self):
        self.assertEqual(parse_pipeline_progress("[PIPELINE COMPLETE] video_1")[0], 100.0)
        self.assertIsNone(parse_pipeline_progress("random log line"))
        self.assertIsNone(parse_pipeline_progress("   "))


class TestWidgetKeys(unittest.TestCase):
    def test_audio_key_changes_with_payload(self):
        first = audio_widget_key("primary", "seg_0001", b"audio-one")
        second = audio_widget_key("primary", "seg_0001", b"audio-two")
        self.assertNotEqual(first, second)
        self.assertEqual(
            first, audio_widget_key("primary", "seg_0001", b"audio-one")
        )

    def test_audio_key_changes_with_file_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.wav"
            path.write_bytes(b"abc")
            first = audio_widget_key("primary", "seg_0001", path)
            path.write_bytes(b"abcdef")
            second = audio_widget_key("primary", "seg_0001", path)
            self.assertNotEqual(first, second)

    def test_state_key_is_namespaced(self):
        self.assertEqual(
            state_key("video_1", "seg_0001", "new_start"),
            "studio::video_1::seg_0001::new_start",
        )


class TestFullTranscriptExport(unittest.TestCase):
    def test_timestamp_format(self):
        self.assertEqual(format_timestamp(9.4), "00:09")
        self.assertEqual(format_timestamp(65), "01:05")
        self.assertEqual(format_timestamp(3661), "01:01:01")
        self.assertEqual(format_timestamp("bad"), "00:00")

    def test_build_full_transcript_uses_only_final_with_timestamps(self):
        df = pd.DataFrame({
            "start": ["0.0", "62.5", "125.0"],
            "final_transcript": ["أول نص", "  ", "ثالث نص"],
            "model_A_transcript": ["ignore", "ignore", "ignore"],
        })
        self.assertEqual(
            build_full_transcript(df),
            "[00:00] أول نص\n[02:05] ثالث نص\n",
        )

    def test_export_writes_full_audio_and_txt_in_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = root / "data" / "processed"
            processed.mkdir(parents=True)
            sf.write(str(processed / "vid_1.wav"), np.zeros(16000, dtype="float32"), 16000)

            df = pd.DataFrame({
                "start": ["0", "10"],
                "final_transcript": ["مرحبا", "شكرا"],
            })
            csv_path, wav_path, txt_path = export_final_dataset(
                df, "vid_1", results_dir=root / "results", processed_dir=processed
            )

            self.assertEqual(wav_path, root / "results" / "vid_1" / "final" / "vid_1.wav")
            self.assertEqual(txt_path, root / "results" / "vid_1" / "final" / "vid_1.txt")
            self.assertTrue(csv_path.exists())
            self.assertTrue(wav_path.exists())
            self.assertEqual(
                txt_path.read_text(encoding="utf-8"),
                "[00:00] مرحبا\n[00:10] شكرا\n",
            )
            self.assertFalse(
                list((root / "results" / "vid_1").glob("*.txt")),
                "per-segment .txt files should no longer be written",
            )


class TestDatasetSourceLink(unittest.TestCase):
    def test_reads_link_from_step_one_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            (raw / "vid_1_metadata.json").write_text(
                json.dumps({"link": "https://youtube.com/watch?v=abc"}), encoding="utf-8"
            )
            self.assertEqual(
                load_video_source_url("vid_1", raw_dir=raw),
                "https://youtube.com/watch?v=abc",
            )

    def test_missing_or_invalid_metadata_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            self.assertIsNone(load_video_source_url("missing", raw_dir=raw))
            (raw / "vid_2_metadata.json").write_text("not json", encoding="utf-8")
            self.assertIsNone(load_video_source_url("vid_2", raw_dir=raw))
            (raw / "vid_3_metadata.json").write_text(
                json.dumps({"link": "ftp://example.com"}), encoding="utf-8"
            )
            self.assertIsNone(load_video_source_url("vid_3", raw_dir=raw))


class TestSegmentPreviewBytes(unittest.TestCase):
    def test_preview_bytes_are_readable_wav(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            master = tmp_path / "vid.wav"
            sf.write(str(master), np.zeros(16000, dtype="float32"), 16000)

            payload = get_segment_audio_bytes("vid", 0.0, 0.5, processed_dir=tmp_path)
            self.assertIsNotNone(payload)
            audio, sr = sf.read(io.BytesIO(payload))
            self.assertEqual(sr, 16000)
            self.assertEqual(len(audio), 8000)

    def test_missing_master_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(
                get_segment_audio_bytes("missing", 0.0, 1.0, processed_dir=tmp)
            )


if __name__ == "__main__":
    unittest.main()
