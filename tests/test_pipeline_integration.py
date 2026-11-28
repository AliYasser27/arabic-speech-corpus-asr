"""
Integration test for the Steps 5–6 orchestrator.

Heavy ASR back-ends are replaced by fake transcribers so the full
SNR → ASR → agreement → CSV/JSON path runs without torch / faster-whisper.
"""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

import run_snr_asr_pipeline as pipeline
from run_snr_asr_pipeline import process_video

SR = 16000


class FakeTranscriber:
    name = "fake"

    def __init__(self, texts):
        self._texts = list(texts)
        self._index = 0

    def transcribe(self, audio, sr=None):
        text = self._texts[min(self._index, len(self._texts) - 1)]
        self._index += 1
        return {"text": text, "language": "ar", "language_probability": 1.0,
                "model": f"fake/{self.name}"}


class FailingTranscriber:
    """Simulates an engine that keeps failing (e.g. fatal CUDA error)."""

    name = "failing"

    def __init__(self):
        self.calls = 0

    def transcribe(self, audio, sr=None):
        self.calls += 1
        raise RuntimeError("CUDA failed with error out of memory")


class TestPipelineIntegration(unittest.TestCase):
    def _make_fixture(self, root: Path, snr_levels=(35.0, 5.0)):
        rng = np.random.default_rng(3)
        manifest = []
        seg_dir = root / "segments" / "vid_int"
        seg_dir.mkdir(parents=True)
        for index, snr_db in enumerate(snr_levels, start=1):
            t = np.arange(int(5 * SR)) / SR
            envelope = 0.5 * (1 - np.cos(2 * np.pi * 3.5 * t)) ** 1.5 + 0.05
            speech = envelope * sum(np.sin(2 * np.pi * f * t) for f in (150, 300, 600)) / 3
            speech /= np.sqrt(np.mean(speech ** 2))
            noise = rng.normal(size=t.size)
            noise /= np.sqrt(np.mean(noise ** 2))
            audio = (speech + noise * 10 ** (-snr_db / 20)) * 0.1
            segment_id = f"vid_int_seg_{index:04d}"
            wav_path = seg_dir / f"{segment_id}.wav"
            sf.write(wav_path, audio.astype(np.float32), SR, subtype="PCM_16")
            manifest.append({
                "segment_id": segment_id, "video_id": "vid_int",
                "segment_path": str(wav_path), "start": (index - 1) * 5.0,
                "end": index * 5.0, "duration": 5.0,
                "region_label": "speech", "region_confidence": 0.9,
            })

        manifest_path = root / "vid_int_segments.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        return manifest_path

    def test_end_to_end_with_fake_asr(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = self._make_fixture(root)
            output_dir = root / "results"

            whisper = FakeTranscriber([
                "مرحبا بالعالم هذا نص متفق عليه",
                "نص اول مختلف تماما عن الثاني",
            ])
            cohere = FakeTranscriber([
                "مرحبا بالعالم هذا نص متفق عليه",
                "شيء اخر لا علاقة له بالنص",
            ])

            summary = process_video(
                video_id="vid_int",
                manifest_path=str(manifest_path),
                output_dir=str(output_dir),
                snr_threshold=10.0,  # synthetic fixture: WADA underestimates clean clips
                whisper=whisper,
                cohere=cohere,
            )

            self.assertEqual(summary["segments"], 2)
            self.assertEqual(summary["clean"], 1)
            self.assertEqual(summary["noisy"], 1)

            csv_path = Path(summary["csv_path"])
            json_path = Path(summary["json_path"])
            self.assertTrue(csv_path.exists())
            self.assertTrue(json_path.exists())

            with open(csv_path, encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["status"], "accepted")
            self.assertEqual(rows[0]["final_transcript"], "مرحبا بالعالم هذا نص متفق عليه")
            self.assertEqual(rows[1]["status"], "difficult")
            self.assertEqual(rows[1]["final_transcript"], "")
            self.assertEqual(rows[0]["quality"], "clean")
            self.assertEqual(rows[1]["quality"], "noisy")

            self.assertFalse(
                list((root / "segments" / "vid_int").glob("*.txt")),
                "Steps 5-6 must not write per-segment .txt files",
            )

            with open(json_path, encoding="utf-8") as f:
                records = json.load(f)
            self.assertEqual(records[0]["annotation_source"], "auto")
            self.assertFalse(records[0]["human_modified"])

            # Re-running with resume must reuse both rows instead of recomputing.
            summary_resume = process_video(
                video_id="vid_int",
                manifest_path=str(manifest_path),
                output_dir=str(output_dir),
                snr_threshold=10.0,  # synthetic fixture: WADA underestimates clean clips
                whisper=whisper,
                cohere=cohere,
            )
            self.assertEqual(summary_resume["reused_from_csv"], 2)

    def test_failed_engine_is_recorded_and_retried_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = self._make_fixture(root)
            output_dir = root / "results"

            failing = FailingTranscriber()
            cohere = FakeTranscriber(["نص اخر تماما لا علاقه", "نص اخر تماما لا علاقه"])

            summary = process_video(
                video_id="vid_int",
                manifest_path=str(manifest_path),
                output_dir=str(output_dir),
                snr_threshold=10.0,
                whisper=failing,
                cohere=cohere,
            )
            self.assertEqual(failing.calls, 2)   # one attempt per segment

            with open(summary["csv_path"], encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                self.assertIn("out of memory", row["asr_a_error"])
                self.assertEqual(row["asr_a_model"], "")
                self.assertEqual(row["transcript_a"], "")
                self.assertEqual(row["status"], "difficult")

            # A resumed run must retry the failed engine instead of reusing it.
            process_video(
                video_id="vid_int",
                manifest_path=str(manifest_path),
                output_dir=str(output_dir),
                snr_threshold=10.0,
                whisper=failing,
                cohere=cohere,
            )
            self.assertEqual(failing.calls, 4)   # two more attempts
            self.assertEqual(cohere._index, 2)      # Cohere results were reused

    def test_silently_empty_cached_rows_are_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = self._make_fixture(root)
            output_dir = root / "results"

            first_whisper = FakeTranscriber([""])
            first_cohere = FakeTranscriber([""])
            first = process_video(
                video_id="vid_int",
                manifest_path=str(manifest_path),
                output_dir=str(output_dir),
                snr_threshold=10.0,
                whisper=first_whisper,
                cohere=first_cohere,
            )

            # No exception is recorded, but the run must still be flagged.
            self.assertTrue(first["all_transcripts_empty"])
            self.assertEqual(first["empty_transcripts"], 2)
            self.assertEqual(first["asr_failures"], 0)
            self.assertEqual(first["reused_from_csv"], 0)

            with open(first["csv_path"], encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                self.assertEqual(row["decision_reason"], "empty_transcripts")
                self.assertEqual(row["final_transcript"], "")
                self.assertEqual(row["status"], "difficult")

            # The stale empty rows must be re-transcribed, not replayed forever.
            whisper = FakeTranscriber(["نص عربي صحيح ومتفق عليه"])
            cohere = FakeTranscriber(["نص عربي صحيح ومتفق عليه"])
            resumed = process_video(
                video_id="vid_int",
                manifest_path=str(manifest_path),
                output_dir=str(output_dir),
                snr_threshold=10.0,
                whisper=whisper,
                cohere=cohere,
            )
            self.assertEqual(whisper._index, 2)
            self.assertEqual(cohere._index, 2)
            self.assertFalse(resumed["all_transcripts_empty"])
            self.assertEqual(resumed["empty_transcripts"], 0)
            self.assertEqual(resumed["reused_from_csv"], 0)

            with open(resumed["csv_path"], encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertTrue(all(row["transcript_a"] for row in rows))
            self.assertTrue(all(row["transcript_b"] for row in rows))

    def test_one_silently_empty_engine_is_retried_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = self._make_fixture(root)
            output_dir = root / "results"
            text = "نص عربي طويل مختلف تماما عن النص الاخر"

            first = process_video(
                video_id="vid_int",
                manifest_path=str(manifest_path),
                output_dir=str(output_dir),
                snr_threshold=10.0,
                whisper=FakeTranscriber([text]),
                cohere=FakeTranscriber([""]),
            )
            self.assertFalse(first["all_transcripts_empty"])
            self.assertEqual(first["empty_transcripts_a"], 0)
            self.assertEqual(first["empty_transcripts_b"], 2)
            self.assertEqual(first["asr_failures"], 0)

            # Whisper already has usable text; only the empty Cohere pass reruns.
            whisper = FakeTranscriber([text])
            cohere = FakeTranscriber([text])
            resumed = process_video(
                video_id="vid_int",
                manifest_path=str(manifest_path),
                output_dir=str(output_dir),
                snr_threshold=10.0,
                whisper=whisper,
                cohere=cohere,
            )
            self.assertEqual(whisper._index, 0)
            self.assertEqual(cohere._index, 2)
            self.assertEqual(resumed["empty_transcripts"], 0)

    def test_main_fails_when_all_asr_transcripts_are_empty(self):
        summary = {"video_id": "vid_int", "all_transcripts_empty": True}
        argv = ["run_snr_asr_pipeline.py", "--video-id", "vid_int", "--skip-asr"]

        with patch.object(sys, "argv", argv), patch.object(
            pipeline, "process_video", return_value=summary
        ):
            with self.assertRaises(SystemExit) as raised:
                pipeline.main()

        self.assertEqual(raised.exception.code, pipeline.ALL_EMPTY_ASR_EXIT_CODE)

    def test_allow_empty_asr_suppresses_the_failure_gate(self):
        summary = {"video_id": "vid_int", "all_transcripts_empty": True}
        argv = [
            "run_snr_asr_pipeline.py", "--video-id", "vid_int",
            "--skip-asr", "--allow-empty-asr",
        ]

        with patch.object(sys, "argv", argv), patch.object(
            pipeline, "process_video", return_value=summary
        ) as process:
            pipeline.main()

        self.assertTrue(process.call_args.kwargs["allow_empty_asr"])


if __name__ == "__main__":
    unittest.main()
