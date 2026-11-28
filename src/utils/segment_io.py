"""
Shared I/O helpers for the labelled-corpus data structure (Steps 5–8).

These helpers read Student 1's segment manifest and write the enriched corpus
that Student 3's annotation app consumes.  They are intentionally dependency
free (stdlib only) so the app can reuse them.

Handoff contract
----------------
Input  (Student 1): ``data/processed/<video_id>_segments.json``
    list of ``{segment_id, video_id, segment_path, start, end, duration,
    region_label, region_confidence}``

Output (Student 2): ``results/<video_id>/<video_id>_corpus.csv`` and
``.json`` — same list plus SNR and ASR fields (see :data:`CSV_COLUMNS`).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

#: Column order of the per-video CSV.  ``None`` = value missing.
CSV_COLUMNS: List[str] = [
    # --- Student 1: segment identity / boundaries -------------------------
    "segment_id",
    "video_id",
    "segment_path",
    "start",
    "end",
    "duration",
    "region_label",
    "region_confidence",
    # --- Student 2: Step 5 SNR -------------------------------------------
    "snr",
    "snr_energy_db",
    "snr_wada_db",
    "snr_threshold_db",
    "snr_aggregation",
    "quality",
    # --- Student 2: Step 6 ASR + agreement -------------------------------
    "transcript_a",
    "transcript_b",
    "transcript_a_normalized",
    "transcript_b_normalized",
    "wer",
    "cer",
    "word_diff_count",
    "final_transcript",
    "status",
    "decision_reason",
    "asr_a_model",
    "asr_b_model",
    # --- Human-in-the-loop audit trail (Step 8) --------------------------
    "annotation_source",
    "human_modified",
    "reviewed_by",
    "review_notes",
    # --- Diagnostics ------------------------------------------------------
    "asr_a_error",
    "asr_b_error",
]

#: Fields that must be present (not necessarily non-empty) for a record to be
#: considered already processed during a resumed run.
_SNR_FIELDS = ("snr", "quality")
_ASR_FIELDS = ("transcript_a", "transcript_b")
_STATUS_VALUES = ("accepted", "manual_review", "difficult")


def load_segment_manifest(manifest_path: str | Path) -> List[Dict[str, Any]]:
    """Load Student 1's ``<video_id>_segments.json`` manifest."""
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Segment manifest not found: {path}. Run Student 1's "
            f"run_audio_pipeline.py first (Steps 1–4)."
        )
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}, got {type(data).__name__}.")
    return data


def resolve_segment_path(
    record: Dict[str, Any],
    segments_root: str | Path = "data/segments",
) -> Path:
    """
    Resolve a segment's audio path.

    The manifest stores repo-relative POSIX paths, so running from the repo root
    works directly.  As a fallback (e.g. after moving ``data/``), the file is
    looked up as ``<segments_root>/<video_id>/<basename>``.
    """
    raw = record.get("segment_path") or ""
    candidate = Path(raw)
    if candidate.is_file():
        return candidate

    fallback = Path(segments_root) / str(record.get("video_id", "")) / candidate.name
    if fallback.is_file():
        return fallback

    raise FileNotFoundError(
        f"Segment audio not found for {record.get('segment_id')!r}: "
        f"tried '{candidate}' and '{fallback}'."
    )


def _coerce(row: Dict[str, Any]) -> Dict[str, Any]:
    """Convert CSV strings back to numbers/booleans where obvious."""
    numeric = {
        "start", "end", "duration", "region_confidence",
        "snr", "snr_energy_db", "snr_wada_db", "snr_threshold_db",
        "wer", "cer", "word_diff_count",
    }
    out: Dict[str, Any] = dict(row)
    for key in numeric:
        value = out.get(key)
        if value not in (None, ""):
            try:
                out[key] = float(value)
            except ValueError:
                pass
    if str(out.get("human_modified", "")).lower() in ("true", "false"):
        out["human_modified"] = str(out["human_modified"]).lower() == "true"
    return out


def load_existing_records(csv_path: str | Path) -> Dict[str, Dict[str, Any]]:
    """Load a previously written corpus CSV, keyed by ``segment_id``."""
    path = Path(csv_path)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return {row["segment_id"]: _coerce(row) for row in reader if row.get("segment_id")}


def is_record_complete(
    record: Dict[str, Any],
    require_snr: bool = True,
    require_asr: bool = True,
) -> bool:
    """True when ``record`` already has the fields for the stages being run."""
    if require_snr and not all(record.get(field) not in (None, "") for field in _SNR_FIELDS):
        return False
    if require_asr:
        if record.get("status") not in _STATUS_VALUES:
            return False
        if not all(field in record for field in _ASR_FIELDS):
            return False
    return True


def write_corpus_json(records: Iterable[Dict[str, Any]], json_path: str | Path) -> Path:
    """Write the enriched corpus as a JSON list (drop-in for Student 3)."""
    path = Path(json_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(list(records), f, ensure_ascii=False, indent=2)
    return path


def write_corpus_csv(records: Iterable[Dict[str, Any]], csv_path: str | Path) -> Path:
    """
    Write the enriched corpus as CSV.

    Uses ``utf-8-sig`` so Arabic transcripts open correctly in Excel, and keeps
    a stable column order (:data:`CSV_COLUMNS`) plus any extra keys appended.
    """
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = [dict(record) for record in records]
    columns = list(CSV_COLUMNS)
    extras: List[str] = []
    for row in rows:
        for key in row:
            if key not in columns and key not in extras:
                extras.append(key)
    columns.extend(extras)

    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in columns})
    return path


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def build_output_paths(
    video_id: str,
    results_root: str | Path = "results",
    output_dir: Optional[str | Path] = None,
) -> tuple[Path, Path]:
    """Return ``(csv_path, json_path)`` for a video's corpus outputs."""
    directory = Path(output_dir) if output_dir else Path(results_root) / video_id
    return directory / f"{video_id}_corpus.csv", directory / f"{video_id}_corpus.json"
