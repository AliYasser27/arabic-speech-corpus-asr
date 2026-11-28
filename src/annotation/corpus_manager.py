from __future__ import annotations

import io
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf


SAMPLE_RATE = 16000
FADE_SEC = 0.015  # 15 ms edge fade to avoid clicks on cut boundaries

CORPUS_COLUMNS = [
    "start",
    "end",
    "label",
    "snr",
    "quality",
    "model_A_transcript",
    "model_B_transcript",
    "final_transcript",
    "status",
    "review_status",
    "automatic_status",
    "segment_id",
    "audio_file",
    "changed_by",
    "changed_at",
    "change_log",
]


def _clean_num(val: Any, decimals: int = 3) -> str:
    """Format numeric strings cleanly (e.g. 0.000 -> 0, 37.850 -> 37.85)."""
    try:
        num = round(float(val), decimals)
        if num == 0:
            return "0"
        text = f"{num:.{decimals}f}".rstrip("0").rstrip(".")
        return text or "0"
    except (ValueError, TypeError):
        return str(val or "")


def format_timestamp(seconds: Any) -> str:
    """Format a clip start time as ``MM:SS`` (or ``HH:MM:SS`` past an hour)."""
    try:
        total = max(0, int(round(float(seconds))))
    except (TypeError, ValueError):
        total = 0
    minutes, sec = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{sec:02d}"
    return f"{minutes:02d}:{sec:02d}"


def build_full_transcript(df: pd.DataFrame) -> str:
    """Build one timestamped transcript from the reviewed ``final_transcript`` values."""
    lines: list[str] = []
    for _, row in df.iterrows():
        text = str(row.get("final_transcript", "") or "").strip()
        if not text:
            continue
        lines.append(f"[{format_timestamp(row.get('start', 0))}] {text}")
    return "\n".join(lines) + ("\n" if lines else "")


def is_human_modified_series(df: pd.DataFrame) -> pd.Series:
    """Boolean Series indicating which rows were edited/verified by a human."""
    if len(df) == 0:
        return pd.Series([], dtype=bool)
    auto_col = df.get("automatic_status", pd.Series([""] * len(df), index=df.index))
    by_col = df.get("changed_by", pd.Series([""] * len(df), index=df.index))
    return (auto_col.astype(str).str.strip() == "human_checked") | (
        by_col.astype(str).str.strip() != ""
    )


def _normalize_to_16_columns(
    raw_df: pd.DataFrame,
    video_id: str,
    results_dir: str | Path = "results",
) -> pd.DataFrame:
    """Convert any legacy 32-column corpus DataFrame into the canonical 16-column schema."""
    log_path = Path(results_dir) / video_id / f"{video_id}_audit_log.json"
    events_by_seg: dict[str, list[dict[str, Any]]] = {}
    if log_path.exists():
        try:
            history = json.loads(log_path.read_text(encoding="utf-8"))
            if isinstance(history, list):
                for ev in history:
                    sid = str(ev.get("segment_id", ""))
                    if sid:
                        events_by_seg.setdefault(sid, []).append(ev)
        except json.JSONDecodeError:
            pass

    rows: list[dict[str, str]] = []
    for _, row in raw_df.iterrows():
        seg_id = str(row.get("segment_id", ""))
        events = events_by_seg.get(seg_id, [])
        is_human = (
            str(row.get("human_modified", "")).strip().lower() == "true"
            or str(row.get("automatic_status", "")).strip() == "human_checked"
            or bool(str(row.get("changed_by", "")).strip())
            or bool(events)
        )
        cur_status = str(row.get("status", ""))
        review_status = str(row.get("review_status", "")).strip() or (
            "accepted" if (is_human or cur_status == "accepted") else cur_status
        )
        automatic_status = str(row.get("automatic_status", "")).strip() or (
            "human_checked" if is_human else cur_status
        )

        existing_log = str(row.get("change_log", "")).strip()
        if existing_log and existing_log != "[]":
            changed_by = str(row.get("changed_by", "")).strip()
            changed_at = str(row.get("changed_at", "")).strip()
            change_log = existing_log
        elif events:
            formatted_log = []
            for ev in events:
                raw_changes = ev.get("changes", {})
                before = {
                    k: v.get("old", "")
                    for k, v in raw_changes.items()
                    if isinstance(v, dict)
                }
                after = {
                    k: v.get("new", "")
                    for k, v in raw_changes.items()
                    if isinstance(v, dict)
                }
                formatted_log.append(
                    {
                        "changed_at": ev.get("timestamp", ""),
                        "changed_by": ev.get("reviewed_by", ""),
                        "action": ev.get("action", "update"),
                        "before": before,
                        "after": after,
                    }
                )
            last_ev = formatted_log[-1]
            changed_by = (
                last_ev["changed_by"]
                or str(row.get("changed_by", "")).strip()
                or str(row.get("reviewed_by", "")).strip()
            )
            changed_at = last_ev["changed_at"] or str(row.get("changed_at", "")).strip()
            change_log = json.dumps(formatted_log, ensure_ascii=False)
        elif is_human:
            changed_by = (
                str(row.get("changed_by", "")).strip()
                or str(row.get("reviewed_by", "")).strip()
            )
            changed_at = str(row.get("changed_at", "")).strip()
            change_log = "[]"
        else:
            changed_by = ""
            changed_at = ""
            change_log = "[]"

        label_val = str(row.get("label", "") or row.get("region_label", ""))
        model_a = str(row.get("model_A_transcript", "") or row.get("transcript_a", ""))
        model_b = str(row.get("model_B_transcript", "") or row.get("transcript_b", ""))
        audio_path = str(row.get("audio_file", "") or row.get("segment_path", ""))

        rows.append(
            {
                "start": _clean_num(row.get("start", ""), decimals=3),
                "end": _clean_num(row.get("end", ""), decimals=3),
                "label": label_val,
                "snr": _clean_num(row.get("snr", ""), decimals=2),
                "quality": str(row.get("quality", "")),
                "model_A_transcript": model_a,
                "model_B_transcript": model_b,
                "final_transcript": str(row.get("final_transcript", "")),
                "status": cur_status,
                "review_status": review_status,
                "automatic_status": automatic_status,
                "segment_id": seg_id,
                "audio_file": audio_path,
                "changed_by": changed_by,
                "changed_at": changed_at,
                "change_log": change_log,
            }
        )

    return pd.DataFrame(rows, columns=CORPUS_COLUMNS)


def get_available_videos(results_dir: str | Path = "results") -> list[str]:
    """List video IDs that already have a generated *_corpus.csv file."""
    root = Path(results_dir)
    if not root.exists():
        return []
    videos = []
    for folder in sorted(root.iterdir()):
        if folder.is_dir() and (folder / f"{folder.name}_corpus.csv").exists():
            videos.append(folder.name)
    return videos


def load_video_source_url(
    video_id: str,
    raw_dir: str | Path = "data/raw",
) -> str | None:
    """Read the source URL saved by Step 1; ignore missing/invalid metadata."""
    meta_path = Path(raw_dir) / f"{video_id}_metadata.json"
    if not meta_path.exists():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(data, dict):
        return None
    url = str(data.get("link", "")).strip()
    if url.lower().startswith(("http://", "https://")):
        return url
    return None


def load_corpus(video_id: str, results_dir: str | Path = "results") -> pd.DataFrame:
    """Load corpus CSV in the 16-column format (auto-migrating legacy CSVs if found)."""
    out_dir = Path(results_dir) / video_id
    csv_path = out_dir / f"{video_id}_corpus.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Corpus CSV not found: {csv_path}")

    raw_df = pd.read_csv(
        csv_path,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )

    legacy_review = out_dir / f"{video_id}_review.csv"
    if legacy_review.exists():
        legacy_review.unlink()

    if list(raw_df.columns) != CORPUS_COLUMNS:
        df = _normalize_to_16_columns(raw_df, video_id, results_dir)
        save_corpus(df, video_id, results_dir)
        return df

    return raw_df


def save_corpus(
    df: pd.DataFrame,
    video_id: str,
    results_dir: str | Path = "results",
) -> Path:
    """Save corpus in the exact 16-column format to both <video_id>_corpus.csv and .json."""
    out_dir = Path(results_dir) / video_id
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{video_id}_corpus.csv"
    json_path = out_dir / f"{video_id}_corpus.json"

    legacy_review = out_dir / f"{video_id}_review.csv"
    if legacy_review.exists():
        legacy_review.unlink()

    clean_df = df.reindex(columns=CORPUS_COLUMNS, fill_value="").copy()
    clean_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    json_records: list[dict[str, Any]] = []
    for rec in clean_df.to_dict(orient="records"):
        raw_log = rec.get("change_log", "[]")
        try:
            parsed_log = json.loads(raw_log) if raw_log else []
        except json.JSONDecodeError:
            parsed_log = []
        rec["change_log"] = parsed_log
        json_records.append(rec)

    json_path.write_text(
        json.dumps(json_records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return csv_path


def _record_row_edit(
    df: pd.DataFrame,
    row_idx: int,
    action: str,
    changes: dict[str, tuple[Any, Any]],
    reviewer: str,
) -> None:
    """Update changed_by, changed_at, change_log, and automatic_status on a DataFrame row."""
    now_iso = datetime.now(timezone.utc).isoformat()
    who = reviewer or "anonymous"

    existing_raw = str(df.at[row_idx, "change_log"]).strip()
    try:
        log_list = json.loads(existing_raw) if existing_raw else []
        if not isinstance(log_list, list):
            log_list = []
    except json.JSONDecodeError:
        log_list = []

    if changes or action != "update":
        log_list.append(
            {
                "changed_at": now_iso,
                "changed_by": who,
                "action": action,
                "before": {k: str(old) for k, (old, _) in changes.items()},
                "after": {k: str(new) for k, (_, new) in changes.items()},
            }
        )

    df.at[row_idx, "automatic_status"] = "human_checked"
    df.at[row_idx, "changed_by"] = who
    df.at[row_idx, "changed_at"] = now_iso
    df.at[row_idx, "change_log"] = json.dumps(log_list, ensure_ascii=False)


def log_audit_event(
    video_id: str,
    segment_id: str,
    action: str,
    changes: dict[str, tuple[Any, Any]],
    reviewer: str,
    results_dir: str | Path = "results",
) -> None:
    """Append every human override (old vs. new values) to <video_id>_audit_log.json."""
    if not changes and action == "update":
        return

    log_path = Path(results_dir) / video_id / f"{video_id}_audit_log.json"
    history: list[dict[str, Any]] = []
    if log_path.exists():
        try:
            history = json.loads(log_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            history = []

    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "video_id": video_id,
        "segment_id": segment_id,
        "reviewed_by": reviewer or "anonymous",
        "action": action,
        "changes": {
            field: {"old": str(old), "new": str(new)}
            for field, (old, new) in changes.items()
        },
    }
    history.append(entry)
    log_path.write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _apply_edge_fade(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Apply short linear fade-in/out at segment edges."""
    fade_samples = min(int(FADE_SEC * sr), len(audio) // 2)
    if fade_samples <= 0:
        return audio
    out = audio.copy()
    ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
    out[:fade_samples] *= ramp
    out[-fade_samples:] *= ramp[::-1]
    return out


def _read_master_window(
    video_id: str,
    start_sec: float,
    end_sec: float,
    processed_dir: str | Path,
) -> tuple[np.ndarray, int]:
    """Read [start_sec, end_sec] from the master WAV as mono float32 with edge fades."""
    master_wav = Path(processed_dir) / f"{video_id}.wav"
    if not master_wav.exists():
        raise FileNotFoundError(f"Master WAV not found: {master_wav}")

    info = sf.info(str(master_wav))
    total_dur = info.frames / info.samplerate
    start_sec = max(0.0, min(float(start_sec), total_dur))
    end_sec = max(start_sec + 0.1, min(float(end_sec), total_dur))

    start_frame = int(round(start_sec * info.samplerate))
    end_frame = int(round(end_sec * info.samplerate))
    data, sr = sf.read(
        str(master_wav),
        start=start_frame,
        stop=end_frame,
        dtype="float32",
        always_2d=False,
    )
    if data.ndim > 1:
        data = data.mean(axis=1)

    return _apply_edge_fade(data, sr), sr


def slice_master_audio(
    video_id: str,
    start_sec: float,
    end_sec: float,
    out_wav_path: str | Path,
    processed_dir: str | Path = "data/processed",
) -> float:
    """Slice [start_sec, end_sec] from master 16 kHz WAV and write 16-bit mono PCM."""
    data, sr = _read_master_window(video_id, start_sec, end_sec, processed_dir)
    out_path = Path(out_wav_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), data, sr, subtype="PCM_16")
    return round(len(data) / sr, 3)


def get_segment_audio_bytes(
    video_id: str,
    start_sec: float,
    end_sec: float,
    processed_dir: str | Path = "data/processed",
) -> bytes | None:
    """Render proposed cut bounds to in-memory WAV bytes for a preview player."""
    try:
        data, sr = _read_master_window(video_id, start_sec, end_sec, processed_dir)
    except (FileNotFoundError, RuntimeError):
        return None
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def get_context_audio_bytes(
    video_id: str,
    start_sec: float,
    end_sec: float,
    pad_sec: float = 2.0,
    processed_dir: str | Path = "data/processed",
) -> tuple[bytes | None, float, float]:
    """Read [start - pad_sec, end + pad_sec] into memory to inspect cut boundaries."""
    master_wav = Path(processed_dir) / f"{video_id}.wav"
    if not master_wav.exists():
        return None, start_sec, end_sec

    info = sf.info(str(master_wav))
    total_dur = info.frames / info.samplerate
    ctx_start = max(0.0, float(start_sec) - pad_sec)
    ctx_end = min(total_dur, float(end_sec) + pad_sec)

    data, sr = sf.read(
        str(master_wav),
        start=int(round(ctx_start * info.samplerate)),
        stop=int(round(ctx_end * info.samplerate)),
        dtype="float32",
    )
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue(), round(ctx_start, 2), round(ctx_end, 2)


def get_latest_review_note(row: pd.Series) -> str:
    """Extract the latest review_notes value from a row's change_log, if any."""
    raw = str(row.get("change_log", "")).strip()
    if not raw or raw == "[]":
        return ""
    try:
        entries = json.loads(raw)
        if isinstance(entries, list):
            for ev in reversed(entries):
                after = ev.get("after", {})
                if isinstance(after, dict) and "review_notes" in after:
                    return str(after["review_notes"])
    except json.JSONDecodeError:
        pass
    return ""


def update_segment_row(
    df: pd.DataFrame,
    row_idx: int,
    new_transcript: str,
    new_label: str,
    new_quality: str,
    review_notes: str,
    reviewer: str,
    video_id: str,
) -> pd.DataFrame:
    """Save human transcript and label overrides while preserving model_A/B transcripts."""
    df = df.copy()
    row = df.loc[row_idx]
    changes: dict[str, tuple[Any, Any]] = {}

    if row["final_transcript"] != new_transcript:
        changes["final_transcript"] = (row["final_transcript"], new_transcript)
        df.at[row_idx, "final_transcript"] = new_transcript

    if row["label"] != new_label:
        changes["label"] = (row["label"], new_label)
        df.at[row_idx, "label"] = new_label

    if row["quality"] != new_quality:
        changes["quality"] = (row["quality"], new_quality)
        df.at[row_idx, "quality"] = new_quality

    prev_note = get_latest_review_note(row)
    if prev_note != review_notes:
        changes["review_notes"] = (prev_note, review_notes)

    new_status = "accepted" if new_transcript.strip() else row["status"]
    if row["status"] != new_status:
        changes["status"] = (row["status"], new_status)
        df.at[row_idx, "status"] = new_status

    df.at[row_idx, "review_status"] = (
        "accepted" if new_transcript.strip() else row["review_status"]
    )
    _record_row_edit(df, row_idx, "update", changes, reviewer)
    log_audit_event(video_id, row["segment_id"], "update", changes, reviewer)
    return df


def adjust_segment_bounds(
    df: pd.DataFrame,
    row_idx: int,
    new_start: float,
    new_end: float,
    reviewer: str,
    video_id: str,
) -> pd.DataFrame:
    """Move start/end cut points and re-slice the WAV file."""
    df = df.copy()
    row = df.loc[row_idx]
    old_start, old_end = row["start"], row["end"]

    slice_master_audio(video_id, new_start, new_end, row["audio_file"])
    clean_s = _clean_num(new_start, decimals=3)
    clean_e = _clean_num(new_end, decimals=3)
    df.at[row_idx, "start"] = clean_s
    df.at[row_idx, "end"] = clean_e

    changes = {"start": (old_start, clean_s), "end": (old_end, clean_e)}
    _record_row_edit(df, row_idx, "move_bounds", changes, reviewer)
    log_audit_event(video_id, row["segment_id"], "move_bounds", changes, reviewer)
    return df


def split_segment(
    df: pd.DataFrame,
    row_idx: int,
    split_time: float,
    reviewer: str,
    video_id: str,
) -> pd.DataFrame:
    """Split one segment at split_time into _a and _b clips."""
    row = df.loc[row_idx].copy()
    start_val = float(row["start"])
    end_val = float(row["end"])
    if not (start_val + 0.3 < split_time < end_val - 0.3):
        raise ValueError("Split time must be at least 0.3 s inside segment bounds.")

    base_id = row["segment_id"]
    seg_dir = Path(row["audio_file"]).parent
    changes = {"split_at": (f"{_clean_num(start_val)}-{_clean_num(end_val)}", _clean_num(split_time))}

    row_a = row.copy()
    row_a["segment_id"] = f"{base_id}_a"
    row_a["audio_file"] = (seg_dir / f"{base_id}_a.wav").as_posix()
    slice_master_audio(video_id, start_val, split_time, row_a["audio_file"])
    row_a["end"] = _clean_num(split_time, decimals=3)
    row_a["status"] = "manual_review"
    row_a["review_status"] = "manual_review"

    row_b = row.copy()
    row_b["segment_id"] = f"{base_id}_b"
    row_b["audio_file"] = (seg_dir / f"{base_id}_b.wav").as_posix()
    slice_master_audio(video_id, split_time, end_val, row_b["audio_file"])
    row_b["start"] = _clean_num(split_time, decimals=3)
    row_b["final_transcript"] = ""
    row_b["status"] = "manual_review"
    row_b["review_status"] = "manual_review"

    old_wav = Path(row["audio_file"])
    if old_wav.exists() and old_wav.name != f"{base_id}_a.wav":
        old_wav.unlink()

    before = df.iloc[:row_idx]
    after = df.iloc[row_idx + 1 :]
    out = pd.concat([before, pd.DataFrame([row_a, row_b]), after], ignore_index=True)

    _record_row_edit(out, row_idx, "split", changes, reviewer)
    _record_row_edit(out, row_idx + 1, "split", changes, reviewer)
    log_audit_event(video_id, base_id, "split", changes, reviewer)
    return out


def merge_with_next(
    df: pd.DataFrame,
    row_idx: int,
    reviewer: str,
    video_id: str,
) -> pd.DataFrame:
    """Merge segment at row_idx with the following segment."""
    if row_idx >= len(df) - 1:
        raise ValueError("Cannot merge the last segment.")

    curr = df.loc[row_idx].copy()
    nxt = df.loc[row_idx + 1].copy()

    new_start = min(float(curr["start"]), float(nxt["start"]))
    new_end = max(float(curr["end"]), float(nxt["end"]))
    slice_master_audio(video_id, new_start, new_end, curr["audio_file"])

    curr["start"] = _clean_num(new_start, decimals=3)
    curr["end"] = _clean_num(new_end, decimals=3)
    curr["model_A_transcript"] = f"{curr['model_A_transcript']} {nxt['model_A_transcript']}".strip()
    curr["model_B_transcript"] = f"{curr['model_B_transcript']} {nxt['model_B_transcript']}".strip()
    curr["final_transcript"] = f"{curr['final_transcript']} {nxt['final_transcript']}".strip()
    curr["status"] = "manual_review"
    curr["review_status"] = "manual_review"

    nxt_wav = Path(nxt["audio_file"])
    if nxt_wav.exists():
        nxt_wav.unlink()

    before = df.iloc[:row_idx]
    after = df.iloc[row_idx + 2 :]
    out = pd.concat([before, pd.DataFrame([curr]), after], ignore_index=True)

    changes = {"merged_with": (nxt["segment_id"], curr["segment_id"])}
    _record_row_edit(out, row_idx, "merge", changes, reviewer)
    log_audit_event(video_id, curr["segment_id"], "merge", changes, reviewer)
    return out


def add_custom_segment(
    df: pd.DataFrame,
    start_sec: float,
    end_sec: float,
    label: str,
    transcript: str,
    reviewer: str,
    video_id: str,
) -> pd.DataFrame:
    """Slice a new segment from [start_sec, end_sec] and insert in chronological order."""
    new_id = f"{video_id}_seg_manual_{len(df) + 1:04d}"
    wav_path = Path("data/segments") / video_id / f"{new_id}.wav"
    slice_master_audio(video_id, start_sec, end_sec, wav_path)

    clean_s = _clean_num(start_sec, decimals=3)
    clean_e = _clean_num(end_sec, decimals=3)
    init_status = "accepted" if transcript.strip() else "manual_review"

    new_row = {
        "start": clean_s,
        "end": clean_e,
        "label": label,
        "snr": "0",
        "quality": "clean",
        "model_A_transcript": "",
        "model_B_transcript": "",
        "final_transcript": transcript,
        "status": init_status,
        "review_status": init_status,
        "automatic_status": "human_checked",
        "segment_id": new_id,
        "audio_file": wav_path.as_posix(),
        "changed_by": "",
        "changed_at": "",
        "change_log": "[]",
    }

    out = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    changes = {"bounds": ("none", f"{clean_s}-{clean_e}")}
    _record_row_edit(out, len(out) - 1, "add", changes, reviewer)

    out["_sort_key"] = out["start"].astype(float)
    out = out.sort_values("_sort_key").drop(columns=["_sort_key"]).reset_index(drop=True)

    log_audit_event(video_id, new_id, "add", changes, reviewer)
    return out


def delete_segment(
    df: pd.DataFrame,
    row_idx: int,
    reviewer: str,
    video_id: str,
) -> pd.DataFrame:
    """Remove a segment row and delete its WAV file."""
    row = df.loc[row_idx]
    wav_path = Path(row["audio_file"])
    if wav_path.exists():
        wav_path.unlink()

    out = df.drop(index=row_idx).reset_index(drop=True)
    log_audit_event(
        video_id,
        row["segment_id"],
        "delete",
        {"deleted_segment": (row["segment_id"], "removed")},
        reviewer,
    )
    return out


def load_regions(video_id: str, processed_dir: str | Path = "data/processed") -> list[dict[str, Any]]:
    """Load Step 3 region boundaries from <video_id>_regions.json."""
    reg_path = Path(processed_dir) / f"{video_id}_regions.json"
    if not reg_path.exists():
        return []
    data = json.loads(reg_path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else data.get("regions", [])


def save_regions_and_redraw(
    video_id: str,
    regions: list[dict[str, Any]],
    reviewer: str,
    processed_dir: str | Path = "data/processed",
) -> Path:
    """Save adjusted region borders and re-render the spectrogram image."""
    proc = Path(processed_dir)
    reg_path = proc / f"{video_id}_regions.json"
    reg_path.write_text(json.dumps(regions, ensure_ascii=False, indent=2), encoding="utf-8")

    log_audit_event(
        video_id,
        "regions_timeline",
        "adjust_region_borders",
        {"region_count": ("auto", len(regions))},
        reviewer,
    )

    wav_path = proc / f"{video_id}.wav"
    spec_path = proc / f"{video_id}_spectrogram.png"
    try:
        from src.audio.spectrogram_visualizer import plot_spectrogram_with_regions

        plot_spectrogram_with_regions(str(wav_path), regions, str(spec_path))
    except Exception as exc:
        print(f"[WARNING] Failed to redraw spectrogram: {exc}")
    return spec_path


def export_final_dataset(
    df: pd.DataFrame,
    video_id: str,
    results_dir: str | Path = "results",
    processed_dir: str | Path = "data/processed",
) -> tuple[Path, Path, Path]:
    """Save the corpus CSV/JSON plus a full-audio + timestamped-transcript pair.

    The release lives in ``results/<video_id>/final/`` so an already-processed
    dataset can be exported again from the UI without re-running ASR.
    """
    csv_path = save_corpus(df, video_id, results_dir)
    final_dir = Path(results_dir) / video_id / "final"
    final_dir.mkdir(parents=True, exist_ok=True)

    source_wav = Path(processed_dir) / f"{video_id}.wav"
    if not source_wav.is_file():
        raise FileNotFoundError(
            f"Full audio not found: {source_wav}. Run Steps 1–4 for '{video_id}' first."
        )
    wav_path = final_dir / f"{video_id}.wav"
    shutil.copy2(source_wav, wav_path)

    txt_path = final_dir / f"{video_id}.txt"
    txt_path.write_text(build_full_transcript(df), encoding="utf-8")
    return csv_path, wav_path, txt_path


def compute_report_summary(df: pd.DataFrame, video_id: str) -> dict[str, Any]:
    """Compute Step 7 summary metrics for the project report table."""
    total_segs = len(df)
    if total_segs == 0:
        return {}

    starts = pd.to_numeric(df["start"], errors="coerce").fillna(0.0)
    ends = pd.to_numeric(df["end"], errors="coerce").fillna(0.0)
    durations = (ends - starts).clip(lower=0.0)
    snrs = pd.to_numeric(df["snr"], errors="coerce").dropna()

    speech_min = durations[df["label"] == "speech"].sum() / 60.0
    music_min = durations[df["label"] == "music"].sum() / 60.0
    mixed_min = durations[df["label"] == "mixed"].sum() / 60.0

    human_mask = is_human_modified_series(df)
    human_count = int(human_mask.sum())
    accepted_auto = int(((df["status"] == "accepted") & (~human_mask)).sum())
    difficult_count = int((df["status"] == "difficult").sum())
    pending_count = int((df["status"] == "manual_review").sum())

    return {
        "Video ID": video_id,
        "Segments": total_segs,
        "Speech (min)": round(speech_min, 2),
        "Music (min)": round(music_min, 2),
        "Mixed (min)": round(mixed_min, 2),
        "Mean SNR (dB)": round(float(snrs.mean()), 2) if len(snrs) else 0.0,
        "Auto-Accepted (%)": round(100.0 * accepted_auto / total_segs, 1),
        "Chosen by Hand (%)": round(100.0 * human_count / total_segs, 1),
        "Difficult (%)": round(100.0 * difficult_count / total_segs, 1),
        "Pending Review": pending_count,
    }


def build_corpus_zip(
    video_id: str,
    results_dir: str | Path = "results",
    segments_dir: str | Path = "data/segments",
) -> bytes:
    """
    Package the complete labelled corpus release into a standalone in-memory ZIP archive.

    Includes:
      - results/<video_id>/<video_id>_corpus.csv (16-column canonical CSV)
      - results/<video_id>/<video_id>_corpus.json (16-field canonical JSON)
      - results/<video_id>/<video_id>_audit_log.json (if present)
      - results/<video_id>/final/<video_id>.wav + .txt (if exported)
      - All .wav audio clips from data/segments/<video_id>/
    """
    buf = io.BytesIO()
    res_dir = Path(results_dir) / video_id
    seg_dir = Path(segments_dir) / video_id

    csv_file = res_dir / f"{video_id}_corpus.csv"
    if csv_file.exists():
        # Ensure CSV and JSON on disk are in the canonical 16-column format
        load_corpus(video_id, results_dir)

    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        if csv_file.exists():
            zf.write(csv_file, arcname=f"{video_id}/{csv_file.name}")

        json_file = res_dir / f"{video_id}_corpus.json"
        if json_file.exists():
            zf.write(json_file, arcname=f"{video_id}/{json_file.name}")

        audit_file = res_dir / f"{video_id}_audit_log.json"
        if audit_file.exists():
            zf.write(audit_file, arcname=f"{video_id}/{audit_file.name}")

        final_dir = res_dir / "final"
        if final_dir.exists():
            for p in sorted(final_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in (".wav", ".txt"):
                    zf.write(p, arcname=f"{video_id}/final/{p.name}")

        if seg_dir.exists():
            for p in sorted(seg_dir.iterdir()):
                if p.is_file() and p.suffix.lower() == ".wav":
                    zf.write(p, arcname=f"{video_id}/segments/{p.name}")

    return buf.getvalue()