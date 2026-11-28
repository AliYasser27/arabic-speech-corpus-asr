"""
Master Orchestrator for Student 2 Pipeline (Steps 5–6):

5. Compute two SNR estimates per segment (energy-based + WADA-SNR) and label
   every segment ``clean`` / ``noisy`` (default threshold: 20 dB).
6. Transcribe every speech segment with two ASR systems (Whisper large-v3 via
   faster-whisper and Cohere Arabic INT8 via transformers/bitsandbytes),
   normalize the Arabic text, compare the
   transcripts with jiwer and assign the corpus status
   (``accepted`` / ``manual_review`` / ``difficult``).

VRAM-safe design (target: 4 GB GTX 1650)
---------------------------------------
The stages run **sequentially** and only one model is resident at a time:

    1. SNR          -> NumPy only (no GPU)
    2. Whisper pass -> load Whisper, transcribe all pending segments, unload
    3. Engine B pass -> load Cohere INT8, transcribe all pending segments, unload
    4. Agreement    -> pure Python/jiwer, writes the final corpus

Each model is released with ``gc.collect()`` + ``torch.cuda.empty_cache()``
before the next one loads, so Whisper and engine B never share VRAM. A run that is
interrupted during any pass can be resumed: completed segments are reused from
the CSV, and an engine is only loaded if some segment still needs it.

Input  : Student 1's ``data/processed/<video_id>_segments.json`` + segment WAVs.
Output : ``results/<video_id>/<video_id>_corpus.csv`` (primary handoff to the
         annotation app) and ``.json`` (same records, structured).

Usage:
    python run_snr_asr_pipeline.py --video-id video_1
    python run_snr_asr_pipeline.py --video-id video_1 --skip-asr        # SNR only
    python run_snr_asr_pipeline.py --video-id video_1 --limit 20        # smoke test
    python run_snr_asr_pipeline.py --video-id video_1 --resume          # continue
    python run_snr_asr_pipeline.py --video-id video_1 --overwrite       # after fixing ASR
"""

from __future__ import annotations

import argparse
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.snr.snr_estimator import (
    DEFAULT_AGGREGATION,
    DEFAULT_CLEAN_THRESHOLD_DB,
    estimate_segment_snr,
    load_mono_audio,
)
from src.asr.agreement import (
    ACCEPTED,
    DIFFICULT,
    MANUAL_REVIEW,
    _safe_wer_cer,
    _word_diff_count,
    compare_transcripts,
)
from src.asr.transcribers import (
    DEFAULT_ASR_B_LANGUAGE,
    DEFAULT_COHERE_MODEL,
    DEFAULT_WHISPER_MODEL,
    CohereTranscriber,
    WhisperTranscriber,
)
from src.utils.device import (
    device_label,
    is_low_vram,
    release_cuda_memory,
    resolve_device,
    whisper_compute_type as select_whisper_compute_type,
)
from src.utils.segment_io import (
    build_output_paths,
    is_record_complete,
    load_existing_records,
    load_segment_manifest,
    resolve_segment_path,
    write_corpus_csv,
    write_corpus_json,
)

#: (transcript field, model-provenance field, error field) per ASR engine.
_ENGINE_FIELDS = {
    "whisper": ("transcript_a", "asr_a_model", "asr_a_error"),
    "cohere": ("transcript_b", "asr_b_model", "asr_b_error"),
}

#: Exit code used by the CLI when every ASR transcript came back empty. This is
#: a failure, not a valid corpus, and must not be mistaken for "[COMPLETE]".
ALL_EMPTY_ASR_EXIT_CODE = 2


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _stage_done(record: Dict[str, Any], key: str) -> bool:
    return record.get(key) not in (None, "")


def _has_text(record: Dict[str, Any], key: str) -> bool:
    """True when ``record[key]`` contains non-whitespace text."""
    return bool(str(record.get(key) or "").strip())


def _needs_asr_retry(
    record: Dict[str, Any],
    engine_kind: str,
    *,
    retry_empty: bool = True,
) -> bool:
    """
    True when a cached row must be re-transcribed by ``engine_kind``.

    A missing model id or a recorded error means the engine never finished.
    A non-empty model id with empty text means the engine "finished" but
    produced nothing; treating that as done is what replayed a broken run
    forever from the CSV cache (the Windows field-fix failure).

    ``retry_empty=False`` is the explicit escape hatch used with
    ``--allow-empty-asr``: genuinely silent corpora are not retried forever.
    """
    text_key, model_key, error_key = _ENGINE_FIELDS[engine_kind]
    if not _stage_done(record, model_key) or _stage_done(record, error_key):
        return True
    return retry_empty and not _has_text(record, text_key)


def _record_is_reusable(
    previous: Dict[str, Any],
    *,
    require_snr: bool,
    require_asr: bool,
    retry_empty: bool,
) -> bool:
    """Whether a cached row can honestly be reported as ``reused``."""
    if not is_record_complete(previous, require_snr=require_snr, require_asr=require_asr):
        return False
    if require_asr and any(
        _needs_asr_retry(previous, kind, retry_empty=retry_empty)
        for kind in _ENGINE_FIELDS
    ):
        return False
    return True


def _log_progress(stage: str, index: int, total: int, record: Dict[str, Any], extra: str = "") -> None:
    suffix = f" | {extra}" if extra else ""
    print(f"[{stage:>8} {index:>4}/{total}] {record.get('segment_id')}{suffix}", flush=True)


def _release_engine(engine: Any) -> None:
    """Unload a transcriber if it supports it, then drop CUDA cache."""
    unload = getattr(engine, "unload", None)
    if callable(unload):
        try:
            unload()
        except Exception as exc:  # never let cleanup mask a real error
            print(f"[WARNING] Failed to unload {getattr(engine, 'name', 'engine')}: {exc}")
    release_cuda_memory()


def _create_engine(
    kind: str,
    *,
    whisper_model: str,
    whisper_compute_type: str,
    beam_size: int,
    cohere_model: str,
    cohere_lang: str,
    device: str,
    hf_cache_dir: Optional[str],
) -> Any:
    if kind == "whisper":
        return WhisperTranscriber(
            model_size=whisper_model,
            device=device,
            compute_type=whisper_compute_type,
            beam_size=beam_size,
            download_root=hf_cache_dir,
        )
    if kind == "cohere":
        # Engine B keeps the historical "cohere" key so CSV columns, cached rows
        # and the annotation UI do not change; the model is now Cohere INT8.
        return CohereTranscriber(
            model_id=cohere_model,
            target_lang=cohere_lang,
            device=device,
            cache_dir=hf_cache_dir,
        )
    raise ValueError(f"Unknown ASR engine '{kind}'")


def _transcribe_one(engine: Any, audio_path: Path) -> Dict[str, Any]:
    """Transcribe one clip, converting engine failures into an error record."""
    try:
        return engine.transcribe(str(audio_path))
    except Exception as exc:  # keep long batch runs alive on a single bad clip
        print(f"[WARNING] {engine.name} failed on {audio_path.name}: {exc}", flush=True)
        return {"text": "", "model": f"{engine.name}/error", "error": str(exc)}


# ---------------------------------------------------------------------------
# Stage 1 — SNR
# ---------------------------------------------------------------------------

def _run_snr_stage(
    records: List[Dict[str, Any]],
    *,
    segments_dir: str,
    threshold_db: float,
    aggregation: str,
    csv_path: Path,
) -> int:
    pending = [r for r in records if not is_record_complete(r, require_snr=True, require_asr=False)]
    if not pending:
        return 0

    for index, record in enumerate(pending, start=1):
        audio_path = resolve_segment_path(record, segments_root=segments_dir)
        audio, sr = load_mono_audio(audio_path)
        record.update(
            estimate_segment_snr(audio, sr, threshold_db=threshold_db, aggregation=aggregation)
        )
        write_corpus_csv(records, csv_path)
        _log_progress(
            "snr", index, len(pending), record,
            f"snr={record['snr']} dB [{record['quality']}]",
        )
    return len(pending)


# ---------------------------------------------------------------------------
# Stages 2 & 3 — one ASR engine at a time
# ---------------------------------------------------------------------------

def _run_asr_stage(
    records: List[Dict[str, Any]],
    *,
    engine_kind: str,
    engine: Any,
    segments_dir: str,
    csv_path: Path,
    whisper_model: str,
    whisper_compute_type: str,
    beam_size: int,
    cohere_model: str,
    cohere_lang: str,
    device: str,
    hf_cache_dir: Optional[str],
    retry_empty: bool = True,
) -> int:
    text_key, model_key, error_key = _ENGINE_FIELDS[engine_kind]
    # Retry failed / silently-empty segments instead of reusing stale CSV rows.
    pending = [r for r in records if _needs_asr_retry(r, engine_kind, retry_empty=retry_empty)]
    if not pending:
        return 0

    owns_engine = engine is None
    if owns_engine:
        engine = _create_engine(
            engine_kind,
            whisper_model=whisper_model,
            whisper_compute_type=whisper_compute_type,
            beam_size=beam_size,
            cohere_model=cohere_model,
            cohere_lang=cohere_lang,
            device=device,
            hf_cache_dir=hf_cache_dir,
        )

    default_model = whisper_model if engine_kind == "whisper" else cohere_model
    started = time.perf_counter()
    try:
        for index, record in enumerate(pending, start=1):
            audio_path = resolve_segment_path(record, segments_root=segments_dir)
            result = _transcribe_one(engine, audio_path)

            record[text_key] = result.get("text", "")
            record[error_key] = result.get("error", "")
            # Leave the model id empty on failure so `--resume` retries the clip.
            record[model_key] = "" if record[error_key] else result.get("model", default_model)
            write_corpus_csv(records, csv_path)

            preview = (record[text_key] or "")[:60]
            _log_progress(engine_kind, index, len(pending), record, f'"{preview}"')
    finally:
        if owns_engine:
            _release_engine(engine)

    print(
        f"[INFO] {engine_kind} pass finished in {time.perf_counter() - started:.1f} s",
        flush=True,
    )
    return len(pending)


# ---------------------------------------------------------------------------
# Stage 4 — agreement rule & dialectal CER normalization
# ---------------------------------------------------------------------------

_DIACRITICS_RE = re.compile(
    r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E8\u06EA-\u06ED\u0640]"
)
_ALEF_RE = re.compile(r"[\u0622\u0623\u0625\u0671]")


def normalize_arabic_for_eval(text: str) -> str:
    """
    Lightweight dialectal Arabic normalization used exclusively when computing WER and CER.

    Leaves stored transcript_a and transcript_b untouched while resolving orthographic
    differences between Whisper and Cohere on Egyptian and regional Arabic:
      - أ / إ / آ / ٱ -> ا
      - ة -> ه
      - ى -> ي
      - Strips Arabic diacritics (tashkeel), tatweel, and punctuation marks
      - Collapses whitespace
    """
    if not text:
        return ""
    out = unicodedata.normalize("NFKC", str(text))
    out = _DIACRITICS_RE.sub("", out)
    out = _ALEF_RE.sub("\u0627", out)
    out = out.replace("\u0629", "\u0647")
    out = out.replace("\u0649", "\u064A")
    out = "".join(ch if unicodedata.category(ch)[0] not in ("P", "S") else " " for ch in out)
    return " ".join(out.split())


def _evaluate_segment_agreement(
    transcript_a: str,
    transcript_b: str,
    quality: str = "",
    snr: float = 0.0,
) -> Dict[str, Any]:
    """
    Compare transcripts with dialectal normalization and smart auto-accept.

    Whisper large-v3 (transcript_a) is auto-accepted when:
      - CER <= 0.08 across any segment, or
      - CER <= 0.12 when the segment has clean SNR (>= 20.0 dB).
    """
    raw_a = (transcript_a or "").strip()
    raw_b = (transcript_b or "").strip()
    norm_a = normalize_arabic_for_eval(raw_a)
    norm_b = normalize_arabic_for_eval(raw_b)

    wer, cer = _safe_wer_cer(norm_a, norm_b)
    word_diffs = _word_diff_count(norm_a, norm_b)

    is_clean = str(quality).lower() == "clean"
    snr_val = float(snr) if snr not in (None, "") else 0.0

    if not norm_a and not norm_b:
        status, reason, final = DIFFICULT, "empty_transcripts", ""
    elif norm_a == norm_b:
        status, reason, final = ACCEPTED, "identical", raw_a or raw_b
    elif cer <= 0.02:
        status, reason, final = ACCEPTED, "cer_within_tolerance", raw_a or raw_b
    elif cer <= 0.08 or (is_clean and snr_val >= 20.0 and cer <= 0.12):
        # Dialectal auto-accept: accept Whisper (transcript_a) as the ground truth
        status, reason, final = ACCEPTED, "dialectal_cer_within_tolerance", raw_a
    elif word_diffs <= 3:
        status, reason, final = MANUAL_REVIEW, "few_word_differences", ""
    else:
        status, reason, final = DIFFICULT, "very_different", ""

    return {
        "transcript_a_normalized": norm_a,
        "transcript_b_normalized": norm_b,
        "wer": round(wer, 4),
        "cer": round(cer, 4),
        "word_diff_count": int(word_diffs),
        "status": status,
        "decision_reason": reason,
        "final_transcript": final,
        "annotation_source": "auto",
        "human_modified": False,
        "reviewed_by": "",
        "review_notes": "",
    }


def _run_agreement_stage(records: List[Dict[str, Any]]) -> int:
    changed = 0
    for record in records:
        # Never overwrite decisions made by a human annotator (Step 8).
        if record.get("annotation_source") == "human":
            continue
        if "transcript_a" not in record or "transcript_b" not in record:
            continue

        raw_snr = record.get("snr", 0.0)
        try:
            snr_val = float(raw_snr) if raw_snr not in (None, "") else 0.0
        except (ValueError, TypeError):
            snr_val = 0.0

        decision = _evaluate_segment_agreement(
            transcript_a=record.get("transcript_a", ""),
            transcript_b=record.get("transcript_b", ""),
            quality=record.get("quality", ""),
            snr=snr_val,
        )
        record.update(decision)
        changed += 1
    return changed


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def process_video(
    video_id: str,
    processed_dir: str = "data/processed",
    segments_dir: str = "data/segments",
    results_root: str = "results",
    output_dir: Optional[str] = None,
    manifest_path: Optional[str] = None,
    snr_threshold: float = DEFAULT_CLEAN_THRESHOLD_DB,
    snr_aggregation: str = DEFAULT_AGGREGATION,
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    whisper_compute_type: str = "auto",
    beam_size: int = 5,
    cohere_model: str = DEFAULT_COHERE_MODEL,
    cohere_lang: str = DEFAULT_ASR_B_LANGUAGE,
    device: str = "auto",
    hf_cache_dir: Optional[str] = None,
    skip_snr: bool = False,
    skip_asr: bool = False,
    limit: Optional[int] = None,
    resume: bool = True,
    overwrite: bool = False,
    allow_empty_asr: bool = False,
    whisper: Optional[WhisperTranscriber] = None,
    cohere: Optional[CohereTranscriber] = None,
) -> Dict[str, Any]:
    """
    Run Steps 5–6 for one video and write the enriched corpus CSV/JSON.

    Args:
        whisper, cohere: optional pre-built transcribers. Used by the tests with
            fakes; production runs leave them ``None`` so each engine is loaded
            and released inside this function (VRAM safety).

    Returns:
        A summary dict (counts, means, output paths, ASR diagnostics). The CLI
        turns ``all_transcripts_empty=True`` into a non-zero exit unless the
        caller passed ``allow_empty_asr=True``.
    """
    if skip_snr and skip_asr:
        raise ValueError("Nothing to do: --skip-snr and --skip-asr are both set.")

    manifest = Path(manifest_path) if manifest_path else Path(processed_dir) / f"{video_id}_segments.json"
    segments = load_segment_manifest(manifest)
    if limit:
        segments = segments[:limit]

    csv_path, json_path = build_output_paths(video_id, results_root=results_root, output_dir=output_dir)

    if overwrite:
        existing: Dict[str, Dict[str, Any]] = {}
    elif resume:
        existing = load_existing_records(csv_path)
    else:
        existing = {}

    # Build the ordered record list, merging any previously computed fields.
    records: List[Dict[str, Any]] = []
    cached_records: List[Dict[str, Any]] = []
    reused = 0
    for segment in segments:
        previous = existing.get(segment.get("segment_id", ""))
        if previous:
            cached_records.append(previous)
            record = {**previous, **segment}  # Student 1 fields win
            if _record_is_reusable(
                previous,
                require_snr=not skip_snr,
                require_asr=not skip_asr,
                retry_empty=not allow_empty_asr,
            ):
                reused += 1
        else:
            record = dict(segment)
        records.append(record)

    if cached_records and not skip_asr:
        stale = sum(
            1
            for previous in cached_records
            if any(
                _needs_asr_retry(previous, kind, retry_empty=not allow_empty_asr)
                for kind in _ENGINE_FIELDS
            )
        )
        if stale:
            print(
                f"[WARNING] {stale} cached row(s) have missing, failed or silently "
                f"empty ASR results; they will be retried. If you changed models or "
                f"fixed a dependency, use --overwrite to rebuild all rows.",
                flush=True,
            )

    resolved_device = resolve_device(device)
    resolved_compute_type = select_whisper_compute_type(resolved_device, whisper_compute_type)

    print(f"\n{'=' * 66}")
    print(f"Steps 5–6 (SNR + dual ASR) for {video_id}")
    print(f"  manifest  : {manifest}")
    print(f"  segments  : {len(segments)} (already complete: {reused})")
    print(f"  outputs   : {csv_path} | {json_path}")
    print(f"  threshold : {snr_threshold} dB (clean if SNR >= threshold)")
    print(f"  device    : {device_label(resolved_device)}")
    if not skip_asr:
        low_vram = " (low-VRAM mode)" if is_low_vram(resolved_device) else ""
        print(f"  whisper   : {whisper_model}, compute_type={resolved_compute_type}{low_vram}")
        print(f"  asr-b     : {cohere_model}, language={cohere_lang} (CUDA only, INT8)")
        print("  strategy  : sequential loading — Whisper and ASR-B never share VRAM")
    print(f"{'=' * 66}")

    started = time.perf_counter()

    # Stage 1: SNR (CPU) ---------------------------------------------------
    if not skip_snr:
        done = _run_snr_stage(
            records,
            segments_dir=segments_dir,
            threshold_db=snr_threshold,
            aggregation=snr_aggregation,
            csv_path=csv_path,
        )
        if done:
            print(f"[INFO] SNR computed for {done} segment(s)", flush=True)
        write_corpus_csv(records, csv_path)
        write_corpus_json(records, json_path)

    # Stage 2: Whisper, then release VRAM ---------------------------------
    if not skip_asr:
        _run_asr_stage(
            records,
            engine_kind="whisper",
            engine=whisper,
            segments_dir=segments_dir,
            csv_path=csv_path,
            whisper_model=whisper_model,
            whisper_compute_type=resolved_compute_type,
            beam_size=beam_size,
            cohere_model=cohere_model,
            cohere_lang=cohere_lang,
            device=resolved_device,
            hf_cache_dir=hf_cache_dir,
            retry_empty=not allow_empty_asr,
        )
        write_corpus_csv(records, csv_path)
        write_corpus_json(records, json_path)

        # Stage 3: Cohere engine B, only after Whisper released the GPU ---
        _run_asr_stage(
            records,
            engine_kind="cohere",
            engine=cohere,
            segments_dir=segments_dir,
            csv_path=csv_path,
            whisper_model=whisper_model,
            whisper_compute_type=resolved_compute_type,
            beam_size=beam_size,
            cohere_model=cohere_model,
            cohere_lang=cohere_lang,
            device=resolved_device,
            hf_cache_dir=hf_cache_dir,
            retry_empty=not allow_empty_asr,
        )
        write_corpus_csv(records, csv_path)
        write_corpus_json(records, json_path)

        # Stage 4: agreement rule (pure CPU) ------------------------------
        agreed = _run_agreement_stage(records)
        if agreed:
            print(f"[INFO] Agreement rule applied to {agreed} segment(s)", flush=True)

    write_corpus_csv(records, csv_path)
    write_corpus_json(records, json_path)

    summary = _summarise(
        records,
        reused,
        time.perf_counter() - started,
        asr_enabled=not skip_asr,
    )
    summary["empty_asr_allowed"] = allow_empty_asr
    _print_summary(video_id, summary, csv_path, json_path)
    return {
        "video_id": video_id,
        "csv_path": str(csv_path),
        "json_path": str(json_path),
        "manifest": str(manifest),
        **summary,
    }


def _summarise(
    records: List[Dict[str, Any]],
    reused: int,
    elapsed: float,
    *,
    asr_enabled: bool = True,
) -> Dict[str, Any]:
    quality = Counter(r.get("quality") for r in records if r.get("quality"))
    statuses = Counter(r.get("status") for r in records if r.get("status"))
    snr_values = [float(r["snr"]) for r in records if r.get("snr") not in (None, "")]
    cer_values = [float(r["cer"]) for r in records if r.get("cer") not in (None, "")]

    empty_a = sum(1 for r in records if not _has_text(r, "transcript_a"))
    empty_b = sum(1 for r in records if not _has_text(r, "transcript_b"))
    empty_both = sum(
        1
        for r in records
        if not _has_text(r, "transcript_a") and not _has_text(r, "transcript_b")
    )
    asr_failures = sum(
        1
        for r in records
        if _stage_done(r, "asr_a_error") or _stage_done(r, "asr_b_error")
    )
    all_empty = bool(asr_enabled and records and empty_both == len(records))

    return {
        "segments": len(records),
        "reused_from_csv": reused,
        "clean": quality.get("clean", 0),
        "noisy": quality.get("noisy", 0),
        "mean_snr_db": round(sum(snr_values) / len(snr_values), 2) if snr_values else None,
        "accepted": statuses.get("accepted", 0),
        "manual_review": statuses.get("manual_review", 0),
        "difficult": statuses.get("difficult", 0),
        "mean_cer": round(sum(cer_values) / len(cer_values), 4) if cer_values else None,
        # Diagnostics that make a silent ASR failure impossible to miss.
        "asr_failures": asr_failures,
        "empty_transcripts_a": empty_a,
        "empty_transcripts_b": empty_b,
        "empty_transcripts": empty_both,
        "all_transcripts_empty": all_empty,
        "elapsed_seconds": round(elapsed, 1),
    }


def _print_summary(video_id: str, summary: Dict[str, Any], csv_path: Path, json_path: Path) -> None:
    failed = summary["all_transcripts_empty"] and not summary.get("empty_asr_allowed", False)
    label = "FAILED" if failed else "COMPLETE"
    print(f"\n{'=' * 66}")
    print(f"[STEPS 5–6 {label}] {video_id}")
    print(f"  Segments        : {summary['segments']} (reused: {summary['reused_from_csv']})")
    print(f"  Clean / Noisy   : {summary['clean']} / {summary['noisy']}  (mean SNR: {summary['mean_snr_db']} dB)")
    print(
        f"  accepted / manual_review / difficult : "
        f"{summary['accepted']} / {summary['manual_review']} / {summary['difficult']}"
        f"  (mean CER: {summary['mean_cer']})"
    )
    print(
        f"  ASR diagnostics : failures={summary['asr_failures']}, "
        f"empty A={summary['empty_transcripts_a']}, "
        f"empty B={summary['empty_transcripts_b']}, "
        f"both empty={summary['empty_transcripts']}, "
        f"all empty={summary['all_transcripts_empty']}"
    )
    if failed:
        print(
            "[ERROR] Every ASR transcript is empty. Check the asr_*_error columns "
            "and the warnings above. Fix the environment, then rerun with "
            "--overwrite. Use --allow-empty-asr only for a genuinely silent corpus.",
            file=sys.stderr,
        )
    elif summary["all_transcripts_empty"]:
        print(
            "[WARNING] All ASR transcripts are empty, but --allow-empty-asr was "
            "passed. Treat this result as an empty corpus."
        )
    elif summary["segments"] and (
        summary["empty_transcripts_a"] == summary["segments"]
        or summary["empty_transcripts_b"] == summary["segments"]
    ):
        print(
            "[WARNING] One ASR engine produced no text for every segment; "
            "check its asr_*_error column before using the corpus."
        )
    print(f"  CSV  -> {csv_path}")
    print(f"  JSON -> {json_path}")
    print(f"  Time : {summary['elapsed_seconds']} s")
    print(f"{'=' * 66}\n")


def _configure_console() -> None:
    """
    Make console output safe on Windows.

    Transcripts are Arabic; if stdout is redirected to a file, the default
    cp1252 code page raises ``UnicodeEncodeError``.  Reconfiguring to UTF-8
    with ``errors="replace"`` keeps logs readable and never crashes a run.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Student 2 Steps 5–6: SNR estimation, dual ASR, agreement rule.",
    )
    parser.add_argument("--video-id", nargs="+", required=True, help="Video ID(s), e.g. video_1 video_2")
    parser.add_argument("--manifest", type=str, default=None, help="Explicit segment manifest (single video only)")
    parser.add_argument("--processed-dir", type=str, default="data/processed", help="Student 1 processed dir")
    parser.add_argument("--segments-dir", type=str, default="data/segments", help="Root dir of segment WAVs")
    parser.add_argument("--results-root", type=str, default="results", help="Root dir for corpus outputs")
    parser.add_argument("--output-dir", type=str, default=None, help="Override the per-video output directory")

    parser.add_argument("--snr-threshold", type=float, default=DEFAULT_CLEAN_THRESHOLD_DB,
                        help="clean/noisy threshold in dB (default: 20)")
    parser.add_argument("--snr-aggregation", choices=["mean", "energy", "wada"], default=DEFAULT_AGGREGATION,
                        help="which SNR estimate drives the label (default: mean)")

    parser.add_argument("--whisper-model", type=str, default=DEFAULT_WHISPER_MODEL,
                        help="faster-whisper model size (default: large-v3; use medium/small on 4 GB if needed)")
    parser.add_argument("--whisper-compute-type", type=str, default="auto",
                        help="auto | int8_float16 | float16 | int8 | float32 "
                             "(default: int8_float16 on CUDA, int8 on CPU)")
    parser.add_argument("--beam-size", type=int, default=5, help="Whisper beam size (default: 5)")
    parser.add_argument("--cohere-model", "--asr-b-model", dest="cohere_model", type=str,
                        default=DEFAULT_COHERE_MODEL,
                        help="Engine B Hugging Face model "
                             "(default: NAMAA-Space/cohere-transcribe-arabic-07-2026-int8)")
    parser.add_argument("--cohere-lang", "--asr-b-lang", dest="cohere_lang", type=str,
                        default=DEFAULT_ASR_B_LANGUAGE,
                        help="Engine B language: ar/ara or en/eng (default: ar)")
    parser.add_argument("--device", type=str, default="auto", help="auto | cuda | cpu")
    parser.add_argument("--hf-cache-dir", type=str, default=None,
                        help="Model cache root (HF_HOME / faster-whisper download_root)")

    parser.add_argument("--skip-snr", action="store_true", help="Skip Step 5")
    parser.add_argument("--skip-asr", action="store_true", help="Skip Step 6 (SNR only)")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N segments")
    parser.add_argument("--resume", action="store_true", default=True,
                        help="Reuse rows already present in the corpus CSV (default)")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Recompute every segment")
    parser.add_argument("--overwrite", action="store_true", help="Ignore existing outputs and rebuild from scratch")
    parser.add_argument("--allow-empty-asr", dest="allow_empty_asr", action="store_true",
                        help="Do not fail/skip when all ASR transcripts are empty (genuinely silent corpus)")
    return parser


def main() -> None:
    _configure_console()
    args = build_parser().parse_args()
    if args.manifest and len(args.video_id) > 1:
        raise SystemExit("--manifest can only be used with a single --video-id.")

    # Fail fast (before loading multi-GB models) if Steps 1–4 are missing.
    if not args.skip_asr:
        for video_id in args.video_id:
            manifest = Path(args.manifest) if args.manifest else Path(args.processed_dir) / f"{video_id}_segments.json"
            if not manifest.exists():
                raise SystemExit(
                    f"Segment manifest not found: {manifest}. "
                    f"Run run_audio_pipeline.py (Steps 1–4) first."
                )

    summaries = []
    for video_id in args.video_id:
        summaries.append(
            process_video(
                video_id=video_id,
                processed_dir=args.processed_dir,
                segments_dir=args.segments_dir,
                results_root=args.results_root,
                output_dir=args.output_dir,
                manifest_path=args.manifest,
                snr_threshold=args.snr_threshold,
                snr_aggregation=args.snr_aggregation,
                whisper_model=args.whisper_model,
                whisper_compute_type=args.whisper_compute_type,
                beam_size=args.beam_size,
                cohere_model=args.cohere_model,
                cohere_lang=args.cohere_lang,
                device=args.device,
                hf_cache_dir=args.hf_cache_dir,
                skip_snr=args.skip_snr,
                skip_asr=args.skip_asr,
                limit=args.limit,
                resume=args.resume,
                overwrite=args.overwrite,
                allow_empty_asr=args.allow_empty_asr,
            )
        )

    if len(summaries) > 1:
        print("\nAll videos processed:")
        for summary in summaries:
            print(f"  {summary['video_id']}: {summary['segments']} segments -> {summary['csv_path']}")

    blocked = [summary for summary in summaries if summary["all_transcripts_empty"]]
    if blocked and not args.allow_empty_asr:
        print(
            f"\n[FAILED] All ASR transcripts are empty for "
            f"{', '.join(summary['video_id'] for summary in blocked)}. "
            f"The CSV(s) were written for debugging, but this is not a usable corpus.",
            file=sys.stderr,
        )
        print(
            "         Check the asr_*_error columns, then fix the environment and rerun "
            "with --overwrite. Use --allow-empty-asr only for a genuinely silent corpus.",
            file=sys.stderr,
        )
        raise SystemExit(ALL_EMPTY_ASR_EXIT_CODE)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[INTERRUPTED] Partial results were saved to the corpus CSV.", flush=True)
        raise SystemExit(130)
