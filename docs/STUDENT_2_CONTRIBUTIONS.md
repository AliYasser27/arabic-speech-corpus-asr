# Student 2 — Contribution Map (Steps 5–6)

This document is the interview/report cheat sheet for the portfolio owner, **Ali Yasser Ali Sayed**, who owned Steps 5–6 of the team project.

## Scope from the course brief

> Student 2 — Quality and ASR: Steps 5–6 (SNR, the two ASR systems, text normalization, agreement rule).

Grading: Step 5 = 5 points, Step 6 = 20 points.

## Files owned

| File | Responsibility |
|---|---|
| `src/snr/snr_estimator.py` | Energy SNR, WADA-SNR, clamping, aggregation, `clean`/`noisy` label |
| `src/asr/text_normalization.py` | Arabic normalization before comparison; idempotent and empty-safe |
| `src/asr/agreement.py` | Reference WER/CER + word-diff agreement rule and statuses |
| `src/asr/transcribers.py` | Whisper A and Cohere B wrappers; legacy MMS kept importable |
| `run_snr_asr_pipeline.py` | Four-stage orchestrator, runtime agreement rule, resume/error handling |
| `src/utils/device.py` | CUDA detection, low-VRAM compute types, `empty_cache()` cleanup (shared) |
| `src/utils/segment_io.py` | CSV/JSON handoff schema (shared) |
| `tests/test_snr.py`, `test_agreement.py`, `test_text_normalization.py`, `test_pipeline_integration.py` | Unit/integration proof |

## Decisions to be able to defend

### Step 5
- **Two methods** because their biases are opposite: energy SNR depends on VAD pauses and over-estimates continuous speech; WADA-SNR is blind but saturates on very clean audio.
- **25 ms frames / 10 ms hop**, P10 = pause floor, P70 = active speech. Percentile bands avoid a single click defining the noise floor.
- **Mean aggregation** is the default; `--snr-aggregation energy|wada` exists for calibration.
- **20 dB** is the course starting threshold and is configurable via `--snr-threshold`. The report describes a hand-label sweep from 10–30 dB.
- **Clamp [-10, 60] dB** removes digital-silence and WADA-saturation outliers.

### Step 6
- Engine A: `large-v3` via `faster-whisper`, `language="ar"`, `beam_size=5`, `temperature=0.0`, `condition_on_previous_text=False`, `vad_filter=False`.
- Engine B: `NAMAA-Space/cohere-transcribe-arabic-07-2026-int8` via `transformers` + bitsandbytes, CUDA-only, `max_new_tokens=256`.
- MMS was replaced by Cohere after real-run dialect testing; the CSV/status/UI contract did not change.
- Normalization follows the brief exactly, including `ة → ه` (the reverse of the common convention).
- Both WER and CER are stored; the status rule uses CER as in the brief's decision table.
- Reference rule: identical or CER ≤ 2% → `accepted`; ≤ 3 word diffs → `manual_review`; > 3 → `difficult`.
- Runtime rule adds a dialectal tolerance: CER ≤ 8% (or ≤ 12% on clean audio) auto-accepts Whisper A as final text. This was tuned after the first full Windows run and is documented in the report.
- `final_transcript` is filled only for auto-accepted rows; human review fills the rest and sets `annotation_source="human"`.

### Runtime / VRAM
- Four sequential stages: SNR (CPU), Whisper (GPU), Cohere (GPU), agreement (CPU).
- `unload()` + `gc.collect()` + `torch.cuda.empty_cache()` between engines.
- Per-engine resume via `asr_a_model` / `asr_b_model`; failed and silently-empty rows are retried.
- Cohere OOM is recorded in `asr_b_error`; Whisper can retry once on CPU.
- All-empty ASR exits with code 2 unless `--allow-empty-asr` is explicitly set.

## Numbers worth memorizing

| Item | Value |
|---|---|
| Clips in final corpus | 814 |
| Total raw audio | 218.78 min (3.65 h) |
| Mean SNR | 29.20 dB |
| Auto-accepted | 252 (30.96%) |
| Human-verified | 562 (69.04%) |
| Unresolved after review | 0 |
| Duration compliance | 100% in [5, 15] s |
| Lecture mean SNR | 36.37 ± 5.41 dB, 91.2% clean |

## If asked “what did you actually change from the brief?”

1. Engine B: Cohere Arabic INT8 instead of Meta MMS, for stronger Egyptian/Gulf dialect accuracy. Same interface and schema.
2. Dialectal CER tolerance added to the strict 2% rule, justified by real-run error analysis.
3. Low-VRAM sequential engine loading added for the 4 GB GTX 1650 target.
4. Robust retry/OOM/all-empty handling added after the Windows troubleshooting run.
