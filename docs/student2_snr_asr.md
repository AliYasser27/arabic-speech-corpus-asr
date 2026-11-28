# Student 2 — Steps 5–6: SNR Estimation, Dual ASR and Agreement Rule

Technical notes for the report and for integrating with the annotation app
(Step 8). Everything documented here is implemented in `src/snr/`, `src/asr/`
and the `run_snr_asr_pipeline.py` orchestrator.

> **Engine B note:** the second ASR system was changed from Meta MMS to
> `NAMAA-Space/cohere-transcribe-arabic-07-2026-int8`. The pipeline
> architecture, CLI flags, CSV columns, statuses and Streamlit contract are
> unchanged; only the engine-B class and its dependency pins differ. Cohere
> INT8 requires CUDA (bitsandbytes) and has no CPU fallback.

---

## 1. Scope and data flow

**Input (Student 1, Steps 1–4)**

| Artifact | Path |
| :--- | :--- |
| Segment manifest | `data/processed/<video_id>_segments.json` |
| Segment audio | `data/segments/<video_id>/<segment_id>.wav` (16 kHz, mono, PCM_16, 5–15 s) |

**Output (Student 2, handoff to Steps 7–8)**

| Artifact | Path | Purpose |
| :--- | :--- | :--- |
| Corpus CSV | `results/<video_id>/<video_id>_corpus.csv` | Primary handoff, opens in Excel (UTF-8 BOM) |
| Corpus JSON | `results/<video_id>/<video_id>_corpus.json` | Same records as a JSON list, drop-in for the app |
| Released audio + transcript | `results/<video_id>/final/<video_id>.wav` + `.txt` | Created by the UI export; timestamped final transcripts (not model A/B) |

Every record is the original Student 1 record **plus** the Step 5/6 fields, so
the app can still read boundaries, duration, region label and confidence.

---

## 2. Step 5 — SNR estimation

Two independent estimates are computed for every segment.

### 2.1 Energy-based SNR (`energy_snr`)

* Frames: 25 ms window, 10 ms hop (≈ 1 500 frames per 15 s clip).
* Frame power: mean of `x²` inside each frame.
* Noise floor: mean power of frames at or below the **10th percentile**
  (the quietest "pause" frames).
* Speech level: mean power of frames at or above the **70th percentile**.
* `SNR = 10·log10(P_speech / P_noise)`.

**Why percentiles?** The clips are already cut at Silero VAD pauses and contain
~180 ms of silence at each edge, so the quietest 10 % of frames are a reliable
pause estimate without running a second VAD. Taking the *mean* over a
percentile band (instead of one frame) prevents a single click from defining
the noise floor.

**Known bias:** if a clip has no pauses at all, the "noise" frames are quiet
phonemes, so energy SNR over-estimates. Conversely, digital silence produces
very high values — hence the clamp.

### 2.2 WADA-SNR (`wada_snr`)

Blind estimation from the waveform amplitude distribution (Kim & Stern,
Interspeech 2008):

* peak-normalise the waveform, take `|z|`;
* compute `v = log(E[|z|]) − E[log(|z|)]`;
* map `v` through the published Gamma(shape = 0.4) lookup table to a global SNR.

This estimate is model-based and does **not** need a pause detector, which is
why it complements the energy method.

**Known bias:** short clips (< ~3 s) and synthetic signals bias the statistic;
at very high SNR the LUT saturates (the reference implementation caps near
+100 dB). Values are therefore clamped to `[-10, 60] dB` for the corpus.

### 2.3 Clean / noisy decision

```
snr_primary = mean(snr_energy, snr_wada)      # default, --snr-aggregation mean
quality     = "clean" if snr_primary >= 20.0 else "noisy"
```

* **Threshold 20 dB** is the course-specified starting point. It is a CLI
  argument (`--snr-threshold`) so the final value can be calibrated on
  hand-labelled clips and justified in the report.
* **Aggregation "mean"** is the default because the two estimators fail in
  opposite directions (energy over-estimates on continuous speech / WADA
  saturates on very clean audio). Averaging is a simple bias-reduction.
  `--snr-aggregation energy|wada` selects a single estimator if calibration
  shows one is clearly better for the corpus.
* Both raw estimates are always stored (`snr_energy_db`, `snr_wada_db`), plus
  the aggregation used, so the annotation app can show and override them.

**Suggested calibration procedure (for the report):**

1. Pick ~50 segments spanning the range, play them and label clean/noisy by ear.
2. Sweep `--snr-threshold` from 10 to 30 dB in 2 dB steps and record accuracy.
3. Report the chosen threshold, the accuracy curve and why it was chosen.

---

## 3. Step 6 — Two ASR systems

| Engine | Implementation | Default model | Notes |
| :--- | :--- | :--- | :--- |
| A | `faster-whisper` (CTranslate2) | `large-v3` | `language="ar"`, `beam_size=5`, `vad_filter=False`, `compute_type=int8_float16` on CUDA |
| B | `transformers` + bitsandbytes | `NAMAA-Space/cohere-transcribe-arabic-07-2026-int8` | Loaded **after** Whisper is unloaded, INT8 on CUDA, `language="ar"` |

Both transcribe **every speech segment, clean or noisy**.
`condition_on_previous_text=False` stops Whisper from carrying context across
independent clips. `vad_filter=False` avoids cutting already-VAD-segmented
audio a second time.

### 3.1 Arabic normalization (before comparison)

Implemented in `src/asr/text_normalization.py`:

| Rule | Example |
| :--- | :--- |
| Remove diacritics + tatweel | `مَرْحَـبًا` → `مرحبا` |
| Unify hamza forms to Alif | `أ إ آ ٱ` → `ا` |
| Ta Marbuta → Ha (course direction) | `مدرسة` → `مدرسه` |
| Alef Maqsura → Ya | `مصطفى` → `مصطفي` |
| Remove punctuation / symbols | `قال: «نعم»!` → `قال نعم` |
| Arabic-Indic digits → ASCII | `٢٠٢٤` → `2024` |
| Collapse whitespace | (multiple spaces → one) |

The function is idempotent and safe on empty/`None` input.

> Note: the brief asks for `ة` → `ه`, which is the reverse of the more common
> `ه` → `ة` convention. The code follows the brief; state this in the report.

### 3.2 Agreement rule

Implemented in `src/asr/agreement.py`; `jiwer` provides WER/CER.

| Condition (evaluated in order) | Status | `final_transcript` |
| :--- | :--- | :--- |
| Both normalized transcripts empty | `difficult` | `""` |
| Normalized transcripts identical | `accepted` | raw transcript A |
| CER ≤ **2 %** | `accepted` | raw transcript A |
| ≤ **3** differing words | `manual_review` | `""` (annotator chooses) |
| > 3 differing words | `difficult` | `""` |

* Word-difference count uses a WER-style alignment: a replacement block of
  `n` vs `m` words counts as `max(n, m)` differences.
* Thresholds are function arguments (`cer_threshold`, `max_word_differences`)
  and can be tuned without touching the logic.
* `manual_review` is the "annotator listens" case: the app shows both
  transcripts and lets the reviewer pick A, pick B, or type a correction, then
  sets the status to `accepted`.

> The brief says "compute **WER** with jiwer" but the decision table uses
> **CER ≤ 2 %**. Both are stored (`wer`, `cer`); the status rule uses CER as
> specified in the table. Mention this ambiguity in the report.

### 3.3 Runtime strategy for a 4 GB GPU (GTX 1650)

Whisper `large-v3` (~2 GB int8_float16) and Cohere INT8 (~2.35 GB) do **not** fit
in 4 GB together, and even loading them back-to-back without freeing memory
fails. The orchestrator therefore runs four sequential stages:

| Stage | Work | Device | Memory at exit |
| :--- | :--- | :--- | :--- |
| 1 | SNR for all segments | CPU (NumPy/SciPy) | — |
| 2 | Whisper transcribes every pending clip | GPU | `unload()` → `empty_cache()` |
| 3 | Cohere INT8 transcribes every pending clip | GPU | `unload()` → `empty_cache()` |
| 4 | Normalize + agreement → CSV/JSON | CPU | — |

Implementation details:

* `src/utils/device.py` auto-detects CUDA (`--device auto`) and selects
  `int8_float16` for Whisper on CUDA / `int8` on CPU.
* Engine B is loaded with `device_map="auto"`, `low_cpu_mem_usage=True`
  and the checkpoint's bitsandbytes INT8 config; floating inputs are cast to a
  GPU-compatible dtype (`float16` on Turing cards) in `_run()`.
* `release_cuda_memory()` runs `gc.collect()` + `torch.cuda.empty_cache()`
  after each engine, so the next model starts from a clean allocator.
* Whisper still retries a CUDA-OOM clip once on CPU. Engine B cannot: INT8
  weights are CUDA-only, so an OOM is recorded in `asr_b_error` and the run
  continues with the next clip.
* Resume is per engine: `asr_a_model` / `asr_b_model` act as stage-provenance
  markers. Interrupting during Stage 3 does not re-run Whisper next time, and
  failed clips (non-empty `asr_*_error`) are retried.
* Silently empty rows (`decision_reason="empty_transcripts"`) are also retried;
  the runner warns before doing so. This prevents a broken run from being
  replayed forever from the CSV cache.
* At the end of the run the console reports ASR failures and empty counts. If
  every transcript is empty the CLI exits with code `2`; `--allow-empty-asr`
  is only for a genuinely silent corpus.

Recommended knobs if memory is still tight: `--whisper-model medium`,
`--beam-size 1`, `--limit 50` with the default resume, or `--device cpu` for a
slow but safe full run.

---

## 4. Corpus schema (handoff contract)

| Field | Type | Source | Meaning |
| :--- | :--- | :--- | :--- |
| `segment_id` | str | Student 1 | Unique ID, e.g. `vid_001_seg_0001` |
| `video_id` | str | Student 1 | Source video |
| `segment_path` | str | Student 1 | WAV path (repo-relative POSIX) |
| `start`, `end`, `duration` | float | Student 1 | Seconds |
| `region_label`, `region_confidence` | str, float | Student 1 | From Step 3 |
| `snr` | float | Step 5 | Primary SNR (aggregated), dB |
| `snr_energy_db` | float | Step 5 | Energy-method estimate |
| `snr_wada_db` | float | Step 5 | WADA-SNR estimate |
| `snr_threshold_db` | float | Step 5 | Threshold used for the label |
| `snr_aggregation` | str | Step 5 | `mean` / `energy` / `wada` |
| `quality` | str | Step 5 | `clean` / `noisy` |
| `transcript_a` | str | Step 6 | Raw Whisper text |
| `transcript_b` | str | Step 6 | Raw Cohere INT8 text |
| `transcript_a_normalized` | str | Step 6 | Normalized Whisper text |
| `transcript_b_normalized` | str | Step 6 | Normalized Cohere INT8 text |
| `wer`, `cer` | float | Step 6 | Error rates between normalized texts |
| `word_diff_count` | int | Step 6 | Differing words |
| `final_transcript` | str | Step 6 | Filled only when auto-accepted |
| `status` | str | Step 6 | `accepted` / `manual_review` / `difficult` |
| `decision_reason` | str | Step 6 | Machine-readable reason |
| `asr_a_model`, `asr_b_model` | str | Step 6 | Provenance of each transcript |
| `annotation_source` | str | Step 6 → 8 | `auto`, app sets `human` |
| `human_modified` | bool | Step 6 → 8 | `false` until the app edits the row |
| `reviewed_by`, `review_notes` | str | Step 8 | Annotator audit trail |
| `asr_a_error`, `asr_b_error` | str | Step 6 | Non-empty if an engine failed |

The CSV has 32 columns and is written with a UTF-8 BOM (`utf-8-sig`). Load it
with `encoding="utf-8-sig"`, `dtype=str`, and `keep_default_na=False` so empty
`final_transcript` values stay empty strings. `final_transcript` is
intentionally empty for `manual_review` and `difficult`; see
[§8](#8-student-3-ui-handoff) for the complete UI contract and code snippet.

**Integration rules for the app (Step 8):** load the CSV or JSON, keep
`transcript_a`/`transcript_b` untouched even after human correction (rule 5 of
`docs/project_design.md`), and on every edit set `annotation_source="human"`,
`human_modified=true`, fill `reviewed_by`, and set `status="accepted"` once a
`final_transcript` exists.

---

## 5. Commands

```bash
# both steps, one video (auto-detects CUDA, low-VRAM defaults)
python run_snr_asr_pipeline.py --video-id video_1

# SNR only (fast, no GPU)
python run_snr_asr_pipeline.py --video-id video_1 --skip-asr

# first 20 segments as a smoke test
python run_snr_asr_pipeline.py --video-id video_1 --limit 20

# resume a long run (default behaviour)
python run_snr_asr_pipeline.py --video-id video_1 --resume

# rebuild after fixing a failed/stale run (recommended after any ASR crash)
python run_snr_asr_pipeline.py --video-id video_1 --overwrite

# smoke-test three clips before committing to a full GPU run
python run_snr_asr_pipeline.py --video-id video_1 --limit 3 --overwrite

# genuinely silent corpus: keep empty rows and suppress the all-empty exit
python run_snr_asr_pipeline.py --video-id video_1 --allow-empty-asr

# tune the threshold / pick one estimator
python run_snr_asr_pipeline.py --video-id video_1 --snr-threshold 18 --snr-aggregation energy

# 4 GB VRAM: smaller encoder, greedy decoding, shared model cache
python run_snr_asr_pipeline.py --video-id video_1 --whisper-model medium --beam-size 1 --hf-cache-dir D:\models\hf

# CPU fallback (works everywhere, ~10-30x slower)
python run_snr_asr_pipeline.py --video-id video_1 --device cpu --whisper-compute-type int8
```

---

## 6. Evaluation checklist (report)

* Compare `snr_energy_db` vs `snr_wada_db` (scatter plot / mean difference)
  and report the agreement.
* SNR histogram per video; segment-length histogram (Step 4 output).
* Status distribution (`accepted` / `manual_review` / `difficult`) and mean CER.
* Hand-check 10 minutes per video: how many accepted transcripts contain errors.
* Measure review time per hour of audio for the `manual_review` segments.
* Keep at least 5 concrete error examples (timestamp + cause: dialect, music
  bleed, overlapping speakers, normalization edge case, ...).

---

## 7. Validated Windows / GTX 1650 field fixes

These are the issues found during the first real end-to-end run and the fixes
now present in this branch. Keep the versions and code paths unchanged unless
you re-validate the whole pipeline.

| # | Symptom | Root cause | Fix in this branch |
| :--- | :--- | :--- | :--- |
| 1 | `huggingface-hub` / `tokenizers` version conflict with `transformers` | The Cohere checkpoint needs transformers 5.x, which changed hub/tokenizer requirements | Pinned `transformers>=5.10,<5.11`, `huggingface-hub>=1.5,<2.0`, `tokenizers>=0.22,<0.23.1`, `bitsandbytes>=0.45,<0.51` |
| 2 | Pipeline printed `[STEPS 5–6 COMPLETE]` but all 21 transcripts were empty, and later runs reused them | Per-clip ASR exceptions were swallowed; `--resume` treated empty rows as finished | Failed **and** silently-empty rows are retried; console prints failure/empty diagnostics; all-empty runs exit with code `2`; `--overwrite` rebuilds |
| 3 | Whisper: `open() got an unexpected keyword argument 'metadata_errors'` | New PyAV (e.g. 19.x) is incompatible with the faster-whisper decoder call | Segments are read with `soundfile` into a mono float32 array before `transcribe()`, bypassing PyAV; `av>=13,<16` is pinned |
| 4 | Whisper: `Library cublas64_12.dll is not found` | PyTorch's CUDA DLL folders are not on CTranslate2's Windows DLL search path | `nvidia-cublas-cu12` + `nvidia-cudnn-cu12` installed; `prepare_windows_cuda_dlls()` adds `torch/lib` and the NVIDIA `bin` folders at import time |
| 5 | Legacy MMS: `Input type (float) and bias type (struct c10::Half) should be the same` | `model.load_adapter("ara")` inserted float32 weights into a float16 base | Old fix retained in `MMSTranscriber`; not used by the Cohere engine |
| 6 | Cohere INT8 cannot load on CPU | bitsandbytes 8-bit weights require CUDA | `CohereTranscriber._load()` fails fast with a clear CUDA message; no silent CPU fallback |
| 7 | Step 4 produced 0 segments for a 27 s YouTube Short | No pause satisfies the strict 5–15 s segmentation window | Use a longer source (4+ minutes); documented as an ingestion edge case |
| 8 | `yt-dlp`: video unavailable on some football clips | Region/copyright restriction | Use an accessible URL; update `yt-dlp` |

### 7.1 Install order that works

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# CUDA torch first (never let requirements.txt pull the CPU wheel)
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126

# Then the pinned project dependencies (includes cuBLAS/cuDNN + av<16)
python -m pip install -r requirements.txt

$env:PYTHONPATH = (Get-Location).Path
python check_setup.py
```

If `av` tries to build from source on Windows:

```powershell
python -m pip install --only-binary=:all: "av>=13,<16" soundfile
```

`check_setup.py` is side-effect free and reports torch/CUDA, VRAM, the selected
Whisper compute type, and whether CTranslate2 can see the GPU.

### 7.2 If a run already produced bad rows

Do **not** trust a `[STEPS 5–6 COMPLETE]` banner from an older build. Check:

```powershell
python run_snr_asr_pipeline.py --video-id video_1 --limit 3 --overwrite
```

Then rebuild the full corpus only after the diagnostic line shows
`all empty=False`:

```powershell
python run_snr_asr_pipeline.py --video-id video_1 --overwrite
```

The runner also prints:

```text
ASR diagnostics : failures=N, empty A=N, empty B=N, both empty=N, all empty=False
```

`failures` counts rows with a non-empty `asr_a_error` or `asr_b_error`.
`empty A/B` count blank transcripts per engine, `both empty` counts rows where
both engines are blank, and `all empty` is the fatal corpus-wide condition.

---

## 8. Student 3 UI handoff

The UI consumes `results/<video_id>/<video_id>_corpus.csv` (primary) or the
matching `.json` (already typed). The CSV has 32 stable columns; do not reorder
or drop any when writing back.

### 8.1 Loading

```python
import pandas as pd

df = pd.read_csv(
    "results/video_1/video_1_corpus.csv",
    encoding="utf-8-sig",      # BOM written for Excel
    dtype=str,                 # keep IDs and audit fields as strings
    keep_default_na=False,     # "" means "not filled yet", not NaN
)

queue = df[df["status"].isin(["manual_review", "difficult"])].copy()
```

For audio playback, resolve `segment_path` relative to the repository root.
If the `data/` tree was moved, fall back to
`data/segments/<video_id>/<segment_id>.wav`.

### 8.2 Status semantics

| `status` | What the UI should do | `final_transcript` on load |
| :--- | :--- | :--- |
| `accepted` | Show as auto-accepted; allow spot-checking/correction | Filled |
| `manual_review` | Review queue: play clip, compare A/B, choose or correct | `""` |
| `difficult` | Review queue: A/B disagree strongly; human transcription needed | `""` |

An empty `final_transcript` on `manual_review`/`difficult` is **expected**.
It is not a missing file or a failed load.

### 8.3 Editing rules

1. Keep `transcript_a`, `transcript_b`, `transcript_a_normalized`,
   `transcript_b_normalized`, `wer`, `cer`, `word_diff_count` unchanged. They
   are the audit evidence for the report.
2. Save the human text in `final_transcript`.
3. Set `annotation_source="human"`, `human_modified=true`, and fill
   `reviewed_by` (required) and `review_notes` (optional).
4. Set `status="accepted"` once `final_transcript` is non-empty. The Step 5–6
   agreement stage never overwrites human rows.
5. Use `segment_id` as the stable row key; never renumber it. It links to
   `data/segments/<video_id>/<segment_id>.wav`. The exported full-audio transcript
   lives in `results/<video_id>/final/`.
6. Check `asr_a_error` / `asr_b_error` before preferring one engine. A failed
   engine may legitimately have empty text.
7. Write the CSV back with `encoding="utf-8-sig"` and preserve all columns.

### 8.4 UI test fixture

The validated 21-segment Egyptian-Arabic run is a useful edge case:

* 21 rows × 32 columns, 0 empty `transcript_a`/`transcript_b`, 0 ASR errors.
* All 21 are `noisy` and `difficult` (`very_different`), so a correct UI sends
  **every** row to the review queue and shows both transcripts.
* CER: 0.0769–0.3955 (mean 0.252); `final_transcript` is empty on all rows.
* This baseline used MMS (MSA-biased and often phonetic). With Cohere INT8 as
  engine B, re-run the smoke test and re-baseline CER/status counts; do not
  compare the old 0.252 mean CER directly against the new engine.

The reference CSV is a local run artifact and is git-ignored; request it from
the project team or reproduce it with Steps 1–6.
