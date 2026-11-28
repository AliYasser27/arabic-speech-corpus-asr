# Annotation Studio & Corpus Manager (Steps 7 & 8)

Production-grade human verification, DSP cut-point inspection, and dataset export module for the **Labelled Arabic Speech Corpus** project.

---

## 1. Architectural Overview

The annotation module is the terminal human-in-the-loop stage of the 8-step DSP speech corpus pipeline. It provides:
1. **Dual-ASR Transcript Verification (Step 8A):** Side-by-side evaluation of Whisper `large-v3` versus Cohere Arabic INT8 with word-level difference highlighting, dialectal Arabic CER normalization, and keyboard-driven auto-advance.
2. **DSP Boundary & Region Inspection (Step 3 & 8B):** High-resolution visualization of ±2.0s context waveforms with visual cut-point markers, interactive move/split/merge/delete cut editors, and spectrogram region border adjustments.
3. **Publication-Ready Dataset Release (Step 7):** Automated IEEE summary statistics, full audit logging of human overrides, and one-click ZIP packaging of aligned WAV audio clips and TXT transcripts.

```
                    ┌───────────────────────────────┐
                    │  run_snr_asr_pipeline (5–6)   │
                    │  (SNR + Whisper + Cohere INT8)   │
                    └───────────────┬───────────────┘
                                    │
                       results/<vid>/<vid>_corpus.csv
                                    │
                                    ▼
       ┌─────────────────────────────────────────────────────────┐
       │             src/annotation/corpus_manager.py            │
       │  - load_corpus / save_corpus (utf-8-sig, BOM-safe)      │
       │  - slice_master_audio & get_context_audio_bytes         │
       │  - adjust_segment_bounds / split / merge / delete / add │
       │  - log_audit_event (<vid>_audit_log.json)               │
       │  - export_final_dataset (full WAV + timestamped TXT)     │
       │  - build_corpus_zip (in-memory standalone release ZIP)  │
       └────────────────────────────┬────────────────────────────┘
                                    │
                                    ▼
       ┌─────────────────────────────────────────────────────────┐
       │                src/annotation/app.py                    │
       │  - Streamlit UI (Light & Dark theme adaptive)           │
       │  - DSP Context Waveform with crimson cut markers        │
       │  - Document-level shortcuts (Alt+1, Alt+2, Ctrl+Enter)  │
       │  - Region classifier & cut boundary editor              │
       │  - Step 7 summary metrics & one-click ZIP release       │
       └─────────────────────────────────────────────────────────┘
```

---

## 2. Directory Layout & Handoff Paths

```text
src/annotation/
├── app.py              # Streamlit interactive annotation interface
├── corpus_manager.py   # Atomic audio slicing, audit logging & dataset packaging
├── ui_helpers.py       # Pure progress/widget-key helpers (unit-testable, no Streamlit)
└── README.md           # This architectural specification

data/
├── processed/
│   ├── <video_id>.wav                  # Standardized 16 kHz mono 16-bit PCM master WAV
│   ├── <video_id>_regions.json         # PANNs Step 3 region labels & confidences
│   ├── <video_id>_segments.json        # Silero VAD pause-aligned cuts manifest
│   └── <video_id>_spectrogram.png      # Aligned Log-Mel spectrogram visualization
└── segments/<video_id>/
    ├── <video_id>_seg_0001.wav         # 5–15 s audio clips
    └── <video_id>_seg_0001.txt         # Aligned final transcript (generated upon export)

results/<video_id>/
├── <video_id>_corpus.csv               # Primary corpus table (UTF-8 BOM, dtype=str)
├── <video_id>_corpus.json              # Structured JSON records
└── <video_id>_audit_log.json           # Complete tamper-evident human override audit trail
```

---

## 3. Data Schemas & Provenance

### 3.1 Corpus CSV Schema (`results/<video_id>/<video_id>_corpus.csv`)
All CSV files are written with `utf-8-sig` encoding (Excel and Arabic text safe) and parsed with `dtype=str, keep_default_na=False`:

| Column Name | Type / Values | Description |
| :--- | :--- | :--- |
| `segment_id` | String | Unique segment identifier, e.g. `video_1_seg_0001` |
| `video_id` | String | Source video dataset identifier |
| `segment_path` | String | Relative POSIX path to the sliced 16 kHz WAV clip |
| `start` | Float string | Start time in seconds (e.g. `108.780`) |
| `end` | Float string | End time in seconds (e.g. `118.750`) |
| `duration` | Float string | Clip length in seconds (5.0 to 15.0 s target) |
| `region_label` | `speech` / `mixed` / `music` | Acoustic class from Step 3 classification |
| `region_confidence`| Float string (0.0 to 1.0) | Classifier confidence score |
| `snr` | Float string | Estimated SNR in dB |
| `quality` | `clean` / `noisy` | Quality classification (threshold >= 20.0 dB) |
| `transcript_a` | Arabic text | Raw Whisper `large-v3` transcript (immutable) |
| `transcript_b` | Arabic text | Raw Cohere Arabic INT8 transcript (immutable) |
| `final_transcript` | Arabic text | Accepted transcript (auto-selected or human-corrected) |
| `wer` | Float string (0.0 to 1.0) | Word error rate between normalized transcripts |
| `cer` | Float string (0.0 to 1.0) | Character error rate between normalized transcripts |
| `word_diff_count` | Integer string | Number of differing words |
| `status` | `accepted` / `manual_review` / `difficult` | Corpus inclusion status |
| `decision_reason` | String | Machine or human decision rationale |
| `annotation_source`| `auto` / `human` | Provenance of `final_transcript` |
| `human_modified` | `true` / `false` | Flag indicating human manual override |
| `reviewed_by` | String | Annotator identity (e.g. `Omar Mohamed`) |
| `review_notes` | String | Optional annotator observations |

### 3.2 Audit Log Schema (`results/<video_id>/<video_id>_audit_log.json`)
Every human edit (transcript change, label override, cut move, split, merge, delete, or manual addition) appends an event record:

```json
[
  {
    "timestamp": "2026-11-21T01:50:00.000000+00:00",
    "video_id": "video_1",
    "segment_id": "video_1_seg_0010",
    "reviewed_by": "Omar Mohamed",
    "action": "update",
    "changes": {
      "final_transcript": {
        "old": "والفجر والعشاء بدرجة الشمس",
        "new": "والفجر والعشا بدرجة الشمس تحت الأفق"
      },
      "status": {
        "old": "manual_review",
        "new": "accepted"
      }
    }
  }
]
```

---

## 4. Egyptian & Dialectal Arabic CER Normalization Rules

The legacy MMS baseline defaulted to formal MSA orthography and stripped punctuation, which inflated CER/WER on Egyptian dialects. Engine B is now Cohere Arabic INT8, which emits punctuation and handles dialects; the UI's evaluation normalization still strips punctuation before comparison.

To prevent unnecessary routing of clean dialectal clips to manual review:
1. `normalize_arabic_for_eval(text: str) -> str`:
   - Normalizes all forms of Alef (`أ`, `إ`, `آ`, `ٱ`) to plain Alef (`ا`).
   - Normalizes Ta Marbuta (`ة`) to Ha (`ه`).
   - Normalizes Alef Maqsura (`ى`) to Ya (`ي`).
   - Strips Arabic diacritics (tashkeel: fathatan, damma, kasra, shadda, sukun, etc.) and tatweel (`ـ`).
   - Strips all punctuation marks (`؟`, `،`, `.`, `!`, `:`, `؛`, quotation marks, dashes).
   - Collapses irregular whitespace.
2. **Smart Auto-Accept Decision Rules:**
   - **Identical / Near-Identical:** Auto-accepted if normalized `CER <= 0.02`.
   - **Dialectal Auto-Accept:** Auto-accepts Whisper (`transcript_a`) as `final_transcript` when normalized `CER <= 0.08` across any clip, OR `CER <= 0.12` when `quality == "clean"` and `snr >= 20.0 dB`.
   - **Manual Review:** Segments with <= 3 word differences route to `manual_review`.
   - **Difficult:** Segments with > 3 word differences or low SNR route to `difficult`.

Raw stored `transcript_a` and `transcript_b` are **never altered**, preserving dialectal orthography for downstream training.

---

## 5. Rapid-Review Keyboard Shortcuts & Auto-Advance

The studio injects a zero-overhead DOM key listener enabling rapid keyboard-only review:

| Shortcut | Action | Description |
| :--- | :--- | :--- |
| `Alt + 1` | **Use Whisper (A)** | Pre-fills the final editor with Whisper `large-v3` transcript |
| `Alt + 2` | **Use engine B (Cohere)** | Pre-fills the final editor with the Cohere Arabic INT8 transcript |
| `Ctrl + Enter` | **Save & Advance** | Saves the override, marks `accepted`, logs audit event, and auto-advances to the next unreviewed clip |

---

## 6. DSP Boundary Waveform & Cut Inspection

`plot_clip_waveform()` renders the full `±2.0s` context window from `data/processed/<video_id>.wav`:
- **Active Segment Shading:** The active interval `[start, end]` is shaded in soft indigo (`#6366F1`) while surrounding context is shaded in subtle gray (`#94A3B8`).
- **Crimson Cut Markers:** Vertical dashed crimson lines (`#DC2626`) mark the exact start and end cut points.
- **Audio Verification:** Annotators can play the isolated clip alongside the context audio to verify no word onsets or codas were truncated by VAD pauses.
- **Primary Player:** The isolated clip is highlighted as the primary review player; the ±2s context player is deliberately secondary and only for boundary checks.
- **Stable Audio Keys:** Both players receive per-segment, content/mtime-derived keys, so switching quickly between segments cannot leave a stale `0:00` player behind.
- **Live Download Progress:** The sidebar streams yt-dlp and Steps 1–4 stage lines directly into a progress bar instead of hiding them behind a blocking spinner.
- **Dataset Source Link:** The active dataset shows a small clickable `Source link` underneath it, read from `data/raw/<video_id>_metadata.json`.
- **Persistent Editor State:** Transcript, label, quality, notes, cut bounds, split point, and region-border inputs are keyed per segment/video. Returning to a reviewed clip shows the last saved values in the boxes, not a stale shared widget state.
- **Cut Preview:** Proposed bounds can be played before applying, with ±0.1s nudge buttons and a reset to the saved bounds.

---

## 7. Execution Guide

### Launch Annotation Web Studio
```powershell
# From the repository root with virtual environment activated:
streamlit run src/annotation/app.py
```

### End-to-End CLI Pipeline
```powershell
# 1. Steps 1–4: Ingestion, audio standardization, regions & segmentation
python run_audio_pipeline.py --url "https://www.youtube.com/watch?v=..." --id video_1

# 2. Steps 5–6: SNR computation & dual-ASR transcription
python run_snr_asr_pipeline.py --video-id video_1

# 3. Steps 7–8: Open the studio to review remaining manual_review segments and export
streamlit run src/annotation/app.py
```
