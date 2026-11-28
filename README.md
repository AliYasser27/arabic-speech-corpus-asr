# Labelled Arabic Speech Corpus — SNR & Dual-ASR Verification

[![Tests](https://github.com/AliYasser27/arabic-speech-corpus-asr/actions/workflows/tests.yml/badge.svg)](https://github.com/AliYasser27/arabic-speech-corpus-asr/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Domain](https://img.shields.io/badge/Speech%20Processing-Arabic%20ASR-purple)

**Portfolio slice of an EECE Speech Processing course project.** I was **Student 2**, responsible for **Steps 5–6**: signal-quality estimation, two Arabic ASR engines, text normalization, and the agreement rule that decides whether a clip is accepted, needs a human, or is difficult.

![Pipeline UI, spectrogram and corpus statistics](assets/demo.gif)

---

## What I built

| Area | Contribution |
|---|---|
| **Step 5 — SNR** | Two independent estimators per 5–15 s clip: frame-energy SNR (25 ms / 10 ms frames, P10 noise / P70 speech) and blind WADA-SNR (Kim & Stern, 2008). Values clamped to `[-10, 60] dB`; primary SNR = mean of both; `clean` if `>= 20 dB`. |
| **Step 6 — ASR** | Sequential, low-VRAM transcription with **Whisper large-v3** (`faster-whisper`, `int8_float16`) and **Cohere Arabic INT8** (`transformers` + bitsandbytes, CUDA-only). Whisper and Cohere never share GPU memory. |
| **Arabic normalization** | Deterministic rules before comparison: strip diacritics/tatweel, unify hamzas → `ا`, `ة → ه`, `ى → ي`, remove punctuation, map Arabic-Indic digits to ASCII. |
| **Agreement rule** | `jiwer` WER/CER + word-diff alignment → `accepted`, `manual_review`, or `difficult`. Strict rule: identical or CER ≤ 2%; dialectal tolerance: CER ≤ 8% (≤ 12% on clean audio); ≤ 3 word diffs → human review; > 3 → difficult. |
| **Robust runner** | Four sequential stages, per-engine resume, retry of failed/silently-empty rows, error fields (`asr_a_error`, `asr_b_error`), all-empty ASR exit code 2, `--overwrite`, `--limit`, `--snr-threshold`. |
| **Handoff contract** | 32-field corpus CSV/JSON with UTF-8 BOM; consumed by the Streamlit annotation studio through a 16-column migration layer. |

The second engine was originally Meta MMS in the course brief. I replaced it with Cohere Arabic INT8 after our real Windows run showed stronger dialect accuracy; the architecture, CSV columns, statuses and UI contract were kept unchanged.

---

## Architecture

```text
Student 1 (Steps 1–4)
  16 kHz mono WAV clips, 5–15 s, cut at VAD pauses
        │
        ▼
Step 5 (me)  ── energy SNR + WADA-SNR ──> snr, quality
        │
        ▼
Step 6 (me)  ── Whisper A ──────────────> transcript_a
             ── Cohere B (after unload)─> transcript_b
        │
        ▼
normalize → jiwer WER/CER → status + final_transcript
        │
        ▼
results/<video>/<video>_corpus.csv + .json
        │
        ▼
Student 3 (Steps 7–8) annotation studio + audit log + release ZIP
```

The 4 GB GTX 1650 constraint drove the sequential design: SNR on CPU, Whisper on GPU, unload + `empty_cache()`, Cohere on GPU, unload, then agreement on CPU.

---

## Results from the submitted project

Across 3 Arabic videos (218.78 min raw audio, 814 retained segments):

| Metric | Value |
|---|---|
| Mean SNR | **29.20 dB** |
| Auto-accepted | **252 clips (30.96%)** |
| Human-verified | **562 clips (69.04%)** |
| Unresolved / difficult after review | **0** |
| Segment duration compliance | **100% within [5, 15] s** |

Lecture corpus (`Project_step7`) detail: mean SNR **36.37 ± 5.41 dB**, **91.2% clean**, 319 segments, 118 auto-accepted and 201 human-checked. Full tables, histograms and the 10-minute manual audit are in [`docs/Project_Report_G6.pdf`](docs/Project_Report_G6.pdf).

---

## Tech stack

Python · NumPy · pandas · soundfile · jiwer · faster-whisper / CTranslate2 · Transformers · bitsandbytes · PyTorch (CUDA 12.6) · Streamlit · Git/GitHub Actions

---

## Repo layout

```text
run_audio_pipeline.py          Student 1 entry point (Steps 1–4)
run_snr_asr_pipeline.py        MY entry point (Steps 5–6)
src/snr/snr_estimator.py       MY two SNR estimators + clean/noisy label
src/asr/text_normalization.py  MY Arabic normalization rules
src/asr/agreement.py           MY reference agreement rule
src/asr/transcribers.py        Whisper + Cohere + legacy MMS wrappers
src/utils/device.py            Low-VRAM CUDA/CPU helpers
src/utils/segment_io.py        Shared 32-column CSV contract
src/annotation/                Student 3 Streamlit studio
tests/                         88 unit/integration tests
docs/student2_snr_asr.md       MY technical notes / report basis
docs/Project_Report_G6.pdf      Submitted IEEE-style team report
docs/Course_Project_Specification.pdf
tools/export_code_as_txt.py    Generates .txt copies for submission portals
```

---

## Quick start

```bash
git clone https://github.com/AliYasser27/arabic-speech-corpus-asr.git
cd arabic-speech-corpus-asr

# PyTorch is intentionally excluded from requirements.txt.
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt

# Steps 5–6 for one dataset (Student 2 pipeline)
python run_snr_asr_pipeline.py --video-id Project_step7 --limit 20

# Full annotation studio
streamlit run src/annotation/app.py --server.headless true
```

Useful knobs: `--snr-threshold`, `--snr-aggregation mean|energy|wada`, `--whisper-model medium`, `--beam-size 1`, `--overwrite`, `--allow-empty-asr`.

Run the test suite:

```bash
python -m unittest discover -s tests -t .
```

Generate `.txt` copies of every source file for upload portals:

```bash
python tools/export_code_as_txt.py --out submission/code_txt
```

---

## Documentation

- [Student 2 technical notes](docs/student2_snr_asr.md)
- [Detailed contribution map](docs/STUDENT_2_CONTRIBUTIONS.md)
- [Submitted team report](docs/Project_Report_G6.pdf)
- [Course specification](docs/Course_Project_Specification.pdf)
- [Full project README](docs/PROJECT_README.md)
- [Attribution](ATTRIBUTION.md)

---

## Attribution

This is a curated portfolio copy of a three-student team project. See [`ATTRIBUTION.md`](ATTRIBUTION.md) for the full team and source repository. My ownership is Steps 5–6 described above.
