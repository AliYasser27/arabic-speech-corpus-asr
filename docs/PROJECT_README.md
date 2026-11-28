# Labelled Arabic Speech Corpus

An end-to-end Digital Signal Processing (DSP) and Automatic Speech Recognition (ASR) pipeline that transforms raw online videos into a **labelled, noise-classified, pause-aligned Arabic speech corpus**:

`Video URL` $\rightarrow$ `16 kHz Mono WAV` $\rightarrow$ `Audio Region Classification (PANNs)` $\rightarrow$ `Pause-Aligned Segmentation (Silero VAD)` $\rightarrow$ `SNR & Dual-ASR (Whisper + Cohere)` $\rightarrow$ `Human Review UI & Final Dataset`

---

## Pipeline Overview & Current Status

| Step | Stage | Core Tool / Model | Entry Point | Status |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Video & Metadata Ingestion** | `yt-dlp` | `src/downloader/video_downloader.py` | Ready |
| **2** | **Audio Standardization (16 kHz Mono PCM)** | `FFmpeg` | `src/audio/audio_extractor.py` | Ready |
| **3** | **Region Classification & Spectrogram** | `PANNs` + `Librosa` | `src/segmentation/region_classifier.py` | Ready |
| **4** | **Pause-Aligned Speech Segmentation (5–15 s)** | `Silero VAD` | `src/segmentation/speech_segmenter.py` | Ready |
| **1–4** | **Unified Preprocessing Orchestrator** | All above | `run_audio_pipeline.py` | **Ready (Run this first)** |
| **5** | **SNR Estimation (Clean vs. Noisy)** | `NumPy` / `SciPy` / `WADA-SNR` | `src/snr/snr_estimator.py` | **Ready** |
| **6** | **Dual ASR & Arabic Text Normalization** | `faster-whisper` + `Cohere INT8` + `jiwer` | `src/asr/` | **Ready** |
| **5–6** | **Quality & ASR Orchestrator** | All above | `run_snr_asr_pipeline.py` | **Ready** |
| **7–8** | **Human Annotation UI & Corpus Export** | `Streamlit` | `src/annotation/app.py` | **Ready** |

---

## Quick Start (Windows + NVIDIA GPU)

For the target machine (Windows, GTX 1650, 4 GB VRAM), run from PowerShell in
the repository root:

```powershell
# 1) Environment
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1

# 2) PyTorch FIRST (CUDA 12.4 build; requirements.txt excludes it on purpose)
python -m pip install --upgrade pip
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126

# 3) Everything else
python -m pip install -r requirements.txt
# Upgrading an existing venv from the old MMS setup? Use:
# python -m pip install --upgrade -r requirements.txt

# 4) Run everything from the repo root and verify the environment
$env:PYTHONPATH = (Get-Location).Path
python check_setup.py
python -m unittest discover -s tests -t . -v

# 5) Steps 1–4 (download + 16 kHz WAV + regions + 5–15 s segments)
python run_audio_pipeline.py --url "<YOUTUBE_URL>" --id video_1

# 6) Steps 5–6 (SNR + Whisper + Cohere + agreement rule)
python run_snr_asr_pipeline.py --video-id video_1

# 7) Steps 7–8 (Human Review Studio & Dataset Release ZIP)
streamlit run src/annotation/app.py
```

Results appear in `results/video_1/video_1_corpus.csv` (plus `.json`).
See [section 1](#1-setup-common-to-everything) for details and
[section 3.5](#35-4-gb-vram-strategy-gtx-1650) for the 4 GB VRAM strategy.

> **After any failed ASR run, rerun with `--overwrite`.** The default
> `--resume` intentionally reuses finished rows, and the runner now retries
> missing/failed/silently-empty ASR rows and exits non-zero when every
> transcript is empty. See [section 3.7](#37-recovering-from-a-failed-asr-run).

---

## Team Responsibilities

| Member | Assigned Modules | Deliverables |
| :--- | :--- | :--- |
| **Abdullah Nasser** | **Steps 1–4** | Video downloader, 16 kHz audio standardization, PANNs region classification, aligned spectrograms, and 5–15 s Silero VAD segmentation |
| **Ali Yasser** | **Steps 5–6** | Segment SNR estimation (`Clean`/`Noisy`), dual ASR inference (`Whisper` + `Cohere INT8`), Arabic text normalization, and agreement filtering |
| **Omar Mohamed** | **Steps 7–8** | Interactive human review web interface, manual transcript/label override, and final CSV + WAV dataset packaging |

*All team members collaborate on processing the three 1-hour source videos, manual quality verification, WER/CER evaluation, and the final IEEE report.*

---

## Repository Layout

```text
Labelled-Speech-Corpus/
├── src/
│   ├── downloader/
│   │   └── video_downloader.py       # Step 1: Download source video & extract metadata JSON
│   ├── audio/
│   │   ├── audio_extractor.py        # Step 2: Convert video to 16 kHz, mono, 16-bit PCM WAV
│   │   └── spectrogram_visualizer.py # Step 3B: Log-Mel spectrogram with color-coded region overlays
│   ├── segmentation/
│   │   ├── region_classifier.py      # Step 3A: 1-sec window classification (speech/music/silence/mixed)
│   │   └── speech_segmenter.py       # Step 4: 5–15 s VAD segmentation at natural pauses (180 ms edge pad)
│   ├── snr/
│   │   └── snr_estimator.py           # Step 5: Energy-based + WADA-SNR, clean/noisy label
│   ├── asr/
│   │   ├── transcribers.py            # Step 6: faster-whisper (large-v3) + Cohere Arabic INT8
│   │   ├── text_normalization.py      # Step 6: Arabic normalization rules
│   │   └── agreement.py               # Step 6: jiwer WER/CER + accepted/manual_review/difficult
│   ├── annotation/                    # Steps 7–8: Human review UI & final dataset export
│   ├── utils/
│   │   ├── device.py                  # CUDA detection / VRAM helpers (low-VRAM defaults)
│   │   └── segment_io.py              # Shared corpus CSV/JSON I/O for Steps 5–8
│   └── main.py                        # Full end-to-end pipeline entry point
├── data/                              # Local media & intermediate artifacts (git-ignored)
│   ├── raw/                           # <video_id>.mp4 + <video_id>_meta.json
│   ├── processed/                     # <video_id>.wav, _regions.json, _spectrogram.png, _segments.json
│   └── segments/                      # <video_id>/<video_id>_seg_0001.wav ...
├── results/                           # Final verified corpus CSVs & audio exports (git-ignored)
├── tests/                             # Unit and integration tests
├── notebooks/                         # Exploratory experiments
├── docs/                              # Architecture notes & handoff specs
├── reports/                           # IEEE paper draft & evaluation figures
├── run_audio_pipeline.py              # One-command runner for Steps 1–4
├── run_snr_asr_pipeline.py            # One-command runner for Steps 5–6
├── check_setup.py                     # Environment / CUDA / VRAM diagnostic
└── requirements.txt                   # Dependencies (PyTorch installed separately — see 1.4)
```

---

## 1. Setup (Common to Everything)

### 1.1 Prerequisites

| Requirement | Needed For | Notes |
| :--- | :--- | :--- |
| **Git** | everything | [git-scm.com/downloads](https://git-scm.com/downloads) |
| **Python 3.10 – 3.12** | everything | Verify with `python --version` |
| **FFmpeg** | Step 2 audio extraction & `yt-dlp` merging | Must be on system `PATH` (`ffmpeg -version`). Install via `winget install Gyan.FFmpeg` (Windows) or `sudo apt install ffmpeg` (Linux) |
| **NVIDIA GPU + CUDA 12.x driver** | Step 6 ASR (`Whisper` / `Cohere INT8`) *required for engine B* | Tested target: GTX 1650 (4 GB VRAM). CPU only works for SNR / `--skip-asr` smoke tests. |

> **GPU note (GTX 1650, 4 GB VRAM):** Steps 5–6 load **one model at a time** and
> free the CUDA cache between passes. Defaults are already tuned for 4 GB:
> Whisper `large-v3` with `int8_float16` and Cohere Arabic INT8 via bitsandbytes.
> Engine B (Cohere) requires CUDA; Whisper alone can run on CPU. If Windows still
> reports an OOM, see [3.5](#35-4-gb-vram-strategy-gtx-1650).

### 1.2 Clone the Repository

```bash
git clone https://github.com/abdullah-nasser-05/Labelled-Speech-Corpus.git
cd Labelled-Speech-Corpus

# Student 2 Steps 5–6 handoff branch (use develop/main after the PR is merged)
git checkout feature/student-2-snr-asr
```

### 1.3 Create & Activate Virtual Environment

```powershell
# Windows (PowerShell) — replace py -3.12 with any installed 3.10–3.12
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1

# If PowerShell blocks activation scripts, allow it for this terminal only:
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

```bash
# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 1.4 Install the CUDA-enabled PyTorch Wheel (Windows / GTX 1650)

`requirements.txt` deliberately **excludes** `torch`/`torchaudio`, because the
default PyPI wheels are CPU-only. Install the CUDA build **first**:

```powershell
python -m pip install --upgrade pip

# CUDA 12.6 wheels; Cohere's transformers 5.x needs torch >= 2.7
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
```

Verify the GPU is visible:

```powershell
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

Expected output for the target machine:

```text
2.14.1+cu126
CUDA: True
NVIDIA GeForce GTX 1650
```

> **`torch >= 2.7` is required** by `transformers` 5.x: older cu124 builds stop at
> torch 2.6 and fail with `module 'torch' has no attribute 'float8_e8m0fnu'`.
> If the `cu126` index is unavailable, use a newer CUDA 12.x index from
> <https://pytorch.org/get-started/locally/>. Whisper can run on CPU, but engine B
> (Cohere INT8) requires CUDA and has no CPU fallback.

### 1.5 Install the Remaining Dependencies

```powershell
python -m pip install -r requirements.txt
```

Because PyTorch is already installed, pip keeps your CUDA build and only adds
the project libraries (yt-dlp, librosa, PANNs, Silero VAD, faster-whisper,
transformers, accelerate, jiwer, …).

> **Keep the pinned ranges.** The Step 5–6 versions in `requirements.txt` were
> validated on Windows with a GTX 1650. In particular `av<16`,
> `transformers<4.49`, `huggingface-hub<1.0` and `tokenizers<0.22` prevent the
> exact crashes documented in [section 7 of the Student 2
> notes](docs/student2_snr_asr.md#7-validated-windows--gtx-1650-field-fixes).
> Do not `pip install -U` those packages independently.
>
> If pip tries to compile PyAV from source on Windows, force a binary wheel:
> `python -m pip install --only-binary=:all: "av>=13,<16" soundfile`.

### 1.6 Set `PYTHONPATH` & Verify the Environment

Run every command from the repository root with `PYTHONPATH` set to that root:

```powershell
# Windows (PowerShell)
$env:PYTHONPATH = (Get-Location).Path
```

```bash
# Linux / macOS
export PYTHONPATH=$(pwd)
```

Run the built-in diagnostic (checks every library, the CUDA device and the
low-VRAM settings the Steps 5–6 runner will use):

```powershell
python check_setup.py
```

Expected tail of the output on the target machine:

```text
PyTorch / CUDA
--------------------------------------------------------------------
[ OK ]  torch 2.14.1+cu126
[ OK ]  CUDA available       : True
[ OK ]  GPU                  : NVIDIA GeForce GTX 1650
[ OK ]  VRAM                 : 4.0 GB
...
Steps 5-6 runtime
--------------------------------------------------------------------
        device               : cuda (NVIDIA GeForce GTX 1650, 4.0 GB VRAM)
        low-VRAM mode        : True
        Whisper compute_type : int8_float16
        strategy             : Whisper and Cohere INT8 load sequentially
...
RESULT: all required libraries are importable.
```

If `torch` shows up as missing or `CUDA available: False`, fix that before
running Steps 5–6 (see [section 5](#5-troubleshooting)).

*(Note: on the first execution of Step 3 and Step 4, PANNs and Silero VAD
download and cache their checkpoints automatically.)*

### 1.7 Run the Unit Tests

```powershell
# Windows (PowerShell)
$env:PYTHONPATH = (Get-Location).Path
python -m unittest discover -s tests -t . -v
```

```bash
# Linux / macOS
PYTHONPATH=$(pwd) python -m unittest discover -s tests -t . -v
```

The Steps 5–6 tests use fake ASR back-ends, so they run without a GPU or any
model download (only `numpy`, `soundfile` and `jiwer` are required).

### 1.8 Git Bash (alternative to PowerShell)

Git Bash uses `source` to activate the venv, and `PYTHONPATH` must be a
**Windows-style path** — plain `$(pwd)` returns `/c/Users/...`, which Python on
Windows cannot read. Use `pwd -W` (or `cygpath -w "$(pwd)"`):

```bash
cd /c/Users/<YOU>/Labelled-Speech-Corpus   # or wherever you cloned it
py -3.12 -m venv venv
source venv/Scripts/activate

python -m pip install --upgrade pip
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt

# Validated Cohere stack on Windows/GTX 1650:
# torch 2.14.1+cu126 · transformers 5.10.4 · accelerate 1.16.0 · bitsandbytes 0.50.2

export PYTHONPATH="$(pwd -W)"             # e.g. C:/Users/<YOU>/Labelled-Speech-Corpus
python check_setup.py
python -m unittest discover -s tests -t . -v
```

On Windows, `src/utils/device.py` now adds `torch/lib`,
`nvidia/cublas/bin` and `nvidia/cudnn/bin` to the DLL search path automatically
before CTranslate2 loads, so no manual PATH edit is normally needed. If you are
debugging an older checkout, the manual fallback for the current shell is:

```bash
export PATH="$PWD/venv/Lib/site-packages/torch/lib:$PATH"
```

Then run the pipeline exactly as in section 3 (the commands are shell-agnostic).

---

## 2. Running Steps 1–4 (Ingestion, Classification & Segmentation)

Any team member can run Steps 1–4 on a chosen video URL using a single command to generate clean, pause-aligned speech clips for downstream processing.

### 2.1 End-to-End Execution (Recommended)

```bash
python run_audio_pipeline.py --url "<VIDEO_URL>" --id <VIDEO_ID>
```

**Example:**

```bash
python run_audio_pipeline.py --url "https://www.youtube.com/watch?v=EXAMPLE_ID" --id vid_001
```

**Optional Flags:**
- `--spec-sec <FLOAT>`: Number of seconds rendered in the aligned Log-Mel spectrogram plot (default: `30.0`).

### 2.2 Running Individual Modules (For Debugging)

Each module can also be executed standalone from the project root:

```bash
python src/ingestion/video_downloader.py          # Step 1
python src/audio/audio_extractor.py               # Step 2
python src/segmentation/region_classifier.py      # Step 3A
python src/audio/spectrogram_visualizer.py        # Step 3B
python src/segmentation/speech_segmenter.py       # Step 4
```

---

## 3. Running Steps 5–6 (SNR Estimation & Dual ASR)

Steps 5–6 consume Student 1's manifest (`data/processed/<VIDEO_ID>_segments.json`)
and the 5–15 s WAV clips, and produce the corpus rows consumed by the
annotation app (Steps 7–8).

> **Prerequisites:** run `run_audio_pipeline.py` first, and install the ASR
> extras (`faster-whisper`, `transformers`, `accelerate`). A CUDA GPU is
> strongly recommended for three one-hour videos; CPU works for testing with
> `--limit`.

### 3.1 End-to-End Execution (Recommended)

```powershell
python run_snr_asr_pipeline.py --video-id vid_001
```

**Multiple videos in one run:**

```powershell
python run_snr_asr_pipeline.py --video-id video_1 video_2 video_3
```

**Common flags:**

| Flag | Default | Purpose |
| :--- | :--- | :--- |
| `--snr-threshold <dB>` | `20.0` | `clean` if primary SNR ≥ threshold |
| `--snr-aggregation {mean,energy,wada}` | `mean` | Which estimate drives the label |
| `--whisper-model <size>` | `large-v3` | Any `faster-whisper` model (`medium`/`small` lower VRAM) |
| `--whisper-compute-type <type>` | `auto` | `auto` → `int8_float16` on CUDA, `int8` on CPU; can force `float16`, `int8`, `float32` |
| `--beam-size <N>` | `5` | Whisper decoding beam width |
| `--mms-model` / `--asr-b-model <hf-id>` | `NAMAA-Space/cohere-transcribe-arabic-07-2026-int8` | Engine B checkpoint |
| `--mms-lang` / `--asr-b-lang <code>` | `ar` | Engine B language (`ar`/`ara` or `en`/`eng`) |
| `--device {auto,cuda,cpu}` | `auto` | Inference device (auto-detects CUDA) |
| `--hf-cache-dir <path>` | HF default | Model cache root (Whisper + Cohere) |
| `--skip-snr` / `--skip-asr` | off | Run only one of the two steps |
| `--limit <N>` | all | Smoke-test the first N segments |
| `--resume` / `--no-resume` | resume | Reuse rows already in the corpus CSV |
| `--overwrite` | off | Ignore cached rows and rebuild from scratch (use after fixing ASR) |
| `--allow-empty-asr` | off | Permit an all-empty ASR result (genuinely silent corpus only) |
| `--manifest <path>` | auto | Explicit segment manifest (single video) |
| `--segments-dir <path>` | `data/segments` | Root used to resolve WAV paths |

**SNR only (no GPU needed):**

```powershell
python run_snr_asr_pipeline.py --video-id vid_001 --skip-asr
```

**Quick smoke test (first 20 segments):**

```powershell
python run_snr_asr_pipeline.py --video-id vid_001 --limit 20
```

### 3.2 Outputs

```text
results/<VIDEO_ID>/
├── <VIDEO_ID>_corpus.csv      # Primary handoff to the annotation app (UTF-8 BOM for Excel)
└── <VIDEO_ID>_corpus.json     # Same records as a JSON list
```

Each row contains Student 1's fields **plus** `snr`, `snr_energy_db`,
`snr_wada_db`, `snr_threshold_db`, `snr_aggregation`, `quality`,
`transcript_a/b`, `transcript_a/b_normalized`, `wer`, `cer`,
`word_diff_count`, `final_transcript`, `status`, `decision_reason`,
`asr_a_model/b_model` and the audit fields `annotation_source`,
`human_modified`, `reviewed_by`, `review_notes`.

The CSV has 32 columns and a UTF-8 BOM (`utf-8-sig`), so Arabic text opens
correctly in Excel. `final_transcript` is intentionally **empty** for
`manual_review` and `difficult`; the UI must not treat that as a load error.

At the end of every run the console prints an ASR diagnostic line:

```text
ASR diagnostics : failures=0, empty A=0, empty B=0, both empty=0, all empty=False
```

If every transcript is empty, the process prints `[FAILED] ...` and exits with
code `2` instead of silently reporting a usable corpus. The CSV/JSON are still
written so you can inspect `asr_a_error` / `asr_b_error`. A warning is also
printed when one engine is empty for **all** segments.

The full schema, method parameters and threshold justification live in
[`docs/student2_snr_asr.md`](docs/student2_snr_asr.md).

### 3.3 Segment Statuses

| Status | Meaning | `final_transcript` |
| :--- | :--- | :--- |
| `accepted` | transcripts identical after normalization, or CER ≤ 2 % | filled |
| `manual_review` | ≤ 3 differing words — annotator listens and chooses/corrects | empty |
| `difficult` | > 3 differing words (or both transcripts empty) | empty |

The annotation app must keep `transcript_a`/`transcript_b` intact after human
correction and set `annotation_source="human"`, `human_modified=true`,
`reviewed_by`, then `status="accepted"` once a final transcript exists.

### 3.4 Models & Caching

* Whisper weights are downloaded once by `faster-whisper` (Hugging Face cache).
* `NAMAA-Space/cohere-transcribe-arabic-07-2026-int8` (~2.35 GB) is downloaded
  once by `transformers` with bitsandbytes INT8 weights; CUDA is required.
* Set `HF_HOME` or pass `--hf-cache-dir` to relocate the cache (recommended on
  Windows so both engines share one folder, e.g.
  `--hf-cache-dir D:\models\hf`).

### 3.5 4 GB VRAM Strategy (GTX 1650)

The runner never keeps two models on the GPU at the same time:

```text
Stage 1  SNR            NumPy only (no GPU)
Stage 2  Whisper pass   load large-v3 → transcribe all pending clips → unload
Stage 3  Cohere pass    load Arabic INT8 → transcribe all pending clips → unload
Stage 4  Agreement      pure Python / jiwer → write CSV + JSON
```

Between stages the runner calls `unload()` (drops the model references) and
`torch.cuda.empty_cache()`, so Whisper and Cohere never share VRAM.

| Knob | Default on CUDA | Why |
| :--- | :--- | :--- |
| Whisper `compute_type` | `int8_float16` | int8 weights + fp16 activations: `large-v3` fits in ~2 GB |
| Cohere engine B weights | bitsandbytes INT8 | ~2.35 GB; CUDA only, no CPU fallback |
| Whisper beam | `5` | Lower to `1` for speed/VRAM headroom |
| Whisper context | `condition_on_previous_text=False`, `vad_filter=False` | clips are independent and already VAD-cut |

If you still hit `CUDA out of memory`, escalate in this order:

```powershell
# 1) smaller encoder, same low-VRAM precision
python run_snr_asr_pipeline.py --video-id video_1 --whisper-model medium

# 2) run in small batches, keeping every finished row (resume is the default)
python run_snr_asr_pipeline.py --video-id video_1 --limit 50

# 3) last resort: run both ASR engines on CPU (slow but safe)
python run_snr_asr_pipeline.py --video-id video_1 --device cpu
```

An OOM during a single segment is handled automatically: that engine reloads
on CPU and retries the clip once, so a long run does not abort.

### 3.6 Resume Behaviour

`--resume` (default) reads the existing corpus CSV and skips rows that already
have the requested fields:

* SNR rows are reused when `snr` and `quality` are present.
* ASR rows are reused per engine (`asr_a_model` / `asr_b_model`), so an
  interrupted run loads Whisper only if Whisper results are missing, and engine B
  only if its own results are missing.
* Segments whose previous transcription failed (non-empty `asr_*_error`) are
  retried on the next run.
* Rows with **silently empty** transcripts (`decision_reason="empty_transcripts"`)
  are also retried, so a bad run cannot be replayed forever from the cache.
  A warning lists how many cached rows will be retried.
* `--overwrite` ignores the cache completely. Use it after changing models,
  installing the fixes below, or whenever the diagnostic line looks wrong.
* `--allow-empty-asr` disables the all-empty failure exit and the automatic
  retry of empty rows. Use it only when the source clips are genuinely silent.
* Rows edited by a human (`annotation_source="human"`) are never overwritten by
  the agreement stage.

### 3.7 Recovering from a failed ASR run

The dangerous historical failure mode was a run that printed
`[STEPS 5–6 COMPLETE]` with **every** `transcript_a` / `transcript_b` empty.
That now fails loudly (exit code `2`) and prints the diagnostic counts. Recover
in this order:

1. **Read the diagnostic line and `asr_a_error` / `asr_b_error`.** Common causes
   and exact fixes are in [section 5](#5-troubleshooting) and [section 7 of the
   Student 2 notes](docs/student2_snr_asr.md#7-validated-windows--gtx-1650-field-fixes).
2. **Fix the environment** (PyAV wheel, CUDA DLLs, INT8 runtime, package pins).
3. **Rebuild the output instead of resuming stale rows:**

   ```powershell
   python run_snr_asr_pipeline.py --video-id video_1 --overwrite
   ```

   Deleting `results/video_1/` has the same effect.
4. **Smoke-test before a full run:**

   ```powershell
   python run_snr_asr_pipeline.py --video-id video_1 --limit 3 --overwrite
   ```

5. Confirm the new diagnostic line says `all empty=False` before handing the CSV
   to the annotation app.

---

## 4. Output Artifacts & Downstream Handoff Contract (Steps 5–8)

Running `run_audio_pipeline.py` for `<VIDEO_ID>` generates the following standardized directory tree:

```text
data/
├── raw/
│   ├── <VIDEO_ID>.mp4                     # Source video file
│   └── <VIDEO_ID>_meta.json               # Title, channel, URL, duration, upload date, license
├── processed/
│   ├── <VIDEO_ID>.wav                     # Standardized 16 kHz, Mono, 16-bit PCM audio
│   ├── <VIDEO_ID>_regions.json            # 1-sec timeline labels (speech/music/silence/mixed)
│   ├── <VIDEO_ID>_spectrogram.png         # Log-Mel spectrogram with vertical region boundaries
│   └── <VIDEO_ID>_segments.json           # Master manifest consumed by Steps 5–8
└── segments/
    └── <VIDEO_ID>/
        ├── <VIDEO_ID>_seg_0001.wav        # Pause-aligned clip (5–15 s, 180 ms edge silence)
        ├── <VIDEO_ID>_seg_0002.wav
        └── ...
```

### 4.1 Audio Clip Guarantees (`data/segments/<VIDEO_ID>/*.wav`)

| Property | Specification |
| :--- | :--- |
| **Audio Format** | `16000 Hz` sample rate, `1 channel` (Mono), `PCM_16` (`16-bit`) |
| **Segment Duration** | Strictly bounded within `[5.0 s, 15.0 s]` |
| **Boundary Hygiene** | Cut only at genuine `Silero VAD` pauses (`>= 220 ms`), padded with `0.18 s` edge silence margins, and smoothed with a `15 ms` linear fade-in/out |
| **Content Filtering** | Only `"speech"` and `"mixed"` regions from Step 3 are included (`"music"` and `"silence"` are automatically excluded) |

### 4.2 Segment Manifest Schema (`data/processed/<VIDEO_ID>_segments.json`)

Downstream modules (**Step 5–6 SNR/ASR runner**, **Step 7–8 Annotation UI**)
should load `<VIDEO_ID>_segments.json` as their primary input:

```json
[
  {
    "segment_id": "vid_001_seg_0001",
    "video_id": "vid_001",
    "segment_path": "data/segments/vid_001/vid_001_seg_0001.wav",
    "start": 12.45,
    "end": 21.80,
    "duration": 9.35,
    "region_label": "speech",
    "region_confidence": 0.9142
  }
]
```

### 4.3 Corpus CSV/JSON Contract (Student 3 / Steps 7–8)

The annotation app can consume **either** output:

* `results/<VIDEO_ID>/<VIDEO_ID>_corpus.csv` — primary, 32 stable columns,
  UTF-8 BOM, Arabic-safe in Excel.
* `results/<VIDEO_ID>/<VIDEO_ID>_corpus.json` — identical records as a JSON
  list (numbers and booleans already typed).

Use `segment_id` as the stable row key and resolve `segment_path` relative to
the repository root (the audio files are not copied into `results/`).
Load the CSV with `encoding="utf-8-sig"` and keep IDs/audit fields as strings:

```python
import pandas as pd

corpus = pd.read_csv(
    "results/video_1/video_1_corpus.csv",
    encoding="utf-8-sig",
    dtype=str,                 # preserve segment_id, dates, reviewed_by, ...
    keep_default_na=False,     # empty final_transcript must stay ""
)

review_queue = corpus[corpus["status"].isin(["manual_review", "difficult"])]
```

Minimal UI rules (full rationale in
[`docs/student2_snr_asr.md` §8](docs/student2_snr_asr.md#8-student-3-ui-handoff)):

1. Show `transcript_a` (Whisper) and `transcript_b` (Cohere) side by side with the
   audio. `final_transcript == ""` is expected for `manual_review` and
   `difficult`; it is a queue item, not a corrupt row.
2. Never overwrite `transcript_a`, `transcript_b`, or either `*_normalized`
   field. They are the evidence used for the report.
3. On save, write `final_transcript`, set `annotation_source="human"`,
   `human_modified=true`, fill `reviewed_by`, and set `status="accepted"` once a
   final transcript exists. `review_notes` is optional free text.
4. Preserve all columns and write the CSV back with `encoding="utf-8-sig"`.
5. Do not renumber `segment_id`; it links the row to
   `data/segments/<VIDEO_ID>/<segment_id>.wav`.
6. If an engine failed, `asr_*_error` explains why and its transcript may be
   empty. Prefer the working engine, but ask for a human correction rather than
   trusting an automatic merge.

### 4.4 Verified reference run

A real Windows/GTX 1650 run on 21 Egyptian-Arabic commentary segments (Sheikh
Samir Mustafa) produced:

| Check | Result |
| :--- | :--- |
| Rows / columns | 21 / 32 |
| Whisper + MMS transcripts (legacy baseline) | 21 non-empty each; 0 ASR errors |
| SNR labels | 21 `noisy` (mean primary SNR below the 20 dB default) |
| Status | 21 `difficult`, reason `very_different` |
| CER | 0.077–0.396, mean 0.252 |
| `final_transcript` | empty on all rows (waiting for human annotation) |

The original baseline used MMS (`ara`), which was strongly MSA-oriented and
produced phonetic/garbled text. Engine B is now Cohere Arabic INT8, so expect a
different status distribution; re-baseline before comparing metrics. This is exactly why the
pipeline routes `manual_review`/`difficult` rows to the human UI rather than
auto-accepting them. Use this file as a UI test fixture if you have access to
the run output; generated results are git-ignored.

### 4.5 Field-fix compatibility notes

The current commit includes the fixes from the Windows troubleshooting log:

* Whisper segments are decoded with `soundfile` and passed as 16 kHz mono
  float32 arrays, bypassing the PyAV `metadata_errors` crash; `av` is pinned
  `<16` as a second line of defence.
* Windows CUDA DLL folders (`torch/lib`, `nvidia/cublas/bin`,
  `nvidia/cudnn/bin`) are added automatically before CTranslate2 loads.
* Engine B loads Cohere with `device_map="auto"` + bitsandbytes INT8;
  CUDA is required and there is no CPU fallback.
* `requirements.txt` pins the validated `transformers 5.10` / `huggingface-hub` /
  `tokenizers` / `bitsandbytes` intersection for the Cohere engine.
* Silent ASR failures are detected, reported, retried on the next run, and
  turned into a non-zero exit when the whole corpus is empty.

---

## 5. Troubleshooting

| Problem | Fix |
| :--- | :--- |
| `ModuleNotFoundError: No module named 'src'` | Run scripts from the repository root and set `PYTHONPATH` (`$env:PYTHONPATH = (Get-Location).Path` on PowerShell). |
| `RuntimeError: faster-whisper is required` / `transformers / bitsandbytes are required` | Install the ASR stack: `pip install -r requirements.txt` (or `pip install faster-whisper transformers accelerate`). |
| Steps 5–6: `Segment manifest not found` | Run Steps 1–4 first; the runner expects `data/processed/<VIDEO_ID>_segments.json`. |
| Steps 5–6: `Segment audio not found` | Keep the repo-relative `segment_path` values or pass `--segments-dir` so `<segments-dir>/<VIDEO_ID>/<file>.wav` resolves. |
| faster-whisper CUDA: `Could not locate cudnn_ops_infer64_9.dll` / `Unable to load libcudnn*` / `Library cublas64_12.dll is not found` | `requirements.txt` installs `nvidia-cublas-cu12` + `nvidia-cudnn-cu12`, and `src/utils/device.py` adds their `bin` folders plus `torch/lib` to the DLL search path automatically. Verify with `python check_setup.py` (CTranslate2 should report a CUDA device). Manual fallback for the session: `$env:PATH = "$PWD\venv\Lib\site-packages\torch\lib;$env:PATH"`. |
| faster-whisper: `open() got an unexpected keyword argument 'metadata_errors'` | PyAV is too new for faster-whisper. The code now decodes with `soundfile` before calling Whisper, and requirements pin `av<16`. Reinstall the binary wheel: `python -m pip install --only-binary=:all: "av>=13,<16" soundfile`. |
| `Cohere Arabic INT8 requires a CUDA GPU` | Engine B uses bitsandbytes 8-bit weights; it cannot run on CPU. Check `nvidia-smi` and reinstall the CUDA torch wheel. The old `MMSTranscriber` remains importable via `load_transcriber("mms-legacy")`, but it is not the CLI default. |
| `AttributeError: module 'torch' has no attribute 'float8_e8m0fnu'` | `transformers` 5.x imports `finegrained_fp8.py`, which needs torch ≥ 2.7. The cu124 index stopped at 2.6. Reinstall with the cu126 index: `python -m pip install --upgrade torch torchaudio --index-url https://download.pytorch.org/whl/cu126`. |
| `AttributeError: 'list' object has no attribute 'is_floating_point'` | Cohere's processor returns non-tensor metadata in the inputs dict. Fixed in `CohereTranscriber._run()` by moving only objects that expose `is_floating_point`; update to the latest `feature/cohere-asr-b` commit. |
| `MatMul8bitLt: inputs will be cast from torch.bfloat16 to float16` repeated per layer | GTX 1650 (Turing, sm_75) has no native bfloat16, so bitsandbytes casts activations. Harmless; the Cohere loader now suppresses those warnings. |
| `No Python at '...python_runtime\\python.exe'` | The venv points at a local, Git-ignored `python_runtime` folder. Recreate the venv from system Python 3.12, or restore the folder locally from a backup/source branch without staging it. |
| `Warning: You are sending unauthenticated requests to the HF Hub` | Harmless notice for public models. Optionally run `hf auth login` with a free read token. |
| `huggingface-hub` / `transformers` / `tokenizers` import error or version conflict | Reinstall the pinned Cohere stack: `pip install -r requirements.txt` (`transformers>=5.10,<5.11`, `huggingface-hub>=1.5,<2.0`, `tokenizers>=0.22,<0.23.1`). |
| `pos_conv_embed` warning (legacy MMS only) | Appears with old `transformers` (<4.40) and the retired MMS checkpoint. Not used by the Cohere engine; reinstall `requirements.txt` and rerun with `--overwrite`. |
| Run finishes suspiciously fast with all transcripts empty | Read the `ASR diagnostics` line and `asr_*_error` columns. The CLI now exits `2` when every transcript is empty. Fix the cause, then rerun with `--overwrite` (see [3.7](#37-recovering-from-a-failed-asr-run)). |
| `--resume` keeps reusing 21 empty rows | Older builds did this. Current code retries `decision_reason="empty_transcripts"` rows; to be certain, use `--overwrite` or delete `results/<VIDEO_ID>/`. |
| CUDA out of memory during ASR | Defaults already use `int8_float16` and sequential loading. Try `--whisper-model medium`, `--beam-size 1`, or split the run with `--limit 50` (resume is automatic). |
| Cohere engine B out of memory | Close other GPU apps, use `--whisper-model medium`, or process fewer segments with `--limit` + resume. Engine B has no CPU fallback; failed clips are recorded in `asr_b_error`. |
| CUDA OOM even though the models should fit | Windows desktop apps also use VRAM. Close GPU-heavy apps, or set `$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"` before the run to reduce allocator fragmentation. |
| Cohere download is slow / blocked | Set `HF_HOME` or `--hf-cache-dir`; the checkpoint is ~2.35 GB and cached after the first run. |
| `torch.cuda.is_available()` is `False` after installing torch | You probably installed the CPU wheel first. Reinstall with the CUDA index: `pip install --force-reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu126`. |
| Everything runs but `device : CPU` is printed | Whisper falls back to CPU, but engine B (Cohere INT8) will fail on CPU. Check `nvidia-smi`, then `python check_setup.py`. |
| `ffmpeg is not recognized` / `FileNotFoundError` in Step 2 | Install FFmpeg (`winget install Gyan.FFmpeg`) and open a **new** terminal so PATH updates take effect. |
| `yt-dlp` fails with HTTP 403 / throttling | Update `yt-dlp` inside your venv: `pip install -U yt-dlp`. |
| First run of Step 3 hangs or takes ~1 minute | `panns_inference` is downloading the `Cnn14` checkpoint (~300 MB) to `~/panns_data/`. Subsequent runs are instant. |
| `RuntimeError: Given input size ... Output size is too small` in Step 3 | The last audio chunk was shorter than ~0.1 s. Current code zero-pads it to 1 s before PANNs inference; pull the latest `final`. |
| `Expected 16000 Hz audio, got ...` | Ensure Step 2 (`audio_extractor.py`) ran on the source video before calling Step 3 or Step 4. |
| Step 4 produces `0 pause-aligned speech segments` on a very short video | YouTube Shorts / clips under ~1 minute may not contain a pause that satisfies the strict 5–15 s window. Use a longer source video (4+ minutes) for corpus generation. |
| `yt-dlp`: `This video is not available` / HTTP 403 | The URL is region/copyright restricted or dead. Try another accessible source, then update `yt-dlp` (`pip install -U yt-dlp`). |

---

## License

Source video URLs, channels, and respective licenses (prioritizing Creative Commons and Public Domain content) are logged automatically in `data/raw/<VIDEO_ID>_meta.json` and documented in the final project report.