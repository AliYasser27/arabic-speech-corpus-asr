# Attribution

This repository is a **curated portfolio copy** of a three-student Speech Processing course project at Cairo University, Faculty of Engineering (EECE), supervised by Prof. Mohsen Rashwan.

## Team

| Student | Role | Main files |
|---|---|---|
| **Abdullah Nasser Hamada** | Steps 1–4 — audio ingestion, PANNs region labelling, Silero VAD segmentation | `run_audio_pipeline.py`, `src/downloader/`, `src/audio/`, `src/segmentation/` |
| **Ali Yasser Ali Sayed** (portfolio owner) | Steps 5–6 — SNR, dual ASR, normalization, agreement rule | `run_snr_asr_pipeline.py`, `src/snr/`, `src/asr/` |
| **Omar Mohamed Saleh** | Steps 7–8 — annotation studio, audit log, corpus packaging | `src/annotation/` |

Shared infrastructure in `src/utils/` was used by all stages.

## Source

Original group repository: <https://github.com/abdullah-nasser-05/Labelled-Speech-Corpus> (branch `final` at submission time).

Submitted report: [`docs/Project_Report_G6.pdf`](docs/Project_Report_G6.pdf)  
Course specification: [`docs/Course_Project_Specification.pdf`](docs/Course_Project_Specification.pdf)

This copy exists to document my individual contribution (Steps 5–6) for technical interviews. I do not claim sole authorship of the full pipeline.
