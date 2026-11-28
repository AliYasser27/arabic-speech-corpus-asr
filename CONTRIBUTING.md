# Contributing

Thanks for taking an interest in this project. This repository is primarily a portfolio snapshot of an academic team project, but small improvements are welcome.

## Ground rules

- Keep the CSV schema, status values and UI contract stable; they are the handoff between the three pipeline stages.
- Student 2 files are `src/snr/`, `src/asr/` and `run_snr_asr_pipeline.py`.
- Do not commit generated data (`data/`, `results/`), virtual environments, or model weights.

## Before opening a pull request

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -t .
```

Please describe the behavior you changed, which video/dataset you tested, and any parameter changes (SNR threshold, CER tolerance, model names). For academic/report context, see [`docs/STUDENT_2_CONTRIBUTIONS.md`](docs/STUDENT_2_CONTRIBUTIONS.md).
