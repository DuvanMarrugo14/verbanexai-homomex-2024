# HOMO-MEX 2024 — VerbaNexAI

[![Paper](https://img.shields.io/badge/paper-CEUR--WS-8b1a1a)](https://ceur-ws.org/Vol-3756/HOMO-MEX2024_paper7.pdf)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Compact Track 1 implementation associated with VerbaNexAI Lab's BERT-based system for detecting LGBT+phobic content in Mexican Spanish. The [accompanying paper](https://ceur-ws.org/Vol-3756/HOMO-MEX2024_paper7.pdf) reports that the team placed **1st in Track 1**, **3rd in Track 2**, and **2nd in Track 3**. This repository currently provides training and inference code for **Track 1 only** (`P`, `NP`, and `NR`).

> The dataset contains potentially offensive language. It is intended for research and evaluation, not for profiling individuals.

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/). It will install a compatible Python environment and the locked dependencies.

```bash
git clone https://github.com/DuvanMarrugo14/verbanexai-homomex-2024.git
cd verbanexai-homomex-2024
uv sync
```

The installable package lives under `src/homomex24/`; `examples/` contains only synthetic data, and generated models are written to the ignored `artifacts/` directory.

Run a small end-to-end smoke test with synthetic data:

```bash
uv run homomex-train \
  --data examples/synthetic_track1.csv \
  --model-name hf-internal-testing/tiny-random-bert \
  --epochs 1 --folds 2 --batch-size 4 --max-length 32 \
  --output-dir artifacts/smoke

uv run homomex-predict \
  --model-dir artifacts/smoke \
  --text "Este es un mensaje de ejemplo."
```

The smoke-test predictions are not meaningful; the tiny random model only verifies that the pipeline runs. The first run downloads the selected checkpoint from Hugging Face.

## Train Track 1

Obtain `track_1_dev.csv` from the [official HOMO-MEX competition](https://sites.google.com/view/homomex/home), place it under `data/`, and run:

```bash
uv run homomex-train \
  --data data/track_1_dev.csv \
  --model-name bert-base-uncased \
  --epochs 32 --folds 4 --learning-rate 1e-5 \
  --output-dir artifacts/track1
```

The output directory contains the model weights, tokenizer, metadata, and evaluation metrics. Use `homomex-predict --help` to classify text or a CSV file.

## Data availability

The original CSV files are intentionally not distributed here. Track 1 contains full X/Twitter post text, which should not be made public in a GitHub dataset under [X's redistribution rules](https://docs.x.com/developer-terms/restricted-use-cases#redistribution-of-x-content). Track 3 contains full song lyrics, which may be copyrighted. Obtain the research data through the organizers' registration process and follow their terms; see [data/README.md](data/README.md).

The MIT license applies to the software only, not to HOMO-MEX data or third-party content.

## Citation

```bibtex
@inproceedings{gonzalez-henao2024homomex,
  title     = {VerbaNexAI Lab at HOMO-MEX 2024: Multiclass and Multilabel Detection of LGBTQ+ Phobic Content Using Transformers},
  author    = {Gonzalez-Henao, Roger David and Marrugo-Tobon, Duvan Andres and Martinez-Santos, Juan Carlos and Puertas, Edwin},
  booktitle = {Proceedings of the Iberian Languages Evaluation Forum (IberLEF 2024)},
  series    = {CEUR Workshop Proceedings},
  volume    = {3756},
  year      = {2024},
  url       = {https://ceur-ws.org/Vol-3756/HOMO-MEX2024_paper7.pdf}
}
```

See [CITATION.cff](CITATION.cff) for machine-readable citation metadata.
