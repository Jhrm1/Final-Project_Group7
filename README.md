# AstroConcepts NLP

This project explores multi-label classification of astronomy research abstracts
using the [SciX UAT keywords dataset](https://huggingface.co/datasets/adsabs/SciX_UAT_keywords).
It includes a reproducible data split, TF-IDF baselines, recurrent neural
networks, AstroBERT fine-tuning, and an autoencoder visualization.

## Setup

Use Python 3.10 or newer. From the repository root, create and activate a
virtual environment, then install the project and its dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

On Windows, activate the environment with `.venv\Scripts\activate`.

## Data

The scripts use the Hugging Face dataset `adsabs/SciX_UAT_keywords`. Generate
the deterministic 85/5/10 train/validation/test splits with:

```bash
python scripts/01_split_data.py
```

The splits and cached label metadata are written to `data/processed/`, which is
git-ignored. If the cache is missing, the shared loader can download the source
dataset and generate the splits automatically. To use a cache elsewhere, set
`ASTROCONCEPTS_CACHE` to its path.

## Run experiments

Run commands from the repository root after installing the project:

```bash
python scripts/02_baseline_nb_lr.py
python scripts/03_rnn_lstm_gru.py
python scripts/04_bert_finetune.py
python scripts/05_autoencoder_viz.py
```

The RNN and autoencoder scripts use CUDA when available. AstroBERT fine-tuning
can require substantial memory and downloads the pretrained model on first use.
Metrics are saved under `reports/metrics/`, figures under `reports/figures/`,
and model checkpoints under the ignored `outputs/` directory.

## Repository layout

```text
.
├── data/                 # Local/generated data (not committed)
├── docs/proposal/        # Project proposal documents
├── reports/              # Figures and experiment metrics
├── scripts/              # Data preparation and experiment entry points
└── src/astroconcepts/    # Shared Python package code
```
