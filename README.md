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

The experiments use the fixed, label-stratified SciX UAT splits committed in
`data/data_cache/`. The shared loader reads the cached JSONL files.
Set `ASTROCONCEPTS_CACHE` to use a copy of those files elsewhere.

To regenerate splits deliberately from `adsabs/SciX_UAT_keywords`, run
`python scripts/01_split_data.py`. For comparable experiments, use the committed
splits, which hold out about 15% for testing and use a validation set drawn from
the remaining records.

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

## Group B RNN runs

Run from the repository root. Use the committed split files in
`data/data_cache/`: 16,475 train, 1,899 validation, and 3,328 test records with
1,864 labels. Set `ASTROCONCEPTS_CACHE` if you staged those same files elsewhere.
The RNN training command uses the training split to build the vocabulary and
class weights, then selects checkpoints and thresholds on validation data.

On a CUDA host, verify both models and checkpoint reloads before full training:

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python scripts/03_rnn_lstm_gru.py train --model lstm --smoke-batches 2 --require-cuda --output-dir outputs/group-b/smoke-lstm
python scripts/03_rnn_lstm_gru.py train --model gru --smoke-batches 2 --require-cuda --output-dir outputs/group-b/smoke-gru
```

For a full run, drop `--smoke-batches 2` and choose a fresh output directory.
Use `--hidden-dim`, `--num-layers`, `--dropout`, and `--seed` to set the
architecture and seed. Each run directory includes its configuration and
fingerprints, validation metrics, learning curve, and checkpoint with vocabulary
and label order.

For the two matched Issue #7 baselines, use the launcher to run BiLSTM followed by
BiGRU with hidden size 128, one recurrent layer, post-pooling dropout 0.3, seed
42, and up to 25 epochs with early stopping. It requires CUDA and writes one log
per model. Set `GROUP_B_PYTHON` to select the Python executable if needed.

```bash
bash scripts/run_group_b_baselines.sh outputs/group-b/issue-7-baselines
```

After selecting the final runs on validation Macro-F1, evaluate a frozen
checkpoint using a fresh output directory:

```bash
python scripts/03_rnn_lstm_gru.py evaluate --checkpoint outputs/group-b/gru-baseline/gru_model.pt --output-dir outputs/group-b/test-gru-baseline
```

## Repository layout

```text
.
├── data/                 # Local/generated data (not committed)
├── docs/proposal/        # Project proposal documents
├── reports/              # Figures and experiment metrics
├── scripts/              # Data preparation and experiment entry points
└── src/astroconcepts/    # Shared Python package code
```
