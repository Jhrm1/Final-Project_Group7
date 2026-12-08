# AstroConcepts NLP — Explainability Edition 0.2.0

Predict multiple astronomy concepts from a paper's title and abstract, compare
classical/recurrent/transformer classifiers, explore SVD/autoencoder representations,
and explain frozen outputs with **actual LIME and SHAP**.

This release integrates the supplied Group B runners, supplies their missing trainer
interfaces, fixes the autoencoder visualization, and adds `scripts/06_lime_shap.py`.
The original full-data AstroBERT encoder, classification head, tokenizer, dataset,
and historical evaluation results are included. The original model weights are unchanged.

## Start here

1. Install the project using the instructions below.
2. Open `reports/validation/all_model_explanations/index.html` to inspect the included
   explanation examples immediately. It is a standalone HTML file with embedded figures.
3. Run a new explanation using the original trained AstroBERT checkpoint:

```bash
python scripts/06_lime_shap.py --model astrobert \
  --text "Galaxy evolution and star formation in molecular clouds." \
  --labels "star formation" --methods lime shap \
  --num-samples 64 --max-evals 129 --device cpu \
  --output-dir reports/my_first_explanation
```

Open `reports/my_first_explanation/index.html`. The same directory contains per-case
JSON, token-level CSV, signed influence plots, sample aggregate plots and a manifest.

To recreate the supplied report for all eight adapters without training:

```bash
python scripts/run_explanation_demo.py --output-dir reports/my_adapter_demo
```

This command uses the exact artifact locations in the inventory below and labels each
model's training scope in the report.

**Model availability matters:** the historical Naive Bayes/logistic-regression fitted
pipelines and historical LSTM/GRU weights were absent from the uploaded project.
Their full-data metrics remain historical evidence, not results of the new smoke models.
This release can train, save, reload and explain all five classifier families. It also
includes clearly marked small validation models to demonstrate every adapter without
requiring full training first. See the inventory below before comparing outputs.

## Installation

Python 3.10+ is supported by the project constraints; the delivered release was verified
on Python 3.12 with CPU PyTorch. A fresh Python 3.12 virtual environment is recommended.
From the extracted project directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Windows activation: `.venv\Scripts\activate`.
For a CPU-only Linux installation, install a CPU PyTorch build first if desired:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

`requirements.txt` declares compatible dependency ranges. LIME is pinned to 0.2.0.1
and SHAP to 0.49.1. The older SHAP 0.46 failed with the verification environment's
NumPy 2.3.5; it is not used in this release. `reports/validation/environment.json`
records the packages actually used to verify the release. No virtual environment,
downloaded package cache, or machine-specific dependency directory is bundled.

The original AstroBERT checkpoint loads locally without a Hugging Face download.
Regenerating data or starting new AstroBERT fine-tuning requires internet access.

## Data and historical results

All real-data scripts share `data/data_cache/` (override with `ASTROCONCEPTS_CACHE`).
The cached corpus has 21,702 papers: 16,475 train, 1,899 validation, and 3,328 test.
The model label space contains 1,864 observed concepts, not all 2,367 concepts mentioned
in the original proposal. The split script nominally holds out 15% test and 10% of the
remaining development pool for validation; iterative allocation yields the counts above.

The cache is already included. To deliberately rebuild it:

```bash
python scripts/01_split_data.py
```

`load_data()` does not download missing files. Rebuilding splits invalidates checkpoints
and experiment results that depend on the old partition. Group B checkpoints record
split fingerprints and reject inconsistent frozen evaluation.

Historical test Macro-F1: logistic regression 0.2073, AstroBERT 0.1865, Naive Bayes
0.1860, GRU 0.1214, LSTM 0.1121. These numbers describe the archived experiments.
The release has not rerun the full experiment suite and makes no new accuracy claim.

## Supported outputs and saved artifacts

| Model option | Explained output | Included ready-to-load artifact |
|---|---|---|
| `astrobert` | Independent concept probability | Original full-data checkpoint in `reports/models/best_astrobert/` |
| `naive_bayes` | Independent concept probability | Small actual-data integration model in `reports/smoke_baselines/` |
| `logistic_regression` | Independent concept probability | Small actual-data integration model in `reports/smoke_baselines/` |
| `lstm` | Independent concept probability | Tiny synthetic fixture in `examples/smoke_models/lstm/` |
| `gru` | Independent concept probability | Tiny synthetic fixture in `examples/smoke_models/gru/` |
| `svd` | Selected normalized SVD coordinate | Small actual-data bundle in `reports/smoke_autoencoder/models/autoencoder/` |
| `autoencoder_2d` | Reconstruction MSE of the direct 2D model | Same autoencoder bundle |
| `autoencoder_32d` | Reconstruction MSE of the main model | Same bundle; full default 32D, smoke main is explicitly **8D** |
The experiments use the fixed, label-stratified SciX UAT splits committed in
`data/data_cache/`. The shared loader reads the cached JSONL files.
Set `ASTROCONCEPTS_CACHE` to use a copy of those files elsewhere.

To regenerate splits deliberately from `adsabs/SciX_UAT_keywords`, run
`python scripts/01_split_data.py`. For comparable experiments, use the committed
splits, which hold out about 15% for testing and use a validation set drawn from
the remaining records.

The name `autoencoder_32d` selects the saved **main** model. Its actual dimension is
read from the bundle and displayed in explanation metadata and HTML. It is 32 for
full default training and 8 for the supplied smoke run. None of the small models is
a replacement for the missing historical full-data model weights.

## Train and evaluate the classifiers

### Classical models

```bash
python scripts/02_baseline_nb_lr.py
python scripts/02b_plots_eda.py
```

Both fitted TF-IDF pipelines, label orders and validation-selected thresholds are saved
under `reports/models/baselines/`. The selected Naive Bayes smoothing value is recorded.
Validation and test use the same threshold-plus-top-one-fallback decision rule.
The default full run writes current results under `reports/metrics/`.
Use an explicit output directory for an isolated experiment:

```bash
python scripts/02_baseline_nb_lr.py --output-dir reports/my_baselines --jobs 2
```

To run only a small wiring check without replacing historical metrics:

```bash
python scripts/02_baseline_nb_lr.py --smoke --output-dir reports/my_smoke_baselines
```

### Bidirectional LSTM and GRU

Train selects model weights and thresholds only from validation; evaluate is separate.

```bash
python scripts/03_rnn_lstm_gru.py train --model lstm --output-dir reports/runs/lstm
python scripts/03_rnn_lstm_gru.py train --model gru --output-dir reports/runs/gru
python scripts/03_rnn_lstm_gru.py evaluate \
  --checkpoint reports/runs/lstm/lstm_model.pt --output-dir reports/evaluation/lstm
python scripts/03_rnn_lstm_gru.py evaluate \
  --checkpoint reports/runs/gru/gru_model.pt --output-dir reports/evaluation/gru
```

Checkpoints contain vocabulary, classes, architecture, weights, frequencies, threshold,
maximum length and split fingerprints. New run/evaluation directories must be fresh.
`--require-cuda` explicitly requires a GPU. No-argument invocation preserves the original
two-model workflow and historical default output locations.

The attached Group B orchestration now works with this trainer:

```bash
bash scripts/run_group_b_baselines.sh reports/group_b_baselines
python scripts/run_group_b_gru_sweep.py \
  --baseline-dir reports/group_b_baselines/gru --output-dir reports/group_b_sweep
python scripts/run_group_b_final_evaluation.py \
  --baseline-dir reports/group_b_baselines \
  --selection reports/group_b_sweep/validation_selection.json \
  --group-a-metrics reports/metrics/baseline_metrics.json \
  --output-dir reports/group_b_final
```

The first two runners require CUDA by default. Explicit CPU usage: add `--allow-cpu`
to the shell runner and to the sweep. Smoke checkpoints are barred from the final
comparison runner. The final test comparison freezes validation selection before scoring.

### AstroBERT

The included checkpoint is ready for prediction and explanation. For a training run:

```bash
python scripts/04_bert_finetune.py
```

This script recognizes the included completed sweep and reuses compatible saved results.
To retrain, work in a separate project copy and move the previous sweep progress, saved
predictions and best-model directory together to an archive first. Changing only a data
file or threshold while retaining prior results is not a valid new experiment.
Freshly saved models now include inference configuration alongside the separate head.

## SVD and autoencoder

```bash
python scripts/05_autoencoder_viz.py
```

Defaults: 10,000 TF-IDF terms, 300 SVD components, 2D and 32D bottlenecks, up to 60
epochs with early stopping. Internal reconstruction validation is reserved before
TF-IDF/SVD fitting; test text never fits preprocessing or the 2D projector.
UMAP is trained on training vectors and transforms held-out vectors. The reusable
PCA fallback is also fitted only on training vectors.

```bash
python scripts/05_autoencoder_viz.py --smoke
python scripts/05_autoencoder_viz.py \
  --load-bundle reports/smoke_autoencoder/models/autoencoder \
  --text "A study of galaxy evolution and star formation." \
  --output-dir reports/new_text_projection
```

Full artifacts live in `reports/models/autoencoder/`. Smoke artifacts are deliberately
separate. The bundle includes preprocessing, both models, projector, configuration,
label metadata and hashes. See [docs/AUTOENCODER.md](docs/AUTOENCODER.md).

## LIME and SHAP examples

Explain a cached validation paper, choosing its two highest-scoring concepts:

```bash
python scripts/06_lime_shap.py --model astrobert --split val --indices 0 \
  --top-labels 2 --methods lime shap --output-dir reports/val_explanations
```

Explain a saved full-trained classical model:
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

```bash
python scripts/06_lime_shap.py --model logistic_regression --split test --indices 6 \
  --labels "star formation" --output-dir reports/lr_explanations
```

For the bundled small classical models, add `--model-dir reports/smoke_baselines`.
For a saved Group B model:

```bash
python scripts/06_lime_shap.py --model gru \
  --checkpoint reports/runs/gru/gru_model.pt \
  --split test --indices 6 --output-dir reports/gru_explanations
```

Explain a representation component or reconstruction error using the ready smoke bundle:

```bash
python scripts/06_lime_shap.py --model svd \
  --model-dir reports/smoke_autoencoder/models/autoencoder \
  --text "Galaxy evolution and star formation." --label-indices 0 \
  --output-dir reports/svd_explanations
python scripts/06_lime_shap.py --model autoencoder_32d \
  --model-dir reports/smoke_autoencoder/models/autoencoder \
  --text "Galaxy evolution and star formation." \
  --output-dir reports/ae_explanations
```

`--models` accepts several names. `--models all` requests all eight adapters and fails
explicitly if any required full-default artifact is missing. It never substitutes a
smoke model. Explain one custom checkpoint per invocation when artifacts have different
locations. Explicit `--labels` and `--label-indices` allow false-positive/false-negative
case inspection; target selection never tunes model parameters on the test set.

### What the explanations mean

- **LIME for classifiers:** position-specific text perturbations, unchanged model
  probabilities, and a local weighted linear surrogate for one independent concept.
  The surrogate is not a new Naive Bayes, RNN or transformer.
- **LIME for SVD/autoencoder:** actual regression LIME on binary token-presence masks.
  The unchanged output is a signed SVD coordinate or reconstruction MSE.
- **SHAP:** actual permutation SHAP with a text masker, restricted to selected outputs.
  Positive contributions raise that output; negative contributions lower it.
- **Diagnostics:** LIME local weighted R-squared and local prediction error; SHAP
  baseline, attribution sum and additivity residual; a descriptive token-deletion check.
- **Limits:** perturbation-dependent local explanations are not causal evidence, an
  interaction analysis, calibrated confidence, or proof of scientific correctness.
  SVD and reconstruction explanations are not explanations of concept classifications.

The SHAP evaluation budget must be at least `2 * token_count + 1`; the CLI increases
an insufficient budget explicitly and records the effective value. Long abstracts can
be slow on CPU. Start with one short text/one target and modest budgets. Model input
truncation and the selected model's actual training scope are displayed in each report.

See [docs/EXPLAINABILITY.md](docs/EXPLAINABILITY.md) for the detailed method and outputs.

## Ordinary prediction

```bash
python scripts/predict.py --model astrobert \
  --text "We study galaxy evolution and star formation." --top-k 5 --device cpu
```

This returns ranked scores, thresholded concept predictions and input metadata without
running an explanation.

## Verification and project layout

```bash
python -m pytest -q
```

Read [VALIDATION_REPORT.md](VALIDATION_REPORT.md) for the measured checks and limits.
Tests exercise actual LIME/SHAP, serialization, held-out preprocessing, complete RNN
checkpoints, Group B interfaces, attribution diagnostics and HTML escaping. The delivered
sample reports are functional evidence; smoke performance is not a benchmark claim.

| Location | Contents |
|---|---|
| `scripts/` | Data, model training/evaluation, prediction and explanation commands |
| `src/astroconcepts/` | Shared data, inference, RNN, autoencoder and explainability modules |
| `data/data_cache/` | Original fixed real-data partitions and label mapping |
| `reports/metrics/` | Original historical full-data model comparison |
| `reports/models/best_astrobert/` | Original full-data AstroBERT weights and new inference metadata |
| `reports/smoke_*` | Small real-data integration runs, visibly labelled |
| `reports/validation/` | New implementation checks and explanation examples |
| `examples/` | Tiny synthetic RNN fixtures, not scientific evaluation data |
| `tests/` | Behavioral and mathematical regression tests |
| `docs/` | Original proposals and new technical guides |

The proposal/simulator PDFs and original group notes are historical planning material.
Current executable behavior and commands are documented here and in the new guides.
