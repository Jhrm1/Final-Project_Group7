# AstroConcepts NLP

AstroConcepts predicts astronomy concepts from paper text and provides tools to
inspect model predictions. The project includes classical multi-label
classifiers, recurrent neural networks, AstroBERT fine-tuning, SVD/autoencoder
representations, and local LIME/SHAP explanations.

The classifiers predict each concept independently. The autoencoder measures
reconstruction of a compressed text representation; it is not a concept
classifier. LIME and SHAP explain a selected saved model output and do not
retrain or validate the model.

All commands in this guide assume the working directory is `Code/`. From the
repository root, enter it first with `cd Code`.

## Contents

- [Quick start](#quick-start)
- [Streamlit chatbot](#streamlit-chatbot)
- [Data](#data)
- [Run the workflows](#run-the-workflows)
- [Run individual programs](#run-individual-programs)
- [Prediction and explanations](#prediction-and-explanations)
- [Artifacts and output locations](#artifacts-and-output-locations)
- [Latest full-run results](#latest-full-run-results)
- [Code folder structure](#code-folder-structure)
- [Tests and further reading](#tests-and-further-reading)

## Quick start

Use Python 3.10 or later. A fresh Python 3.12 environment is recommended.
From the `Code/` directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

On Windows, activate the environment with `.venv\Scripts\activate`. For
CPU-only Linux, install a CPU build of PyTorch before the project dependencies:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

The package requires Python 3.10 or later. The optional `dev` dependencies
install pytest. GPU runs require a CUDA-compatible PyTorch installation and a
working NVIDIA driver.

## Streamlit chatbot

The chat-style demonstration accepts a paper title, an abstract, or both (at
least one is required), then:

1. Shows the saved AstroBERT model's threshold-selected UAT concept names and
   a ranked table of scores with simulated keyword overlap.
2. Places the same paper on the autoencoder's learned 2D map, displays its
   top AstroBERT suggestions for context, and describes its reconstruction
   relative to held-out papers.
3. Lets you choose a suggested concept and generate LIME and SHAP word-influence
   charts for that prediction.

Prediction scores are uncalibrated independent AstroBERT outputs, not confidence
guarantees. The table uses the selected checkpoint's saved threshold, not the
0.35 example threshold from Jael's script; if no concept reaches it, the top
concept is shown as a fallback. Keyword overlap is a simple substring match
against the submitted text, not model attribution or a rule used to predict.
The interface hides reconstruction scores, raw explanation tables, and JSON/CSV
analysis output. Explanations are local
perturbation results, not causal evidence. The autoencoder processes the paper
text independently; the displayed concepts do not determine its map position
or reconstruction. Reconstruction describes compression fit and does not
explain or predict UAT concepts. Title-only or
abstract-only submissions use only the text provided; the app does not fetch
the missing text, and predictions may be less reliable than with both fields.
Use the CMB lensing and star formation example buttons to fill the form, edit
the text if desired, and select **Analyze paper**. The resulting concepts and
scores come from the selected AstroBERT checkpoint, not the illustrative
rule-plus-logistic-regression outputs.

The app is not publicly deployed. The Streamlit QR code above opens these setup
instructions, not an online chatbot. To try the app, run it locally after
installing the dependencies and preparing the model artifacts below.

Start the app from the `Code/` directory after installing the dependencies:

```bash
streamlit run scripts/streamlit_app.py
```

By default, the app looks for the AstroBERT model in
`reports/models/best_astrobert/` and the autoencoder bundle in
`reports/models/autoencoder/`. Use the sidebar to select other local artifact
directories. For the completed EC2 run, point the app to its autoencoder bundle:

```bash
export ASTROCONCEPTS_ASTROBERT_DIR=reports/models/best_astrobert
export ASTROCONCEPTS_AUTOENCODER_DIR=reports/pipeline_runs/20261208T013729Z/autoencoder/models/autoencoder
streamlit run scripts/streamlit_app.py
```

The reconstruction comparison uses `metrics/autoencoder_metrics.json` beside
the selected run's output directory. Set `ASTROCONCEPTS_AUTOENCODER_METRICS` if
that file is stored elsewhere. The data cache is not needed for this app, but
the trained model and autoencoder artifacts must exist locally. The Streamlit
app computes explanations for the submitted text in the current session; it
does not save the paper or explanation outputs to report files. Longer abstracts
can take more time because SHAP evaluates masked versions of the text.

The **Model comparison** tab works without loading models. It reads Naive Bayes
and logistic regression scores from `reports/metrics/baseline_metrics.json` and
AstroBERT scores from `reports/metrics/bert_metrics.json` on each rerun. It
displays the 11 metrics from Jael's comparison script, rounded
to four decimals; missing metrics appear as `N/A` and are omitted from the
grouped comparison chart below the table. These aggregate metrics do not produce
paper-specific predictions. Runs or splits may differ, so do not assume the
columns are directly comparable. The tab also briefly
explains LIME, SHAP, and why aggregate performance scores cannot establish bias.
After generating explanations for a submitted paper in the Paper assistant tab,
the comparison tab also shows the same LIME and SHAP word-influence graphs for
the selected concept. These graphs explain one prediction, not group-level bias.

## Data

The experiment scripts read three JSONL splits from `data/data_cache/` by
default: `train.jsonl`, `val.jsonl`, and `test.jsonl`. The cache may not be
present in a clean checkout. Normal training, evaluation, and prediction do not
download or rebuild it automatically.

To download the SciX UAT dataset and create the fixed, label-aware splits:

```bash
python scripts/01_split_data.py
```

Run this from `Code/`. It requires internet access to Hugging Face
(`adsabs/SciX_UAT_keywords`).
The shared loader creates the label-mapping cache when needed. The previously
used corpus contained 21,702 papers: 16,475 train, 1,899 validation, and 3,328
test records, with 1,864 observed concepts. Rebuilding the splits can invalidate
saved checkpoints and make earlier evaluation results incomparable. Keep the
same cache for comparable runs, or use a separate project copy for a new split.

To use a cache in another location, set `ASTROCONCEPTS_CACHE`:

```bash
export ASTROCONCEPTS_CACHE=/path/to/data_cache
```

The small files in `examples/smoke_data/` are synthetic software fixtures. They
are not the astronomy corpus and must not be used to claim model performance.

## Run the workflows

[`scripts/run_pipeline.py`](scripts/run_pipeline.py) is the workflow driver. It
runs the selected stages in dependency order, stops when a command fails, and
places isolated run artifacts under
`reports/pipeline_runs/<UTC-timestamp>/` when applicable.

### Smoke workflow

Smoke mode is the default. It runs small checks where supported and does not
run EDA or AstroBERT fine-tuning:

```bash
python scripts/run_pipeline.py
```

The default stage selection includes baselines, LSTM/GRU train-and-evaluate,
the autoencoder, and the explanation demo. To run only stages that create new
smoke artifacts, excluding the demo's separate prerequisites:

```bash
python scripts/run_pipeline.py --stages baselines rnn autoencoder
```

The explanation demo expects prepared artifacts at its documented standard
locations. It does not automatically explain the timestamped RNN and
autoencoder outputs produced by the driver.

### Full workflow

Run the full training stages on the machine that has the checkout, data, and
required compute resources:

```bash
python scripts/run_pipeline.py --mode full \
  --stages baselines eda rnn bert autoencoder --require-cuda
```

To include the explanation demo as the final stage:

```bash
python scripts/run_pipeline.py --mode full --stages all --require-cuda
```

The `all` selector runs every stage compatible with the selected mode, except
the data stage. The explanation demo requires pre-existing smoke/example
artifacts plus an AstroBERT checkpoint; prepare those artifacts before
including `explanations`. Its input paths are listed under
[Explanation prerequisites](#explanation-prerequisites).

### Stages and execution order

| Stage | Program | What it does |
|---|---|---|
| `data` | `scripts/01_split_data.py` | Downloads the source corpus and creates train, validation, and test splits. |
| `baselines` | `scripts/02_baseline_nb_lr.py` | Fits Naive Bayes and logistic-regression baselines. |
| `eda` | `scripts/02b_plots_eda.py` | Creates exploratory and comparison plots; requires baseline metrics. |
| `rnn` | `scripts/03_rnn_lstm_gru.py` | Trains and evaluates LSTM and GRU models. |
| `bert` | `scripts/04_bert_finetune.py` | Fine-tunes and evaluates AstroBERT. |
| `autoencoder` | `scripts/05_autoencoder_viz.py` | Fits SVD and autoencoder representations and creates visualizations. |
| `explanations` | `scripts/run_explanation_demo.py` | Produces a report with LIME and SHAP explanations for prepared artifacts. |

The driver orders selected stages as shown, regardless of the order supplied on
the command line. It does not select `data` with `--stages all`, because
regenerating data overwrites the configured cache. Rebuild data explicitly:

```bash
python scripts/run_pipeline.py --stages data --rebuild-data
```

The data stage must be selected together with `--rebuild-data`. If EDA is run
without the baselines stage, an existing
`reports/metrics/baseline_metrics.json` must be available. The driver validates
that the three split files exist before data-dependent stages run.

Useful driver options:

```bash
python scripts/run_pipeline.py --mode full --stages all --dry-run
python scripts/run_pipeline.py --mode smoke --stages rnn --run-dir reports/my_rnn_run
python scripts/run_pipeline.py --mode full --stages rnn autoencoder --require-cuda
```

`--dry-run` prints the planned commands without running them. `--require-cuda`
fails early if CUDA is unavailable. Full AstroBERT runs use their established
`reports/` locations and may resume a saved sweep; archive prior sweep progress
and model outputs before intentionally starting an independent experiment.

## Run individual programs

All commands below are run from the `Code/` directory.

### Classical baselines and EDA

```bash
python scripts/02_baseline_nb_lr.py
python scripts/02b_plots_eda.py
```

For an isolated baseline run:

```bash
python scripts/02_baseline_nb_lr.py \
  --output-dir reports/my_baselines --jobs 2
python scripts/02_baseline_nb_lr.py --smoke \
  --output-dir reports/my_smoke_baselines
```

EDA uses the baseline metrics and outputs. Run baselines first unless those
metrics already exist.

### LSTM and GRU

Training selects model weights and thresholds using validation data.
Evaluation is a separate command and should use a fresh output directory:

```bash
python scripts/03_rnn_lstm_gru.py train \
  --model lstm --output-dir reports/runs/lstm
python scripts/03_rnn_lstm_gru.py evaluate \
  --checkpoint reports/runs/lstm/lstm_model.pt \
  --output-dir reports/evaluation/lstm
```

Use `--model gru` to train a GRU. To exercise the CUDA training path on a small
number of batches, add `--smoke-batches 2 --require-cuda` to the training
command. Checkpoints include the vocabulary, class order, architecture,
threshold, maximum sequence length, and split fingerprints. Evaluation rejects
incompatible split data; smoke checkpoints require explicit smoke-evaluation
options.

### AstroBERT

```bash
python scripts/04_bert_finetune.py
```

AstroBERT fine-tuning uses the full configured training workflow and writes
metrics, sweep progress, and the selected checkpoint under `reports/`. It may
reuse compatible saved sweep progress. Check the report and checkpoint
timestamps before interpreting an output as a new independent run.

### SVD and autoencoder

```bash
python scripts/05_autoencoder_viz.py
python scripts/05_autoencoder_viz.py --smoke
```

The full configuration uses up to 10,000 TF-IDF terms, 300 SVD dimensions,
2D and 32D bottlenecks, and early stopping. The smoke configuration is a small
integration check, not a benchmark. Set `--output-dir` to keep runs separate;
see [`docs/AUTOENCODER.md`](docs/AUTOENCODER.md) for hyperparameters,
preprocessing boundaries, output files, and interpretation.

### Group B RNN experiments

The optional Group B scripts run a matched recurrent-model baseline, perform a
GRU sweep, and evaluate a validation-selected checkpoint on the test split:

```bash
bash scripts/03b_baselines.sh reports/group_b_baselines
python scripts/03c_sweep.py \
  --baseline-dir reports/group_b_baselines/gru \
  --output-dir reports/group_b_sweep
python scripts/03d_evaluation.py \
  --baseline-dir reports/group_b_baselines \
  --selection reports/group_b_sweep/validation_selection.json \
  --group-a-metrics reports/metrics/baseline_metrics.json \
  --output-dir reports/group_b_final
```

The baseline launcher and sweep require CUDA by default. Their `--allow-cpu`
options permit a deliberate CPU run; the baseline launcher accepts the flag
before the output directory, and the sweep accepts it as a flag. The sweep
trains each of its three variants once, selects by validation Macro-F1, and
records split fingerprints and the prediction rule without using test scores
for selection. The final evaluation uses the validation-selected configuration,
checks checkpoint and split provenance, and emits frequency-stratified results.
Smoke checkpoints are not accepted for this comparison. Its
`--allow-noncanonical-data` option is intended for integration tests; it does
not bypass checks that the imported reference metrics match the evaluation data.

Portable RNN checkpoints carry their vocabulary, label order, settings,
threshold, and split fingerprints. The loader accepts either `model_state_dict`
or the compatible `state_dict` key when that metadata is present; a bare
weights-only state dictionary is rejected because it cannot identify the
vocabulary or class order.

## Prediction and explanations

### Make a prediction

Prediction requires a trained model artifact. For example, after training
AstroBERT:

```bash
python scripts/predict.py --model astrobert \
  --text "We study galaxy evolution and star formation." \
  --top-k 5 --device auto
```

Use `--text-file paper.txt` to read text from a UTF-8 file, or `--output
prediction.json` to save the JSON result. Other classifier choices include
`naive_bayes`, `logistic_regression`, `lstm`, and `gru`; their corresponding
checkpoints must exist. Predictions are independent concept scores, not
calibrated certainty. The program applies the saved threshold and uses a
top-one fallback if no concept passes it.

### Explain a prediction

Explain one concept for a custom text with the saved AstroBERT model:

```bash
python scripts/06_lime_shap.py --model astrobert \
  --text "Galaxy evolution and star formation in molecular clouds." \
  --labels "star formation" --methods lime shap \
  --num-samples 64 --max-evals 129 --device cpu \
  --output-dir reports/my_explanation
```

Open `reports/my_explanation/index.html`. The output directory also includes
per-case JSON, token-level CSV, plots, and a manifest. To explain a cached
validation example instead:

```bash
python scripts/06_lime_shap.py --model astrobert \
  --split val --indices 0 --top-labels 2 \
  --methods lime shap --output-dir reports/val_explanations
```

`--model` accepts classifier and representation adapters. Classifier
explanations describe one independent concept score. `svd`, `autoencoder_2d`,
and `autoencoder_32d` explain a representation coordinate or reconstruction
error, not a concept prediction.

### Explanation prerequisites

The eight-model integration demo can be run with:

```bash
python scripts/run_explanation_demo.py \
  --output-dir reports/my_adapter_demo
```

It does not train models. It expects these artifacts:

- AstroBERT checkpoint: `reports/models/best_astrobert/`
- Baseline demo models: `reports/smoke_baselines/`
- LSTM and GRU checkpoints: `examples/smoke_models/lstm/lstm_model.pt` and
  `examples/smoke_models/gru/gru_model.pt`
- Autoencoder demo bundle:
  `reports/smoke_autoencoder/models/autoencoder/`

The baseline, RNN, and autoencoder artifacts are small integration models;
they are not full-data performance models. The demo fails if any required
artifact is missing rather than substituting another model.

On a machine with the data cache available, prepare the smoke artifacts with:

```bash
python scripts/02_baseline_nb_lr.py --smoke \
  --output-dir reports/smoke_baselines
python scripts/03_rnn_lstm_gru.py train --model lstm --smoke-batches 2 \
  --output-dir reports/demo_prep/lstm
python scripts/03_rnn_lstm_gru.py train --model gru --smoke-batches 2 \
  --output-dir reports/demo_prep/gru
cp reports/demo_prep/lstm/lstm_model.pt examples/smoke_models/lstm/lstm_model.pt
cp reports/demo_prep/gru/gru_model.pt examples/smoke_models/gru/gru_model.pt
python scripts/05_autoencoder_viz.py --smoke \
  --output-dir reports/smoke_autoencoder
```

The AstroBERT checkpoint must also exist at `reports/models/best_astrobert/`;
create it by running the full AstroBERT training stage. Then run the demo
command above. Generated `.pt` checkpoint files are local artifacts and are
not committed.

LIME and SHAP produce local perturbation-based explanations. Their token
contributions are not causal evidence or proof of scientific correctness.
SHAP runtime depends on text length and evaluation budget. See
[`docs/EXPLAINABILITY.md`](docs/EXPLAINABILITY.md) for methods, diagnostics,
options, and limitations.

## Artifacts and output locations

| Location | Typical contents |
|---|---|
| `data/data_cache/` | Local train/validation/test JSONL splits and label metadata. |
| `examples/smoke_data/` | Small synthetic fixtures for software checks. |
| `examples/smoke_models/` | Small example metrics/plots; checkpoint files must be generated when absent. |
| `reports/models/` | Saved full model checkpoints and fitted preprocessing. |
| `reports/metrics/` | Evaluation metrics and sweep progress. |
| `reports/figures/` | EDA, training, and representation plots. |
| `reports/pipeline_runs/<timestamp>/` | Isolated RNN, autoencoder, and explanation outputs from the driver. |
| `src/astroconcepts/` | Shared loading, inference, model, and explanation code. |

Data caches, trained checkpoints, and reports are runtime artifacts and may not
be present in a clean checkout. Generate them with the relevant workflow
before running prediction or explanation commands. AstroBERT uses its standard
`reports/` paths; the driver's RNN and autoencoder outputs are isolated by run
timestamp. Do not compare smoke outputs with full-data metrics.

## Latest full-run results

The latest completed full EC2 run finished all requested non-data stages,
including AstroBERT, autoencoders, and the explanation demo. On the fixed test split,
AstroBERT achieved macro-F1 **0.1789**, micro-F1 **0.3542**, precision@5
**0.3851**, and recall@5 **0.5020**. The GRU in the same run achieved macro-F1
**0.1249** and micro-F1 **0.2938**. AstroBERT improved on the GRU in these
metrics, though performance on rare concepts remains limited.

These are measured full-run results, not smoke-test scores. The detailed
metrics and explanation report were written to the EC2 checkout under
`reports/metrics/bert_metrics.json` and
`reports/pipeline_runs/20261208T013729Z/`; generated EC2 artifacts are not
automatically copied into this repository.

## Code folder structure

```text
Code/
├── scripts/                 # Ordered data, modeling, evaluation, and app programs
├── src/astroconcepts/       # Shared loading, inference, and model code
├── tests/                   # Unit, integration, and end-to-end smoke tests
├── data/                    # Data instructions and local cache locations
├── examples/                # Synthetic software-test fixtures
├── reports/                 # Example figures and generated run outputs
├── docs/                    # Technical docs and QR assets
├── CHANGELOG.md             # Project history
├── RELEASE_MANIFEST.json    # Historical release inventory; paths are Code-relative
├── pyproject.toml           # Package metadata and pytest configuration
└── requirements.txt         # Runtime dependencies
```

`RELEASE_MANIFEST.json` records the 2026-12-06 release snapshot; its file
hashes describe that snapshot and are not regenerated by this reorganization.

The numbered scripts are the direct experiment programs; `run_pipeline.py`
coordinates them. Shared behavior belongs in `src/astroconcepts/`, while
program-specific argument parsing and execution remain in `scripts/`.

## Tests and further reading

Run the automated test suite from the `Code/` directory:

```bash
python -m pytest -q
```

Run the end-to-end Streamlit interaction smoke test by itself:

```bash
python -m pytest -q tests/test_end_to_end_smoke.py
```

It launches the app with Streamlit `AppTest`, submits a title and abstract,
checks the suggested concepts and autoencoder interpretation, and requests
both LIME and SHAP explanation views. Deterministic fake model and explanation
services replace artifact loading and expensive inference, so this test needs
no trained checkpoints, CUDA, or network access. It verifies application
integration, not model quality or a fresh training run. Pipeline stage planning
and fail-fast behavior are covered separately in `tests/test_pipeline_driver.py`.

The latest local test run for this branch completed with 42 passed and
2 subtests passed. This verifies the software test suite; it is not a fresh
full-corpus training run. The Streamlit app also requires local model artifacts
and has not yet been deployed as a public service.

Additional documentation:

- [`docs/EXPLAINABILITY.md`](docs/EXPLAINABILITY.md) — LIME/SHAP implementation,
  report fields, diagnostics, and limitations.
- [`docs/AUTOENCODER.md`](docs/AUTOENCODER.md) — preprocessing, training,
  validation boundaries, saved bundle, and plots.
- [`data/README.md`](data/README.md) — dataset cache and regeneration details.
- [`VALIDATION_REPORT.md`](VALIDATION_REPORT.md) — checks performed and their
  scope.
