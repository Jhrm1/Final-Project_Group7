# Olabode Ajayi - Autoencoder and Explainability Code

This folder contains the autoencoder, LIME, and SHAP source snapshot from
[`autoencoder_2026-11-30`](https://github.com/Jhrm1/NLP_Final_Project/tree/autoencoder_2026-11-30),
at branch revision `801a65b`. It is a focused copy of the relevant modules,
scripts, tests, and documentation—not a standalone copy of the full project.

## Contents

- `src/astroconcepts/autoencoder.py`: autoencoder architecture, training,
  checkpoint handling, and reconstruction utilities.
- `src/astroconcepts/explain.py`: LIME/SHAP explanation generation and
  explanation output handling.
- `src/astroconcepts/inference.py`: shared model-loading and inference support.
- `scripts/05_autoencoder_viz.py`: TF-IDF/SVD preparation, 2D and 32D
  autoencoder experiments, evaluation, and visualizations.
- `scripts/06_lime_shap.py`: command-line generation of LIME and SHAP
  explanations.
- `scripts/predict.py`: prediction entry point present on the requested branch.
- `tests/`: focused autoencoder and explainability tests.
- `docs/`: the branch's autoencoder and explainability methodology notes.

## How the code fits together

The original visualizer in Olabode's commit `5144d94` transforms training
abstracts with TF-IDF and Truncated SVD, trains a direct 2D autoencoder, and
plots the learned representation. The draft uses a 512/128 hidden-layer
encoder/decoder, Adam, MSE, batches of 64, 30 epochs, and seed 42. Commit
`0e0f90c` adds device reporting. The later branch implementation expands this
workflow to validation-selected 2D and 32D models, held-out reconstruction
metrics, and a train-fitted UMAP projection.

The final shared `autoencoder.py` defines the configurable model and reusable
bundle; `05_autoencoder_viz.py` runs the representation experiment and writes
the metrics and figures. `explain.py` explains frozen predictor outputs:
LIME uses text explanations for classifier outputs and regression over
position-specific token-presence masks for reconstruction error; SHAP uses a
text masker and permutation explainer. `06_lime_shap.py` is the command-line
entry point, and `predict.py` is the prediction helper. The local explanation
examples on the branch are software integration fixtures, not a model-quality
benchmark.

## Running and testing

The copied files use the shared project's dependencies, data, and package
configuration. From the repository's top-level `Code/` directory, follow
[`Code/README.md`](../../Code/README.md) for environment setup, data/model
artifacts, and experiment commands. The focused tests are:

```bash
python -m pytest -q tests/test_autoencoder.py tests/test_explain.py
```

The full pipeline and Streamlit interface are shared application components,
not part of this branch snapshot. They are maintained in the repository's
top-level `Code/scripts/run_pipeline.py` and `Code/scripts/streamlit_app.py`;
neither file exists on `autoencoder_2026-11-30`.

## Source and contribution note

The branch history attributes Olabode's project restructuring to `5144d94`,
the device-reporting change in the visualizer to `0e0f90c`, an autoencoder
documentation edit to `3ef085c`, and the branch merge to `801a65b`. The
current autoencoder/explainability modules and experiment artifacts first
appear together in `09f5332`, authored as `Ubuntu` on the EC2 host. The
individual report distinguishes Olabode's recorded commits from the shared
implementation; it does not claim that every copied line was individually
authored by him.

## External-source comparison

The report compares the delivered Python files with relevant scripts,
exercises, and notebook code in
[amir-jafari/NLP](https://github.com/amir-jafari/NLP), pinned to commit
`b8dc515a41607fc11a14b155677926303c16e82e`. The comparison found 129 exact
normalized line matches out of 2,395 analyzed nonblank, non-comment Python
lines (5.39% raw textual overlap). The matches are imports, control-flow
scaffolding, and standard PyTorch/training idioms; no contiguous block of
three or more matching code lines was found. The report gives the 5.39% as a
conservative textual-overlap ceiling, not a finding of copied code. The linked
repository has no root `LICENSE` file at that revision; its educational
materials are cited as background, and no source code from it is copied into
this snapshot.
