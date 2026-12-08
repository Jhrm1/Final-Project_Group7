# AstroConcepts NLP 0.2.0 — validation report

Verified on December 6, 2026, using Python 3.12.16 and CPU PyTorch 2.5.1.

## Result and scope

The new implementation was executed successfully with **real LIME and SHAP** for
all five classifier families, selected SVD coordinates, and both autoencoder outputs.
The full behavioral test suite passed: **23 passed, 0 failed, in 16.07 seconds**.
The project also built successfully as an installable Python wheel.

This is software and integration validation, not a new full-corpus benchmark.
The original trained AstroBERT checkpoint was loaded and explained. Other included
models are explicitly small integration artifacts because the uploaded archive did
not contain fitted classical pipelines or the historical LSTM/GRU weights. Full
retraining of those families was not performed. Historical test metrics remain
unchanged and must not be attributed to the new small models.

## What was checked

| Check | Observed result | Evidence |
|---|---|---|
| Behavioral tests | 23 passed; no failures | `tests/`; `reports/validation/validation_summary.json` |
| Python and shell syntax | All project Python sources parsed; Group B shell script passed `bash -n` | `reports/validation/syntax_check.json` |
| Packaging | `pip wheel --no-deps .` produced `astroconcepts_nlp-0.2.0-py3-none-any.whl` | `reports/validation/validation_summary.json` |
| Original data and models | SHA-256 comparisons confirmed original train/validation/test files, historical metric JSON files, encoder weights and classification head unchanged | `reports/validation/preserved_sources.json` |
| AstroBERT inference | Local encoder, separate classification head and saved tokenizer loaded; three inputs produced finite scores with shape `(3, 1864)` | `reports/validation/bert_checkpoint_check.json` |
| Classical model serialization | Real Naive Bayes and logistic-regression smoke runs saved and reloaded successfully; cross-process predictions preserved | `reports/smoke_baselines/`; `tests/test_baseline_inference.py` |
| Group B workflow | Baseline runner, three-variant GRU sweep and frozen final comparison completed on a synthetic fixture | `reports/validation/group_b_integration.json` |
| Recurrent inference | Both complete checkpoints reloaded and matched direct PyTorch predictions; explanation calls passed | `examples/smoke_models/`; unified report |
| Autoencoder workflow | Training, held-out reconstruction, projection, save/reload and new-text inference passed on a small real-data run | `reports/smoke_autoencoder/` |
| Held-out UMAP projection | Actual UMAP fitted 24 synthetic training vectors and transformed four held-out vectors; repeated transform agreed | `reports/validation/umap_transform_check.json` |
| LIME/SHAP integration | Eight adapters, nine explained targets, 18 method outputs in the final unified report | `reports/validation/all_model_explanations/manifest.json` |
| Dependency-light help | `python -S scripts/06_lime_shap.py --help` completed without importing heavy model libraries | Recorded release check |
| Artifact preflight | Missing requested model artifacts produce an explicit error before model loading | CLI and adapter checks |

The source files, tests and reports are included in the release ZIP. The wheel build
was a packaging check; use the complete ZIP for data, checkpoints, scripts and reports.

## Tests that protect the implementation

| Test file | Count | Main behavior verified |
|---|---:|---|
| `tests/test_baseline_inference.py` | 3 | Fitted pipeline serialization, probability/decision contract, missing or mismatched model rejection |
| `tests/test_rnn_portable.py` | 5 | Original masked-mean recurrent architecture, portable vocabulary/checkpoints, validation-only selection, gradient accumulation, fingerprint and smoke guards |
| `tests/test_autoencoder.py` | 5 | Plot membership, training-only preprocessing and projection, loss behavior, saved bundle and inference round trip |
| `tests/test_explain.py` | 10 | Actual LIME/SHAP calls, classification/regression outputs, position-specific text masks, additivity and local-fit diagnostics, HTML escaping, runtime-version provenance |

The CUDA-required refusal path was tested. CUDA training and inference were not
available in this verification environment.

## Training scope of the bundled examples

| Adapter | Artifact used by the reproducible demo | Interpretation |
|---|---|---|
| `astrobert` | Original full-data fine-tuned checkpoint | Real archived astronomy classifier; weights unchanged |
| `naive_bayes` | 256 training, 64 validation and 64 test papers from the real cache | Small integration run; many labels have no positive training examples |
| `logistic_regression` | Same small real-data partitions | Small integration run; not a reproduction of archived accuracy |
| `lstm` | Four synthetic training rows, labels `A` and `B`; one epoch and one training batch | Software fixture only |
| `gru` | Same synthetic fixture | Software fixture only |
| `svd` | 64 real training papers; 24 SVD components | Small representation fixture |
| `autoencoder_2d` | Same representation bundle, direct 2D bottleneck | Reconstruction-error explanation only |
| `autoencoder_32d` | Same bundle, main bottleneck is **8D** in smoke mode | Reconstruction-error explanation; the full training default is 32D |

The recurrent fixture intentionally repeats rows between its tiny splits; it is not
a valid scientific evaluation dataset. The Group B integration report identifies a
separate temporary synthetic orchestration run whose artifacts were not retained.
The retained recurrent demo checkpoints are independently trained small fixtures,
marked `is_smoke_run=true`. The final benchmark runner rejects smoke checkpoints.

For the autoencoder smoke run, the 64 training papers were divided into 58 optimization
and six internal validation papers before fitting TF-IDF/SVD. The 24 held-out test
papers did not fit preprocessing or projection. Both scatter plots account for all
24 test papers. The smoke projection uses PCA; the separate numerical check exercises
actual UMAP and its held-out transform API. The nine-file saved autoencoder manifest
was checked against the bundle's file hashes.

## Concrete AstroBERT explanation

Input:

> Galaxy evolution and star formation in molecular clouds.

Target concept: **star formation**. The original saved model returned an independent
sigmoid score of **0.9103453755**, above its saved threshold of approximately 0.75.
This score is not a calibrated estimate of the probability that the paper's subject
is scientifically correct.

The demonstration used 48 LIME samples and a SHAP evaluation budget of 65, with seed
42. These are deliberately small budgets for verifying the complete workflow.

| Diagnostic | Observed value |
|---|---:|
| Original model score | 0.9103453755 |
| LIME weighted local R-squared | 0.7179492944 |
| LIME local absolute prediction error | 0.0483799055 |
| SHAP masked-text baseline | 0.0278110318 |
| SHAP attribution sum | 0.8825343437 |
| SHAP baseline plus attribution sum | 0.9103453755 |
| Absolute SHAP additivity residual | approximately 1.11e-16 |

The largest positive SHAP terms were `formation` (+0.25963), `clouds.` (+0.19385),
`evolution` (+0.15590), `Galaxy` (+0.09728) and `molecular` (+0.07374). Their values
are contributions in probability-score units under this masking scheme.

LIME and SHAP need not rank words identically. The LIME value measures the fit of a
weighted local surrogate; it is not held-out classifier accuracy. SHAP additivity is
an accounting check, not proof of causal validity or explanation faithfulness. The
included token-deletion diagnostic is descriptive and includes one seeded random
comparison; it does not guarantee that highly attributed deletions outperform that
comparison on each example.

All nine targets in the final unified report had absolute SHAP additivity residuals
at or below approximately 1.11e-16. Some small autoencoder examples had LIME local
R-squared values around 0.30–0.33. The reports expose this weaker local fit instead
of treating every fitted explanation as equally reliable.

## Original AstroBERT compatibility

The saved encoder and separate linear head were loaded locally without a model
download. Original test row 6, a short phrase and an empty string all produced finite
1,864-output score vectors. For test row 6, the five leading concept names matched
the archived predictions. CPU float32 scores differed slightly from the archived
mixed-precision scores: maximum absolute difference 0.000705421 and mean absolute
difference 0.000017918. This was a numerical compatibility check on a sample, not a
fresh evaluation of the full test set.

The sampled long input had 583 tokens and was truncated at the saved 512-token
limit. Each perturbed text is independently tokenized and truncated, so later text
can enter the model after earlier words are removed. This behavior is recorded in
the explanation metadata.

## Reproduce the delivered explanation report

From the extracted project root, after installation:

```bash
python -m pytest -q
python scripts/run_explanation_demo.py --output-dir reports/my_adapter_demo
```

The demo loads the bundled artifacts sequentially, performs no model training, and
writes a standalone HTML report, JSON, CSV and signed influence plots. Its default
CPU thread count is two. The supplied report is at
`reports/validation/all_model_explanations/index.html`.

For an explanation using the original trained AstroBERT alone:

```bash
python scripts/06_lime_shap.py --model astrobert \
  --text "Galaxy evolution and star formation in molecular clouds." \
  --labels "star formation" --methods lime shap \
  --num-samples 64 --max-evals 129 --device cpu \
  --output-dir reports/my_astrobert_explanation
```

Use `README.md` for full training and evaluation commands. `--models all` uses the
full-default artifact locations and reports missing artifacts explicitly; it does
not silently substitute the bundled small demonstration models.

## Environment and remaining limits

`reports/validation/environment.json` records actual runtime imports and versions.
The explanation checks used LIME 0.2.0.1 and SHAP 0.49.1. Older SHAP 0.46 failed
with NumPy 2.3.5 and was replaced before the successful tests. Some earlier individual
report files carry explicit metadata-correction notes for a stale package-version
record; the final unified report was regenerated with the corrected runtime version.

No fresh download of the upstream dataset, full-corpus retraining, full new test-set
benchmark, or GPU run was performed. The preserved data/checkpoint and new inference
path were tested directly. Installation constraints and wheel construction were
checked, but this is not a claim that every supported operating system or every
dependency combination has been tested. Existing validation/test evaluation code
and original metrics remain available separately from the local explanation
diagnostics. Feature interaction values and causal conclusions are not implemented.
