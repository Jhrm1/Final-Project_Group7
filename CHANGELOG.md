# Changes in 0.2.0 — Explainability Edition

## Main delivery

- Added `06_lime_shap.py` and the reusable `astroconcepts.explain` module.
- Added frozen prediction adapters for Naive Bayes, logistic regression, BiLSTM,
  BiGRU and the original fine-tuned AstroBERT.
- Added regression explanation targets for normalized SVD components and both
  autoencoder reconstruction errors.
- Added standalone HTML, signed token plots, per-case JSON, token CSV, explicitly
  selected-sample aggregates, inference-cost metadata and diagnostic checks.
- Added an ordinary saved-model prediction CLI.

## Model persistence and supplied Group B integration

- Baselines now save fitted TF-IDF pipelines, selected smoothing, thresholds, labels,
  source fingerprints and test predictions. Serialization uses importable package functions.
- Reconciled the supplied Group B orchestration with the RNN trainer: training/evaluation
  CLI, architecture variants, portable safe checkpoints, vocabulary, settings, split hashes,
  validation selection, fixed test evaluation, explicit CUDA requirements and smoke guards.
- Preserved the original recurrent architecture while adding configurable layer count.
- Newly trained baselines/RNNs use consistent validation/final fallback rules.
- AstroBERT writes portable inference metadata and checks saved test-label compatibility.
- Original historical full-data metrics and original AstroBERT weights were preserved.

## SVD/autoencoder

- Corrected numeric-category versus label-name plotting; every plotted paper is accounted for.
- Split reconstruction validation before fitting preprocessing.
- Train-fitted held-out projection, with PCA fallback, replaces the joint train/test embedding.
- Saved preprocessing, projector, model configurations/weights, labels and artifact hashes.
- Added reconstruction diagnostics and new-text inference without refitting.
- Added configurable isolated smoke runs and clear scope labels.

## Verification and documentation

- Added meaningful mathematical/behavioral tests and executed actual-library explanations
  through all eight adapters; see the final validation report.
- Updated installation, data paths, split counts, run instructions and dependency bounds.
- Pinned SHAP 0.49.1 to resolve the observed older-SHAP/NumPy incompatibility.
- Retained original proposals/simulator as historical documents, with current status explicit.

## Scope limits

This is an implementation and interoperability upgrade, not a new full-corpus model
benchmark. Historical NB/LR fitted models and historical RNN weights were not in the
attachment. Supplied replacement smoke models are explicitly labelled and must not be
attributed the historical scores. Full training commands are provided for all families.
