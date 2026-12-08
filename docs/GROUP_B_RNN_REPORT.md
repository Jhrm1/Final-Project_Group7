# Group B (RNN: BiLSTM & BiGRU) — Reproducible Package, Report & Slide Summary

This document packages the reproducible Group B recurrent-neural-network experiments (Issues #7–#10) for the group report, presentation slides, and teammate reruns.

---

## 1. Environment, Shared Data & Evaluation Rules

### Training & Evaluation Environment (AWS CUDA Host)
- **Hardware:** AWS EC2 (`NVIDIA A10G` GPU)
- **Software:** Python `3.13.14`, PyTorch `2.13.0+cu130`, CUDA `13.0`, NumPy `2.4.4`, scikit-learn `1.9.0`
- **Determinism:** `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `seed=42` across `random`, `numpy`, `torch`, `cuda`, and `cudnn.deterministic=True`

### Shared Data Splits (`data/data_cache/`)
| Split | Records | SHA-256 |
| --- | ---: | --- |
| `train.jsonl` | 16,475 | `722a443e2dc208fb5107573cd0ab80c8eb09e4d8ca4729f897d0f1bc906bcc1d` |
| `val.jsonl` | 1,899 | `dc83a3e9baa163a167d3b52d05713e497c3a3473d7b7846ca392f245c461bed7` |
| `test.jsonl` | 3,328 | `acbcf833847f926c3681febac95a4616fe492f85daf97023e3ced675869d3453` |

- **Label space:** `1,864` Unified Astronomy Thesaurus (UAT) concepts (`label_list.json`).
- **Evaluation rules:**
  - Best checkpoint epoch and global probability threshold (grid `0.05` to `0.90` in steps of `0.05`) are selected **strictly on validation Macro-F1**. The test split is never touched during training or architecture selection.
  - Final test predictions apply the frozen global threshold (`score >= threshold`) with **top-1 fallback** when no label exceeds the threshold.

### Shared Model & Training Configuration
- **Tokenization & vocabulary:** Whitespace/regex word-level vocabulary built on `train.jsonl` only (`50,002` tokens including `<pad>=0`, `<unk>=1`), `max_len=256`.
- **Architecture:** `nn.Embedding(50002, 200, padding_idx=0)` → Bidirectional LSTM or GRU → **masked mean-pooling** over non-padding tokens → `Dropout` → `Linear(2 * hidden_dim, 1864)`.
- **Optimization:** `Adam` (`lr=1e-3`, `weight_decay=0.0`), `batch_size=32`, `grad_accum_steps=1`, `epochs_max=25`, `early_stopping_patience=3`.

---

## 2. Five Full Run Commands & Artifact Locations

Run from the repository root with `export CUBLAS_WORKSPACE_CONFIG=:4096:8`:

1. **Matched BiLSTM baseline (Issue #7):**
   ```bash
   python scripts/03_rnn_lstm_gru.py train --model lstm \
     --hidden-dim 128 --num-layers 1 --dropout 0.3 --seed 42 --epochs 25 \
     --require-cuda --output-dir outputs/group-b/issue-7/lstm
   ```
2. **Matched BiGRU baseline (Issue #7):**
   ```bash
   python scripts/03_rnn_lstm_gru.py train --model gru \
     --hidden-dim 128 --num-layers 1 --dropout 0.3 --seed 42 --epochs 25 \
     --require-cuda --output-dir outputs/group-b/issue-7/gru
   ```
   *(Or run both matched baselines sequentially via `bash scripts/run_group_b_baselines.sh outputs/group-b/issue-7`.)*
3. **BiGRU validation architecture sweep (Issue #8 — 3 single-setting variants):**
   ```bash
   python scripts/run_group_b_gru_sweep.py \
     --baseline-dir outputs/group-b/issue-7/gru \
     --output-dir outputs/group-b/issue-8-sweep
   ```
4. **Frozen test evaluation & comparison table (Issue #9):**
   ```bash
   python scripts/run_group_b_final_evaluation.py \
     --baseline-dir outputs/group-b/issue-7 \
     --selection outputs/group-b/issue-8-sweep/validation_selection.json \
     --group-a-metrics reports/metrics/baseline_metrics.json \
     --output-dir outputs/group-b/issue-9-final
   ```
5. **Single-checkpoint evaluation / sample prediction reload:**
   ```bash
   python scripts/03_rnn_lstm_gru.py evaluate \
     --checkpoint outputs/group-b/issue-8-sweep/gru-hidden-256/gru_model.pt \
     --output-dir outputs/group-b/eval-gru-h256
   # Or run inference on raw text:
   python scripts/predict.py --model gru \
     --checkpoint outputs/group-b/issue-8-sweep/gru-hidden-256/gru_model.pt \
     --text "Asteroseismology of red giant stars..."
   ```

### Committed Repository Artifacts
- **Evaluation metrics & summary:** [reports/metrics/group_b_final_evaluation.json](file:///d:/coding/Python/GenerativeAI%20homework/NLP_final_project/reports/metrics/group_b_final_evaluation.json), [reports/metrics/group_b_final_evaluation.md](file:///d:/coding/Python/GenerativeAI%20homework/NLP_final_project/reports/metrics/group_b_final_evaluation.md)
- **Learning curves:**
  - Matched BiLSTM baseline: [11_bilstm_baseline_train_curve.png](../reports/figures/group_b/11_bilstm_baseline_train_curve.png)
  - Selected BiGRU (`hidden_dim=256`): [12_bigru_selected_train_curve.png](../reports/figures/group_b/12_bigru_selected_train_curve.png)
- **AWS full checkpoints (`~43–46 MB` each, excluded from git):**
  - BiLSTM baseline: `/home/ubuntu/NLP_Final_Project/outputs/group-b/issue-7-baselines.VYxVNF/lstm/lstm_model.pt`
  - Selected BiGRU: `/home/ubuntu/NLP_Final_Project/outputs/group-b/issue-8-gru-sweep.X3TT21/runs/gru-hidden-256/gru_model.pt`

---

## 3. Portable Checkpoint Packaging & Reload Verification

Each saved `.pt` checkpoint bundles all artifacts required for standalone inference without retraining:
- `vocab` (`50,002` tokens), `classes` (`1,864` UAT concepts in fixed order), `max_len` (`256`)
- `model_settings` (`vocab_size`, `embed_dim`, `hidden_dim`, `num_labels`, `rnn_type`, `pad_idx`, `dropout`, `num_layers`)
- `threshold` (frozen validation-tuned threshold), `label_freq`, `split_sha256`, and `model_state_dict` / `state_dict`

`astroconcepts.rnn.load_checkpoint` loads with `torch.load(..., weights_only=True)` and validates vocabulary/class/split consistency (and supports both `model_state_dict` and `state_dict` keys).

### Reload Verification on `test.jsonl[0]` (True label: `['a giant stars']`)
Reloading each AWS checkpoint twice on CPU produced identical probabilities (`max_abs_diff = 0.0`):
- **BiLSTM baseline** (`hidden_dim=128`, `threshold=0.70`, `vocab=50,002`, `classes=1,864`):
  - `max_reload_diff = 0.0`
  - Top-3 probabilities: `red giant stars` (`0.9966`), `asteroseismology` (`0.9914`), `stellar abundances` (`0.9850`)
- **BiGRU selected** (`hidden_dim=256`, `threshold=0.60`, `vocab=50,002`, `classes=1,864`):
  - `max_reload_diff = 0.0`
  - Top-3 probabilities: `asteroseismology` (`0.9985`), `red giant stars` (`0.9977`), `red giant branch` (`0.9661`)

---

## 4. Validation Experiment Table (Issues #7 & #8)

All runs used `seed=42`, `embed_dim=200`, `max_len=256`, `epochs_max=25`. Selection criterion: **Validation Macro-F1**.

| Run | Architecture | `hidden_dim` | `num_layers` | `dropout` | Best Epoch | Threshold | Val Macro-F1 | Selected |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| BiLSTM baseline | BiLSTM | 128 | 1 | 0.30 | 23 | 0.70 | 0.1018 | — |
| BiGRU baseline | BiGRU | 128 | 1 | 0.30 | 22 | 0.70 | 0.1264 | — |
| **BiGRU (`hidden_dim=256`)** | **BiGRU** | **256** | **1** | **0.30** | **23** | **0.60** | **0.1361** | **Yes** |
| BiGRU (`num_layers=2`) | BiGRU | 128 | 2 | 0.30 | 24 | 0.75 | 0.1177 | — |
| BiGRU (`dropout=0.5`) | BiGRU | 128 | 1 | 0.50 | 22 | 0.80 | 0.1177 | — |

### Learning Curves
- Matched BiLSTM baseline: `reports/figures/group_b/11_bilstm_baseline_train_curve.png`
- Selected BiGRU (`hidden_dim=256`): `reports/figures/group_b/12_bigru_selected_train_curve.png`

---

## 5. Final Test Comparison Table (Issue #9)

Evaluated once on the frozen `test.jsonl` split (`3,328` documents, `1,864` labels). Group A rows are the existing repository baseline references on the same split.

| Model | Macro-F1 | Micro-F1 | P@1 | P@3 | P@5 | R@1 | R@3 | R@5 | Head F1 (`>500`) | Torso F1 (`50–500`) | Tail F1 (`<50`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + Naive Bayes (Group A) | 0.1860 | 0.3439 | 0.6328 | 0.4757 | 0.3868 | 0.1831 | 0.3836 | 0.5014 | 0.4803 | 0.3406 | 0.1486 |
| TF-IDF + Logistic Regression (Group A) | 0.2073 | 0.3880 | 0.6761 | 0.5112 | 0.4140 | 0.1960 | 0.4106 | 0.5370 | 0.5742 | 0.3943 | 0.1620 |
| BiLSTM baseline | 0.1036 | 0.2523 | 0.4663 | 0.3458 | 0.2850 | 0.1329 | 0.2761 | 0.3693 | 0.4943 | 0.2566 | 0.0661 |
| BiGRU baseline | 0.1249 | 0.2938 | 0.5340 | 0.3887 | 0.3169 | 0.1520 | 0.3154 | 0.4155 | 0.5319 | 0.2958 | 0.0832 |
| **BiGRU selected (`hidden_dim=256`)** | **0.1416** | **0.3272** | **0.5772** | **0.4135** | **0.3383** | **0.1638** | **0.3327** | **0.4412** | **0.5493** | **0.3264** | **0.0967** |

---

## 6. Error Analysis, Class Weighting & Limits

### Matched Architecture & Sweep Takeaways
- **BiGRU vs. BiLSTM (matched settings):** Switching from BiLSTM to BiGRU improved test Macro-F1 by **+2.13 percentage points** (`0.1036` → `0.1249`) and Micro-F1 by **+4.15 percentage points** (`0.2523` → `0.2938`), with consistent gains across Head (`+3.76` pp), Torso (`+3.92` pp), and Tail (`+1.71` pp) bins.
- **Impact of single-setting BiGRU variants (validation Macro-F1 vs. `0.1264` baseline):**
  - Increasing `hidden_dim` from `128` to `256` improved validation Macro-F1 by **+0.96 pp** (`0.1361`) and test Macro-F1 by **+1.67 pp** (`0.1416`), as wider hidden states preserve more capacity for 1,864 simultaneous concepts.
  - Stacking `num_layers=2` dropped validation Macro-F1 by **-0.87 pp** (`0.1177`), indicating optimization difficulty / overfitting on 16.5k abstracts without pretrained embeddings.
  - Increasing `dropout` to `0.5` dropped validation Macro-F1 by **-0.88 pp** (`0.1177`), over-regularizing the masked mean-pooled representation.

### Head / Torso / Tail Breakdown & Representative Tail-Label Misses
- The UAT label distribution is heavily long-tailed: **1,506 of 1,864 labels (80.8%)** are Tail labels (`<50` training examples), `351` (18.8%) are Torso (`50–500`), and only `7` (0.4%) are Head (`>500`).
- On the selected BiGRU, Head F1 reaches **0.5493** (close to Logistic Regression's `0.5742`), whereas Tail F1 is **0.0967** (vs. `0.1620` for Logistic Regression). Because Macro-F1 weights all 1,864 labels equally, the Tail bin accounts for ~**5.27** of the **6.57 percentage point** Macro-F1 gap between the selected BiGRU (`0.1416`) and TF-IDF + Logistic Regression (`0.2073`).
- Of the 1,506 Tail labels, `1,096` appear in `test.jsonl` (the other `410` have 0 test examples). The selected BiGRU scores `F1 = 0.0` on **685** of those 1,096 present Tail labels (vs. `703` for BiLSTM and `697` for BiGRU baseline).
- **Representative Tail-label misses (`train < 50`, `test >= 7`, `F1 = 0.0` on selected BiGRU):**
  - `galaxy stellar halos` (43 train, 10 test)
  - `optical astronomy` (40 train, 9 test)
  - `solar abundances` (41 train, 8 test)
  - `classification` (38 train, 8 test)
  - `interacting galaxies` (36 train, 8 test)
  - `radio spectroscopy` (33 train, 8 test)
  - `hst photometry` (38 train, 7 test)
  - `galaxy jets` (37 train, 7 test)

### Class-Weighting Method & Its Limits
- **Method:** `BCEWithLogitsLoss` with per-label positive weights `pos_weight = clip((N - n_pos) / n_pos, 1.0, 100.0)` computed solely from `train.jsonl`.
- **Limits:**
  1. Clipping at `100.0` prevents gradient explosion, but for labels with `<160` positives in `16,475` documents (`n_neg / n_pos > 100`), the weight saturates while negative examples still dominate.
  2. High `pos_weight` inflates raw sigmoid probabilities on moderately rare labels, which forces the validation threshold tuner to select high global thresholds (`0.60–0.80`) and still hurts precision on rare concepts.
  3. Training word embeddings from scratch on 16.5k abstracts cannot reliably generalize to rare domain terms (`hst photometry`, `galaxy stellar halos`) compared to TF-IDF n-gram features or pretrained transformers.

---

## 7. Ready-to-Use Report Section (Methods & Results)

> **Methods (Group B — Recurrent Neural Networks).** We trained bidirectional LSTM and GRU multi-label classifiers on the shared split (`16,475` train, `1,899` validation, `3,328` test; `1,864` UAT concepts). Abstracts were tokenized into a `50,002`-token vocabulary built strictly on the training set (capped at `max_len=256`) and embedded into `200`-dimensional vectors trained from scratch. Bidirectional recurrent hidden states were aggregated via masked mean-pooling over non-padding tokens, followed by dropout and a linear classification head. To counter severe label imbalance, we used `BCEWithLogitsLoss` with per-label `pos_weight = clip((N - n_pos) / n_pos, 1.0, 100.0)`. Models were trained with Adam (`lr=1e-3`, `batch_size=32`, up to `25` epochs with early stopping patience `3`, `seed=42`). Both checkpoint epoch and a global decision threshold (`0.05–0.90`) were selected exclusively on validation Macro-F1, with top-1 fallback for empty predictions. After a matched comparison (`hidden_dim=128`, `1` layer, `dropout=0.3`), we ran a three-variant BiGRU validation sweep (`hidden_dim=256`, `num_layers=2`, `dropout=0.5`) and evaluated frozen checkpoints once on the test split.
>
> **Results.** Under matched hyperparameters, BiGRU outperformed BiLSTM by `+2.13` percentage points in test Macro-F1 (`0.1249` vs. `0.1036`) and `+4.15` points in Micro-F1 (`0.2938` vs. `0.2523`). On validation, widening the BiGRU to `hidden_dim=256` improved Macro-F1 from `0.1264` to `0.1361`, whereas stacking two layers (`0.1177`) or raising dropout to `0.5` (`0.1177`) degraded performance. On the frozen test set, the validation-selected BiGRU achieved `0.1416` Macro-F1, `0.3272` Micro-F1, and `0.5772` P@1, improving across all three frequency bins (`0.5493` Head, `0.3264` Torso, `0.0967` Tail). While competitive with TF-IDF + Logistic Regression on Head labels (`0.5493` vs. `0.5742`), the scratch-trained RNN lags on the `1,506` Tail labels (`80.8%` of UAT concepts), where `685` of `1,096` test-present Tail labels receive `0.0` F1, explaining most of the gap to linear TF-IDF baselines (`0.2073` Macro-F1).

---

## 8. Concise Slide-Ready Summary

- **Setup:** BiLSTM vs. BiGRU on 16.5k train / 1.9k val / 3.3k test (`1,864` UAT labels); masked mean-pooling + `BCEWithLogitsLoss` (`pos_weight` clipped at `100`); val Macro-F1 selects epoch & threshold.
- **Architecture Comparison (Matched):** BiGRU beats BiLSTM by **+2.13 pp Macro-F1** (`0.1249` vs. `0.1036`) and **+4.15 pp Micro-F1** (`0.2938` vs. `0.2523`).
- **BiGRU Sweep (Val Macro-F1):** `hidden_dim=256` wins (**0.1361** vs. `0.1264` baseline); `2 layers` (`0.1177`) and `dropout=0.5` (`0.1177`) hurt.
- **Final Test Results (Selected BiGRU):** Macro-F1 **0.1416**, Micro-F1 **0.3272**, **P@1 = 0.5772** (~58% top-1 accuracy).
- **Bottleneck:** Strong on Head concepts (`0.5493` F1), weak on Tail `<50` (`0.0967` F1; `685/1,096` test-present tail labels at `0.0` F1) because scratch embeddings lack rare-term signal compared to TF-IDF (`0.2073` Macro-F1) or pretrained transformers.
