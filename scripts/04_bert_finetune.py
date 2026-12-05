"""
04_bert_finetune.py
Owner: Group C
Purpose: Fine-tune astroBERT / BERT for multi-label UAT concept classification.
Run:
    python 04_bert_finetune.py
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

# MUST be set before transformers import
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from transformers import (
    AutoTokenizer, AutoModel, AutoConfig,
    DataCollatorWithPadding, TrainingArguments, Trainer,
    EarlyStoppingCallback,
)
from sklearn.metrics import f1_score

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))
from astroconcepts.utils import (
    LOCAL_CACHE_DIR,
    load_data,
    evaluate_model,
    get_label_frequency_vector,
    print_metrics,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
REPORTS_DIR = PROJECT_DIR / "reports"
FIG_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"
MODELS_DIR = REPORTS_DIR / "models"
CKPT_DIR = MODELS_DIR / "bert_checkpoints"
BEST_DIR = MODELS_DIR / "best_astrobert"

MODEL_NAME = "adsabs/astroBERT"
FALLBACK_MODEL_NAME = "bert-base-uncased"

MAX_LEN = 512
BATCH_SIZE = 8                    # lowered from 1; T4 16GB fits 8 at seq_len 512
GRAD_ACCUM_STEPS = 2              # effective batch = 16
LR = 2e-5
EPOCHS = 10                       # patience 3; warmup ~6%
WARMUP_FRAC = 0.06
SEED = 42
PATIENCE = 3
POS_WEIGHT_CLIP = (1.0, 100.0)    # same as 03_rnn_lstm_gru.py
SELECTION_THRESHOLD = 0.5         # checkpoint selection threshold (threshold-free)
THRESHOLD_GRID = np.arange(0.05, 0.95, 0.05)  # same grid as the other two scripts

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class AstroDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=MAX_LEN):
        self.texts = texts
        self.labels = np.asarray(labels, dtype=np.float32)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_len,
        )
        item = {k: torch.tensor(v, dtype=torch.long) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float32)
        return item


# ---------------------------------------------------------------------------
# WeightedBert: wrap AutoModel to apply BCEWithLogitsLoss(pos_weight)
# ---------------------------------------------------------------------------
class WeightedBert(nn.Module):
    """
    Wraps an AutoModel encoder + classification head so that loss is computed
    with class-weighted BCE. Passing this to Trainer replaces the default
    unweighted BCEWithLogitsLoss that AutoModelForSequenceClassification would use.
    """
    def __init__(self, encoder: nn.Module, num_labels: int, pos_weight: np.ndarray):
        super().__init__()
        self.encoder = encoder
        self.num_labels = num_labels
        self.classifier = nn.Linear(encoder.config.hidden_size, num_labels)
        self.dropout = nn.Dropout(encoder.config.hidden_dropout_prob
                                   if hasattr(encoder.config, "hidden_dropout_prob")
                                   else 0.1)
        self.register_buffer(
            "pos_weight",
            torch.tensor(pos_weight, dtype=torch.float32),
        )

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        outputs = self.encoder(
            input_ids=input_ids, attention_mask=attention_mask, **kwargs
        )
        # Use [CLS] representation
        pooled = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(self.dropout(pooled))
        if labels is not None:
            loss_fct = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
            loss = loss_fct(logits, labels.float())
            return {"loss": loss, "logits": logits}
        return {"logits": logits}

    def save_pretrained(self, path):
        # Save the inner encoder using HF's save_pretrained, plus our head
        Path(path).mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(path)
        torch.save(
            {
                "classifier_state_dict": self.classifier.state_dict(),
                "classifier_in_features": self.classifier.in_features,
                "classifier_out_features": self.classifier.out_features,
                "pos_weight": self.pos_weight.detach().cpu(),
            },
            Path(path) / "classifier_head.pt",
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def compute_pos_weight(freq: np.ndarray, n_train: int) -> np.ndarray:
    n_pos = np.maximum(freq.astype(np.float64), 1.0)
    n_neg = np.maximum(n_train - n_pos, 1.0)
    pw = n_neg / n_pos
    lo, hi = POS_WEIGHT_CLIP
    return np.clip(pw, lo, hi).astype(np.float32)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def tune_threshold(y_true, y_score, grid=THRESHOLD_GRID):
    best_t, best_f1 = float(grid[0]), -1.0
    for t in grid:
        f1 = f1_score(y_true, (y_score >= t).astype(int),
                      average="macro", zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), float(f1)
    return best_t, best_f1


def top1_fallback(y_score, y_pred):
    y_pred = y_pred.copy()
    empty = y_pred.sum(axis=1) == 0
    y_pred[empty, y_score[empty].argmax(axis=1)] = 1
    return y_pred


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def make_compute_metrics():
    """Threshold-free metrics used for checkpoint selection."""
    def _metrics(eval_pred):
        logits = eval_pred.predictions
        labels = eval_pred.label_ids
        probs = sigmoid(logits)
        preds = (probs >= SELECTION_THRESHOLD).astype(int)
        return {
            "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
            "f1_micro": float(f1_score(labels, preds, average="micro", zero_division=0)),
        }
    return _metrics


# ---------------------------------------------------------------------------
# Per-label F1 compression (mirrors 02_baseline_nb_lr.py / 03_rnn_lstm_gru.py)
# ---------------------------------------------------------------------------
def _histogram_10(arr):
    counts, edges = np.histogram(arr, bins=10, range=(0.0, 1.0))
    return {"bin_edges": [float(e) for e in edges],
            "counts": [int(c) for c in counts]}


def compress_metrics(metrics, per_label_f1_npz):
    out = {}
    for k, v in metrics.items():
        if isinstance(v, np.ndarray):
            if k == "per_label_f1":
                arr = np.asarray(v)
                out["per_label_f1_summary"] = {
                    "n_labels": int(arr.size),
                    "n_zero_f1": int((arr == 0).sum()),
                    "n_nonzero_f1": int((arr > 0).sum()),
                    "mean": float(arr.mean()),
                    "median": float(np.median(arr)),
                    "p90": float(np.percentile(arr, 90)),
                    "p99": float(np.percentile(arr, 99)),
                    "histogram": _histogram_10(arr),
                }
                np.savez_compressed(per_label_f1_npz, per_label_f1=arr)
                out["per_label_f1_npz"] = str(per_label_f1_npz)
            else:
                out[k] = v.tolist()
        elif isinstance(v, (np.floating, np.integer)):
            out[k] = float(v) if isinstance(v, np.floating) else int(v)
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------
def _git_sha():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_DIR, stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return None


def _sha256_of_file(path):
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _transformers_version():
    try:
        import transformers
        return transformers.__version__
    except Exception:
        return None


def build_provenance(model_name, model_config, num_labels, pos_weight_np,
                     mlb):
    return {
        "script": "04_bert_finetune.py",
        "owner": "Group C",
        "git_sha": _git_sha(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "torch": torch.__version__,
        "transformers": _transformers_version(),
        "cuda_available": bool(torch.cuda.is_available()),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "run_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": SEED,
        "model_name": model_name,
        "hidden_size": int(model_config.hidden_size),
        "num_labels_mlb": int(num_labels),
        "max_len": MAX_LEN,
        "batch_size": BATCH_SIZE,
        "grad_accum_steps": GRAD_ACCUM_STEPS,
        "effective_batch_size": BATCH_SIZE * GRAD_ACCUM_STEPS,
        "learning_rate": LR,
        "epochs": EPOCHS,
        "warmup_frac": WARMUP_FRAC,
        "early_stopping_patience": PATIENCE,
        "selection_threshold": SELECTION_THRESHOLD,
        "threshold_grid": THRESHOLD_GRID.tolist(),
        "fp16": bool(torch.cuda.is_available()),
        "pos_weight_clip": list(POS_WEIGHT_CLIP),
        "pos_weight_summary": {
            "min": float(pos_weight_np.min()),
            "median": float(np.median(pos_weight_np)),
            "max": float(pos_weight_np.max()),
        },
        "label_list_sha256": _sha256_of_file(
            Path(LOCAL_CACHE_DIR) / "label_list.json"
        ),
    }


# ---------------------------------------------------------------------------
# Load model with astroBERT -> bert-base fallback
# ---------------------------------------------------------------------------
def load_encoder(model_name):
    try:
        print(f"Loading encoder {model_name} ...")
        config = AutoConfig.from_pretrained(model_name)
        encoder = AutoModel.from_pretrained(model_name, config=config)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        return model_name, config, encoder, tokenizer
    except Exception as e:
        print(f"[WARN] Failed to load {model_name}: {e}")
        print(f"[WARN] Falling back to {FALLBACK_MODEL_NAME}.")
        config = AutoConfig.from_pretrained(FALLBACK_MODEL_NAME)
        encoder = AutoModel.from_pretrained(FALLBACK_MODEL_NAME, config=config)
        tokenizer = AutoTokenizer.from_pretrained(FALLBACK_MODEL_NAME)
        return FALLBACK_MODEL_NAME, config, encoder, tokenizer


# ---------------------------------------------------------------------------
# Train-curve figure
# ---------------------------------------------------------------------------
def plot_train_curve(log_history, out_path):
    train_loss, val_epoch, val_macro, val_micro = [], [], [], []
    for rec in log_history:
        if "loss" in rec and "epoch" in rec and "eval_f1_macro" not in rec:
            train_loss.append((rec["epoch"], rec["loss"]))
        if "eval_f1_macro" in rec:
            val_epoch.append(rec["epoch"])
            val_macro.append(rec["eval_f1_macro"])
            val_micro.append(rec["eval_f1_micro"])

    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train loss", color="#2C3E50")
    if train_loss:
        xs, ys = zip(*train_loss)
        ax1.plot(xs, ys, "-", color="#2C3E50", label="train loss")
    ax1.tick_params(axis="y", labelcolor="#2C3E50")

    ax2 = ax1.twinx()
    ax2.set_ylabel("F1 on val", color="#C0392B")
    if val_epoch:
        ax2.plot(val_epoch, val_macro, "-s", color="#C0392B",
                 label="val macro-F1")
        ax2.plot(val_epoch, val_micro, "--s", color="#C0392B",
                 alpha=0.6, label="val micro-F1")
    ax2.tick_params(axis="y", labelcolor="#C0392B")

    ax1.set_title("astroBERT train curve (selection threshold "
                  f"{SELECTION_THRESHOLD})")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
               loc="center right", frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"  saved {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    BEST_DIR.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        print("WARNING: CUDA not available. astroBERT fine-tuning on CPU is "
              "not practical; Group C should use the GCP T4 VM.")

    set_seed(SEED)

    print("Loading data ...")
    train_texts, train_labels, mlb = load_data(
        "train", cache_dir=LOCAL_CACHE_DIR
    )
    val_texts, val_labels, _ = load_data("val", cache_dir=LOCAL_CACHE_DIR)
    test_texts, test_labels, _ = load_data("test", cache_dir=LOCAL_CACHE_DIR)
    print(f"Train: {len(train_texts)}, Val: {len(val_texts)}, "
          f"Test: {len(test_texts)}, Labels: {len(mlb.classes_)}")

    if not (train_texts and val_texts and test_texts):
        raise ValueError("Empty split(s) — run 01_split_data.py first.")

    freq = get_label_frequency_vector(train_labels)
    n_train = len(train_texts)
    num_labels = len(mlb.classes_)

    pos_weight_np = compute_pos_weight(freq, n_train)
    print(f"pos_weight: min={pos_weight_np.min():.3f} "
          f"median={np.median(pos_weight_np):.3f} "
          f"max={pos_weight_np.max():.3f} (clip {POS_WEIGHT_CLIP})")

    # ---- Load model ----
    model_name, config, encoder, tokenizer = load_encoder(MODEL_NAME)
    model = WeightedBert(encoder, num_labels, pos_weight_np).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {model_name}  hidden_size={config.hidden_size}  "
          f"params={n_params:,}")

    train_ds = AstroDataset(train_texts, train_labels, tokenizer)
    val_ds = AstroDataset(val_texts, val_labels, tokenizer)
    test_ds = AstroDataset(test_texts, test_labels, tokenizer)

    # ---- Training arguments ----
    steps_per_epoch = math.ceil(len(train_ds) / (BATCH_SIZE * GRAD_ACCUM_STEPS))
    total_steps = steps_per_epoch * EPOCHS
    warmup_steps = max(1, int(round(total_steps * WARMUP_FRAC)))
    print(f"steps/epoch={steps_per_epoch}  total_steps={total_steps}  "
          f"warmup_steps={warmup_steps}")

    args = TrainingArguments(
        output_dir=str(CKPT_DIR),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE * 2,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        num_train_epochs=EPOCHS,
        learning_rate=LR,
        warmup_steps=warmup_steps,
        logging_steps=50,
        save_total_limit=2,
        seed=SEED,
        data_seed=SEED,
        fp16=torch.cuda.is_available(),
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=make_compute_metrics(),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=PATIENCE)],
    )

    print("Fine-tuning ...")
    trainer.train()

    # ---- Best checkpoint info ----
    log_history = trainer.state.log_history
    best_epoch = None
    for rec in log_history:
        if "eval_f1_macro" in rec and rec["eval_f1_macro"] is not None:
            if best_epoch is None or rec["eval_f1_macro"] > best_epoch["f1"]:
                best_epoch = {"epoch": rec.get("epoch"), "f1": rec["eval_f1_macro"]}
    print(f"Best epoch by val macro-F1 (thr={SELECTION_THRESHOLD}): {best_epoch}")

    # ---- Tune final threshold on val ----
    print("\nTuning final threshold on val ...")
    val_pred = trainer.predict(val_ds)
    val_probs = sigmoid(val_pred.predictions)
    thr_best, val_macro_f1 = tune_threshold(val_labels, val_probs)
    print(f"Tuned threshold: {thr_best:.2f}  val macro-F1: {val_macro_f1:.4f}")

    # ---- Evaluate on test ----
    print("\n=== Test Set Evaluation ===")
    test_pred = trainer.predict(test_ds)
    test_probs = sigmoid(test_pred.predictions)
    assert len(test_probs) == len(test_labels), "row mismatch test/test_labels"

    y_pred = (test_probs >= thr_best).astype(int)
    y_pred = top1_fallback(test_probs, y_pred)
    metrics = evaluate_model(
        test_labels, test_probs, y_pred=y_pred,
        threshold=thr_best, label_freq=freq,
    )
    print_metrics({k: v for k, v in metrics.items() if k != "per_label_f1"})

    # ---- Save model + tokenizer + label_list ----
    model.save_pretrained(str(BEST_DIR))
    tokenizer.save_pretrained(str(BEST_DIR))
    with open(BEST_DIR / "label_list.json", "w") as f:
        json.dump(list(mlb.classes_), f, indent=2)
    print(f"Model + tokenizer + label_list saved to {BEST_DIR}")

    # ---- Save predictions for LIME/SHAP ----
    np.savez_compressed(
        MODELS_DIR / "bert_predictions_test.npz",
        test_probs=test_probs.astype(np.float32),
        test_labels=np.asarray(test_labels, dtype=np.int8),
        threshold=np.float32(thr_best),
    )
    print(f"Saved {MODELS_DIR / 'bert_predictions_test.npz'}")

    # ---- Save metrics ----
    npz_path = MODELS_DIR / "bert_per_label_f1.npz"
    plot_train_curve(log_history, FIG_DIR / "13_astrobert_train_curve.png")

    # Strip the bulky log_history from the JSON but keep a compact train_curve
    compact_curve = []
    for rec in log_history:
        if "eval_f1_macro" in rec:
            compact_curve.append({
                "epoch": float(rec.get("epoch", 0)),
                "val_f1_macro": float(rec["eval_f1_macro"]),
                "val_f1_micro": float(rec["eval_f1_micro"]),
            })
        elif "loss" in rec and "epoch" in rec:
            compact_curve.append({
                "epoch": float(rec["epoch"]),
                "train_loss": float(rec["loss"]),
            })

    report = {
        "provenance": build_provenance(
            model_name, config, num_labels, pos_weight_np, mlb,
        ),
        "data": {
            "train_records": len(train_texts),
            "val_records": len(val_texts),
            "test_records": len(test_texts),
            "num_labels": num_labels,
        },
        "model": {
            "threshold": float(thr_best),
            "val_macro_f1_at_best_threshold": float(val_macro_f1),
            "best_checkpoint": best_epoch,
            "train_curve": compact_curve,
            "metrics": compress_metrics(metrics, npz_path),
        },
    }
    out_path = METRICS_DIR / "bert_metrics.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"\nMetrics saved to {out_path}")


if __name__ == "__main__":
    main()