"""
03_rnn_lstm_gru.py
Owner: Group B
Purpose: LSTM / GRU for multi-label UAT concept classification.

"""
from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))
from astroconcepts.utils import (
    LOCAL_CACHE_DIR,
    load_data,
    evaluate_model,
    get_label_frequency_vector,
    print_metrics,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
FIG_DIR = PROJECT_DIR / "reports" / "figures"
METRICS_DIR = PROJECT_DIR / "reports" / "metrics"
MODELS_DIR = PROJECT_DIR / "reports" / "models"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MAX_LEN = 256
EMBED_DIM = 200
HIDDEN_DIM = 128
BATCH_SIZE = 32
GRAD_ACCUM_STEPS = 1              # proposal §10: raise to 4 or 8 if GPU OOM
EPOCHS_MAX = 25                   # upper bound; early stopping does the real work
PATIENCE = 3                      # epochs without val macro-F1 improvement
LR = 1e-3
WEIGHT_DECAY = 0.0
POS_WEIGHT_CLIP = (1.0, 100.0)    # inverse-freq ratio is ~5500 at the extreme Tail
SEED = 42

# Threshold grid for tuning macro-F1 on val (same scale as 02_baseline_nb_lr.py
# LR_GRID so the two files use a comparable operating point).
THRESHOLD_GRID = np.arange(0.05, 0.95, 0.05)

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


def _data_loader_generator():
    g = torch.Generator()
    g.manual_seed(SEED)
    return g


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=MAX_LEN):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        tokens = self.texts[idx].lower().split()[: self.max_len]
        ids = [self.vocab.get(t, self.vocab["<unk>"]) for t in tokens]
        if len(ids) < self.max_len:
            ids += [self.vocab["<pad>"]] * (self.max_len - len(ids))
        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.float32),
        )


def build_vocab(texts, max_vocab: int = 50_000) -> dict:
    counter = Counter()
    for t in texts:
        counter.update(t.lower().split())
    vocab = {"<pad>": 0, "<unk>": 1}
    for word, _ in counter.most_common(max_vocab):
        vocab[word] = len(vocab)
    return vocab


# ---------------------------------------------------------------------------
# Model: masked mean-pool over BiLSTM/BiGRU outputs
# ---------------------------------------------------------------------------
class RNNClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_labels,
                 rnn_type="lstm", pad_idx=0, dropout=0.3):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        RNN = nn.LSTM if rnn_type == "lstm" else nn.GRU
        self.rnn = RNN(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_labels)

    def forward(self, x):
        emb = self.embedding(x)                       # (B, L, D)
        out, _ = self.rnn(emb)                        # (B, L, 2H)
        # Masked mean over non-pad positions.
        mask = (x != self.pad_idx).unsqueeze(-1).float()   # (B, L, 1)
        denom = mask.sum(dim=1).clamp(min=1.0)             # (B, 1)
        pooled = (out * mask).sum(dim=1) / denom           # (B, 2H)
        return self.fc(self.dropout(pooled))               # (B, num_labels)


# ---------------------------------------------------------------------------
# Class weighting
# ---------------------------------------------------------------------------
def compute_pos_weight(freq: np.ndarray, n_train: int) -> np.ndarray:
    """
    BCEWithLogitsLoss pos_weight = n_neg / n_pos, clipped to POS_WEIGHT_CLIP.
    For a label with only 3 positives out of 16,475, this yields ~5490
    (clipped to 100); for a head label with 5,000 positives, ~2.3.
    """
    n_pos = np.maximum(freq.astype(np.float64), 1.0)
    n_neg = np.maximum(n_train - n_pos, 1.0)
    pw = n_neg / n_pos
    lo, hi = POS_WEIGHT_CLIP
    return np.clip(pw, lo, hi).astype(np.float32)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def predict_scores(model, loader):
    model.eval()
    out = []
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(DEVICE)
            out.append(torch.sigmoid(model(x)).cpu().numpy())
    return np.vstack(out)


def tune_threshold(y_true, y_score, grid=THRESHOLD_GRID):
    from sklearn.metrics import f1_score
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
# Provenance
# ---------------------------------------------------------------------------
def _git_sha():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=HERE, stderr=subprocess.DEVNULL,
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


def build_provenance(mlb):
    return {
        "script": "03_rnn_lstm_gru.py",
        "owner": "Group B",
        "git_sha": _git_sha(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "run_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": SEED,
        "max_len": MAX_LEN,
        "embed_dim": EMBED_DIM,
        "hidden_dim": HIDDEN_DIM,
        "batch_size": BATCH_SIZE,
        "grad_accum_steps": GRAD_ACCUM_STEPS,
        "effective_batch_size": BATCH_SIZE * GRAD_ACCUM_STEPS,
        "learning_rate": LR,
        "weight_decay": WEIGHT_DECAY,
        "epochs_max": EPOCHS_MAX,
        "early_stopping_patience": PATIENCE,
        "pos_weight_clip": list(POS_WEIGHT_CLIP),
        "threshold_grid": THRESHOLD_GRID.tolist(),
        "num_labels_mlb": len(mlb.classes_),
        "label_list_sha256": _sha256_of_file(
            Path(LOCAL_CACHE_DIR) / "label_list.json"
        ),
    }


# ---------------------------------------------------------------------------
# Per-label F1 compression (mirrors 02_baseline_nb_lr.py)
# ---------------------------------------------------------------------------
def _histogram_10(arr):
    counts, edges = np.histogram(arr, bins=10, range=(0.0, 1.0))
    return {"bin_edges": [float(e) for e in edges],
            "counts": [int(c) for c in counts]}


def _json_metrics(metrics, per_label_f1_npz, model_name):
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
# Training loop
# ---------------------------------------------------------------------------
def train_rnn(rnn_type: str,
              train_texts, train_labels,
              val_texts, val_labels,
              test_texts, test_labels,
              vocab, mlb, freq, n_train, provenance):
    print(f"\n{'=' * 60}\n=== Training {rnn_type.upper()} ===\n{'=' * 60}")
    set_seed(SEED)  # re-seed before each model so LSTM and GRU see identical init

    train_ds = TextDataset(train_texts, train_labels, vocab)
    val_ds = TextDataset(val_texts, val_labels, vocab)
    test_ds = TextDataset(test_texts, test_labels, vocab)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        generator=_data_loader_generator(), num_workers=0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=0,
    )
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=0,
    )

    model = RNNClassifier(
        len(vocab), EMBED_DIM, HIDDEN_DIM, len(mlb.classes_),
        rnn_type=rnn_type, pad_idx=vocab["<pad>"],
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY,
    )

    pos_weight_np = compute_pos_weight(freq, n_train)
    pos_weight = torch.tensor(pos_weight_np, dtype=torch.float32).to(DEVICE)
    print(f"pos_weight: min={pos_weight_np.min():.3f} "
          f"median={np.median(pos_weight_np):.3f} "
          f"max={pos_weight_np.max():.3f} "
          f"(clip {POS_WEIGHT_CLIP})")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    history = []
    best_val_macro_f1 = -1.0
    best_epoch = 0
    best_state = None
    epochs_since_improvement = 0

    for epoch in range(1, EPOCHS_MAX + 1):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()

        for step, (x, y) in enumerate(train_loader, start=1):
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            loss = criterion(logits, y) / GRAD_ACCUM_STEPS
            loss.backward()
            if step % GRAD_ACCUM_STEPS == 0:
                optimizer.step()
                optimizer.zero_grad()
            total_loss += loss.item() * GRAD_ACCUM_STEPS

        # Flush any remainder
        if len(train_loader) % GRAD_ACCUM_STEPS != 0:
            optimizer.step()
            optimizer.zero_grad()

        train_loss = total_loss / max(len(train_loader), 1)

        # ---- Validation ----
        val_score = predict_scores(model, val_loader)
        thr_val, val_macro_f1 = tune_threshold(val_labels, val_score)
        from sklearn.metrics import f1_score
        val_micro_f1 = float(f1_score(
            val_labels, (val_score >= thr_val).astype(int),
            average="micro", zero_division=0,
        ))

        history.append({
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_threshold": float(thr_val),
            "val_macro_f1": float(val_macro_f1),
            "val_micro_f1": float(val_micro_f1),
        })
        print(f"Epoch {epoch:02d} | loss {train_loss:.4f} | "
              f"val macro-F1 {val_macro_f1:.4f} (thr {thr_val:.2f}) | "
              f"val micro-F1 {val_micro_f1:.4f}")

        if val_macro_f1 > best_val_macro_f1 + 1e-5:
            best_val_macro_f1 = val_macro_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1
            if epochs_since_improvement >= PATIENCE:
                print(f"Early stopping at epoch {epoch} "
                      f"(no val improvement for {PATIENCE} epochs).")
                break

    # ---- Load best checkpoint ----
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"Best epoch: {best_epoch} (val macro-F1 {best_val_macro_f1:.4f})")

    # ---- Threshold tuned on val, applied to test ----
    val_score_best = predict_scores(model, val_loader)
    thr_best, _ = tune_threshold(val_labels, val_score_best)

    test_score = predict_scores(model, test_loader)
    y_pred = (test_score >= thr_best).astype(int)
    y_pred = top1_fallback(test_score, y_pred)

    metrics = evaluate_model(
        test_labels, test_score, y_pred=y_pred,
        threshold=thr_best, label_freq=freq,
    )
    print(f"\n--- {rnn_type.upper()} TEST results (thr={thr_best:.2f}) ---")
    print_metrics({k: v for k, v in metrics.items() if k != "per_label_f1"})

    # ---- Save artifacts ----
    model_name = rnn_type.lower()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = MODELS_DIR / f"{model_name}_per_label_f1.npz"
    pt_path = MODELS_DIR / f"{model_name}_model.pt"
    torch.save(model.state_dict(), pt_path)

    block = {
        "threshold": float(thr_best),
        "val_macro_f1_at_best_threshold": float(best_val_macro_f1),
        "best_epoch": int(best_epoch),
        "train_curve": history,
        "pos_weight_summary": {
            "min": float(pos_weight_np.min()),
            "median": float(np.median(pos_weight_np)),
            "max": float(pos_weight_np.max()),
            "clip": list(POS_WEIGHT_CLIP),
        },
        "checkpoint_path": str(pt_path),
        "metrics": _json_metrics(metrics, npz_path, model_name),
    }

    # ---- Training-curve figure ----
    plot_train_curve(history, model_name, rnn_type)
    return block


def plot_train_curve(history, model_name, rnn_type):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_macro = [h["val_macro_f1"] for h in history]
    val_micro = [h["val_micro_f1"] for h in history]

    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train loss", color="#2C3E50")
    ax1.plot(epochs, train_loss, "-o", color="#2C3E50", label="train loss")
    ax1.tick_params(axis="y", labelcolor="#2C3E50")

    ax2 = ax1.twinx()
    ax2.set_ylabel("F1 on val", color="#2E86AB")
    ax2.plot(epochs, val_macro, "-s", color="#2E86AB", label="val macro-F1")
    ax2.plot(epochs, val_micro, "--s", color="#2E86AB", alpha=0.6,
             label="val micro-F1")
    ax2.tick_params(axis="y", labelcolor="#2E86AB")

    ax1.set_title(f"{rnn_type.upper()} train curve")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", frameon=False)
    fig.tight_layout()
    out = FIG_DIR / f"1{'1' if model_name == 'lstm' else '2'}_{model_name}_train_curve.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"  saved {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    if not torch.cuda.is_available():
        print("WARNING: CUDA is not available. Training on CPU will be slow "
              "(likely 1-2 hours per model). Group B should use the GCP T4 VM.")

    print("Loading data ...")
    train_texts, train_labels, mlb = load_data(
        "train", cache_dir=LOCAL_CACHE_DIR
    )
    val_texts, val_labels, _ = load_data("val", cache_dir=LOCAL_CACHE_DIR)
    test_texts, test_labels, _ = load_data("test", cache_dir=LOCAL_CACHE_DIR)
    print(f"Train: {len(train_texts)}, Val: {len(val_texts)}, "
          f"Test: {len(test_texts)}, Labels: {len(mlb.classes_)}")

    if not train_texts:
        raise ValueError("Empty train split — run 01_split_data.py first.")

    freq = get_label_frequency_vector(train_labels)
    n_train = len(train_texts)

    # max_len sanity check against word-count p95 from EDA
    word_counts = np.array([len(t.split()) for t in train_texts])
    p95 = int(np.percentile(word_counts, 95))
    print(f"Train word-count p95 = {p95}. "
          f"MAX_LEN={MAX_LEN} "
          f"({'truncates ' + str(int((word_counts > MAX_LEN).mean() * 100)) + '% of train' if p95 > MAX_LEN else 'covers 95% of train'})")

    vocab = build_vocab(train_texts)
    print(f"Vocab size: {len(vocab)}")

    provenance = build_provenance(mlb)

    results = {
        "provenance": provenance,
        "data": {
            "train_records": len(train_texts),
            "val_records": len(val_texts),
            "test_records": len(test_texts),
            "num_labels": len(mlb.classes_),
            "train_word_count_p95": p95,
        },
        "models": {},
    }

    results["models"]["lstm"] = train_rnn(
        "lstm", train_texts, train_labels,
        val_texts, val_labels, test_texts, test_labels,
        vocab, mlb, freq, n_train, provenance,
    )
    results["models"]["gru"] = train_rnn(
        "gru", train_texts, train_labels,
        
        val_texts, val_labels, test_texts, test_labels,
        vocab, mlb, freq, n_train, provenance,
    )

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = METRICS_DIR / "rnn_metrics.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"\nAll done. Metrics saved to {out_path}")


if __name__ == "__main__":
    main()