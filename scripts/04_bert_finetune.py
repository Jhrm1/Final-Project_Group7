"""
04_bert_finetune.py
Owner: Group C (Hesham)

Fine-tunes astroBERT to predict UAT concepts from astronomy abstracts.
Each abstract can have several concepts, so this is multi-label
classification: the model gives every label its own yes/no probability.

What the script does:
  1. Loads the group's train / val / test split through utils.load_data.
  2. Trains astroBERT once for each learning rate in LRS (2e-5, 3e-5, 5e-5).
     For each run we keep the epoch that scored best on validation.
  3. Picks the learning rate with the best validation macro-F1, scores it on
     the test set, and saves it to reports/models/best_astrobert/ so the
     LIME/SHAP script (06) can load it.

How to run it (from the repository root):
    python scripts/04_bert_finetune.py

If the run stops halfway (for example the VM disconnects), just run the same
command again. Learning rates that already finished are skipped. To start
over from scratch, delete reports/metrics/bert_sweep_progress.json first.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score
import matplotlib
matplotlib.use("Agg")   # save plots to files without needing a screen (the GCP VM has none)
import matplotlib.pyplot as plt

# The group's shared helpers live in src/astroconcepts/utils.py, so we add src/
# to the import path. This way all models load the data and compute metrics
# in exactly the same way.
PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))
from astroconcepts.utils import (
    load_data, evaluate_model, get_label_frequency_vector, print_metrics,
)


# Settings. These are the knobs worth changing if something goes wrong.
MODEL_NAME = "adsabs/astroBERT"   # BERT pretrained on astronomy papers by NASA ADS
LRS = [2e-5, 3e-5, 5e-5]          # learning rates to try (from our proposal)
EPOCHS = 8                        # maximum epochs per learning rate
PATIENCE = 2                      # stop early after 2 epochs with no val improvement
MAX_LEN = 512                     # BERT's limit; most abstracts fit in this
BATCH_SIZE = 8                    # fits on a 16 GB T4; lower to 4 if CUDA runs out of memory
WARMUP_FRAC = 0.1                 # first 10% of steps slowly ramp the learning rate up
POS_WEIGHT_MAX = 100.0            # cap on the rare-label weight (same as 03_rnn_lstm_gru.py)
THRESHOLDS = np.arange(0.05, 0.95, 0.05)   # thresholds we try on val (same grid as 02 and 03)
SEED = 42

# Where everything gets saved. These names are what the rest of the group expects.
FIG_DIR = PROJECT_DIR / "reports" / "figures"
METRICS_DIR = PROJECT_DIR / "reports" / "metrics"
MODELS_DIR = PROJECT_DIR / "reports" / "models"
BEST_DIR = MODELS_DIR / "best_astrobert"
PROGRESS_FILE = METRICS_DIR / "bert_sweep_progress.json"   # remembers finished learning rates
TEST_PRED_FILE = MODELS_DIR / "bert_predictions_test.npz"

# Use the GPU if there is one. Mixed precision (fp16) only works on the GPU,
# and it makes training about twice as fast.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_fp16 = torch.cuda.is_available()
print("Using device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")


class CustomClassifier(nn.Module):
    """astroBERT plus one linear layer that outputs a score for every UAT label.

    We use the [CLS] token's vector as a summary of the whole abstract and
    map it to one logit per label. No sigmoid here, because BCEWithLogitsLoss
    applies it internally (that is more numerically stable).
    """
    def __init__(self, num_labels):
        super().__init__()
        self.bert = AutoModel.from_pretrained(MODEL_NAME)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_token_emb = outputs.last_hidden_state[:, 0, :]   # the [CLS] token is position 0
        logits = self.classifier(self.dropout(cls_token_emb))
        return logits


def make_loader(tokenizer, texts, labels, train):
    """Turn texts into token ids once, up front, and wrap them in a DataLoader.

    Training data is shuffled every epoch. Val and test keep their original
    order so the predictions line up with the true labels.
    """
    enc = tokenizer(texts, truncation=True, max_length=MAX_LEN,
                    padding="max_length", return_tensors="pt")
    data = TensorDataset(enc["input_ids"], enc["attention_mask"],
                         torch.tensor(labels, dtype=torch.float32))
    sampler = RandomSampler(data) if train else SequentialSampler(data)
    return DataLoader(data, sampler=sampler, batch_size=BATCH_SIZE)


def predict(model, loader):
    """Run the model without training and return probabilities (n_docs x n_labels)."""
    model.eval()
    probs = []
    with torch.no_grad():
        for input_ids, mask, _ in loader:
            with torch.autocast(device_type=device.type, enabled=use_fp16):
                logits = model(input_ids.to(device), attention_mask=mask.to(device))
            # sigmoid turns each logit into an independent 0-1 probability
            probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.vstack(probs)


def tune_threshold(y_true, y_prob):
    """Find the probability cut-off that gives the best macro-F1 on this data.

    0.5 is usually far too strict for rare labels, so we try a range of
    thresholds on the validation set and keep the best one.
    """
    scores = [f1_score(y_true, (y_prob >= t).astype(int), average="macro", zero_division=0)
              for t in THRESHOLDS]
    best = int(np.argmax(scores))
    return float(THRESHOLDS[best]), float(scores[best])


def top1_fallback(y_prob, y_pred):
    """If an abstract got no label at all, give it its single most likely label.

    Every paper has at least one concept, and 02 and 03 do the same, so the
    results stay comparable.
    """
    y_pred = y_pred.copy()
    empty = y_pred.sum(axis=1) == 0
    y_pred[empty, y_prob[empty].argmax(axis=1)] = 1
    return y_pred


def train_one_lr(lr, train_loader, val_loader, val_labels, num_labels, pos_weight):
    """Fine-tune a fresh astroBERT at one learning rate.

    After every epoch we check macro-F1 on validation and remember the best
    weights. The model returned at the end is that best epoch, not the last one.
    """
    print(f"\n===== Learning rate {lr:g} =====")
    # Same seed for every learning rate, so the only thing that changes is the LR.
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    model = CustomClassifier(num_labels).to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    # The learning rate warms up for the first 10% of steps, then decreases linearly to 0.
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer,
                                                num_warmup_steps=int(WARMUP_FRAC * total_steps),
                                                num_training_steps=total_steps)
    # pos_weight makes missing a rare label cost more, so the model doesn't
    # just learn to say "no" to everything rare.
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    # The GradScaler keeps very small fp16 gradients from rounding to zero.
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    history = []
    best = {"val_macro_f1": -1.0}
    epochs_without_improvement = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for input_ids, mask, labels in train_loader:
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, enabled=use_fp16):
                logits = model(input_ids.to(device), attention_mask=mask.to(device))
            loss = loss_fn(logits.float(), labels.to(device))
            scaler.scale(loss).backward()
            # Clip large gradients so one bad batch can't blow up the training.
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()
        train_loss = total_loss / len(train_loader)

        # Check how we're doing on validation after each epoch.
        val_prob = predict(model, val_loader)
        thr, val_f1 = tune_threshold(val_labels, val_prob)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_macro_f1": val_f1, "val_threshold": thr})
        print(f"Epoch {epoch} | train loss {train_loss:.4f} | val macro-F1 {val_f1:.4f} (thr {thr:.2f})")

        if val_f1 > best["val_macro_f1"]:
            # New best epoch: keep a copy of the weights in CPU memory.
            best = {"val_macro_f1": val_f1, "threshold": thr, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            epochs_without_improvement = 0
        else:
            # No improvement. After PATIENCE epochs like this we stop early.
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                print(f"Early stopping at epoch {epoch}")
                break

    # Go back to the best epoch's weights before returning.
    model.load_state_dict(best["state"])
    del best["state"]
    best.update({"learning_rate": lr, "history": history})
    print(f"Best epoch for LR {lr:g}: {best['epoch']} (val macro-F1 {best['val_macro_f1']:.4f})")
    return model, best


def plot_train_curve(history, lr, out_path):
    """Plot training loss and val macro-F1 per epoch on the same chart (two y-axes)."""
    epochs = [h["epoch"] for h in history]
    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
    ax1.plot(epochs, [h["train_loss"] for h in history], "-o", color="#2C3E50", label="train loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train loss")
    ax2 = ax1.twinx()
    ax2.plot(epochs, [h["val_macro_f1"] for h in history], "-s", color="#C0392B", label="val macro-F1")
    ax2.set_ylabel("Val macro-F1")
    ax1.set_title(f"astroBERT train curve (LR {lr:g})")
    fig.legend(loc="center right", frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_best_model(model, tokenizer, label_list, threshold):
def save_best_model(model, tokenizer, label_list):
    """Save everything 06_lime_shap.py needs to rebuild the model.

    The astroBERT part and the tokenizer are saved the usual Hugging Face way.
    Our own linear layer goes in classifier_head.pt, and label_list.json tells
    which output column is which UAT concept.
    """
    BEST_DIR.mkdir(parents=True, exist_ok=True)
    model.bert.save_pretrained(BEST_DIR)
    tokenizer.save_pretrained(BEST_DIR)
    torch.save({"classifier_state_dict": model.classifier.state_dict(),
                "classifier_in_features": model.classifier.in_features,
                "classifier_out_features": model.classifier.out_features},
               BEST_DIR / "classifier_head.pt")
    with open(BEST_DIR / "label_list.json", "w") as f:
        json.dump(label_list, f, indent=2)
    with open(BEST_DIR / "inference_config.json", "w", encoding="utf-8") as f:
        json.dump({"schema_version": 1, "model_name": MODEL_NAME,
                   "threshold": float(threshold), "max_length": MAX_LEN,
                   "prediction_rule": "independent sigmoid; score >= threshold; top-1 fallback",
                   "pooling": "last_hidden_state[:,0,:]",
                   "classification_head_file": "classifier_head.pt",
                   "label_names_file": "label_list.json",
                   "scope": "fine-tuned classifier selected on validation"}, f, indent=2)


def to_json(metrics):
    """Make the metrics dict saveable as JSON.

    The per-label F1 array (one number per label) is large, so it goes into
    its own .npz file and the JSON just points to it.
    """
    out = {}
    for k, v in metrics.items():
        if k == "per_label_f1":
            np.savez_compressed(MODELS_DIR / "bert_per_label_f1.npz", per_label_f1=v)
            out["per_label_f1_npz"] = str(MODELS_DIR / "bert_per_label_f1.npz")
        else:
            out[k] = v.tolist() if isinstance(v, np.ndarray) else v
    return out


def main():
    for d in (FIG_DIR, METRICS_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # Load the group's fixed split. Labels come back as a 0/1 matrix (docs x labels).
    train_texts, train_labels, mlb = load_data("train")
    val_texts, val_labels, _ = load_data("val")
    test_texts, test_labels, _ = load_data("test")
    num_labels = len(mlb.classes_)
    print(f"Train: {len(train_texts)}, Val: {len(val_texts)}, Test: {len(test_texts)}, Labels: {num_labels}")

    # Class weights: how many negatives per positive each label has, capped at 100.
    # Rare labels get a big weight, common ones a small one.
    freq = get_label_frequency_vector(train_labels)
    n_pos = np.maximum(freq, 1)
    pos_weight = np.clip((len(train_texts) - n_pos) / n_pos, 1.0, POS_WEIGHT_MAX).astype(np.float32)

    # Tokenize all three splits once with astroBERT's own tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_loader = make_loader(tokenizer, train_texts, train_labels, train=True)
    val_loader = make_loader(tokenizer, val_texts, val_labels, train=False)
    test_loader = make_loader(tokenizer, test_texts, test_labels, train=False)

    # Learning-rate sweep. Each finished LR is written to PROGRESS_FILE, so if
    # the VM stops we can rerun the script and it picks up where it left off.
    sweep = []
    if PROGRESS_FILE.exists():
        sweep = json.load(open(PROGRESS_FILE))
        print(f"Resuming: already finished learning rates {[r['learning_rate'] for r in sweep]}")
    for lr in LRS:
        if any(r["learning_rate"] == lr for r in sweep):
            continue   # this LR already finished in an earlier run
        model, run = train_one_lr(lr, train_loader, val_loader, val_labels, num_labels, pos_weight)
        plot_train_curve(run["history"], lr, FIG_DIR / f"13_astrobert_train_curve_lr{lr:g}.png")

        # If this LR beats every earlier one on validation, save it as the best
        # model and score it on test right away. We choose only by validation;
        # test is never used to pick anything.
        if all(run["val_macro_f1"] > r["val_macro_f1"] for r in sweep):
            save_best_model(model, tokenizer, list(mlb.classes_), run["threshold"])
            save_best_model(model, tokenizer, list(mlb.classes_))
            test_prob = predict(model, test_loader)
            np.savez_compressed(TEST_PRED_FILE, test_probs=test_prob.astype(np.float32),
                                test_labels=test_labels.astype(np.int8),
                                threshold=np.float32(run["threshold"]))
        sweep.append(run)
        with open(PROGRESS_FILE, "w") as f:
            json.dump(sweep, f, indent=2)
        # Free GPU memory before training the next learning rate.
        del model
        torch.cuda.empty_cache()

    best_run = max(sweep, key=lambda r: r["val_macro_f1"])
    with np.load(TEST_PRED_FILE, allow_pickle=False) as saved:
        test_prob = saved["test_probs"]
        if not np.array_equal(saved["test_labels"], test_labels):
            raise ValueError("Cached AstroBERT test labels differ from the current split. Start a new experiment with consistent artifacts.")
        if test_prob.shape != test_labels.shape:
            raise ValueError("Cached AstroBERT predictions have an incompatible shape.")
    saved_classes = json.loads((BEST_DIR / "label_list.json").read_text(encoding="utf-8"))
    if saved_classes != list(mlb.classes_):
        raise ValueError("Saved AstroBERT label order differs from the current dataset.")
    test_prob = np.load(TEST_PRED_FILE)["test_probs"]

    lr, thr = best_run["learning_rate"], best_run["threshold"]
    print(f"\nBest learning rate: {lr:g} (val macro-F1 {best_run['val_macro_f1']:.4f}, threshold {thr:.2f})")
    plot_train_curve(best_run["history"], lr, FIG_DIR / "13_astrobert_train_curve.png")

    # Final test results for the best LR, using the threshold tuned on validation.
    y_pred = top1_fallback(test_prob, (test_prob >= thr).astype(int))
    metrics = evaluate_model(test_labels, test_prob, y_pred=y_pred, threshold=thr, label_freq=freq)
    # Macro-F1 over only the labels that actually appear in test. Labels with no
    # test examples can only ever score 0, so the regular macro-F1 understates the
    # model. 02 reports this number too.
    present = test_labels.sum(axis=0) > 0
    metrics["macro_f1_present_labels"] = float(
        f1_score(test_labels[:, present], y_pred[:, present], average="macro", zero_division=0))
    print_metrics({k: v for k, v in metrics.items() if k != "per_label_f1"})

    # Write one JSON with the settings, the LR sweep and the test metrics, for the report.
    report = {
        "model_name": MODEL_NAME,
        "settings": {"learning_rates": LRS, "max_epochs": EPOCHS, "patience": PATIENCE,
                     "max_len": MAX_LEN, "batch_size": BATCH_SIZE, "fp16": use_fp16,
                     "pos_weight_max": POS_WEIGHT_MAX, "seed": SEED},
        "data": {"train_records": len(train_texts), "val_records": len(val_texts),
                 "test_records": len(test_texts), "num_labels": num_labels},
        "lr_sweep": [{k: r[k] for k in ("learning_rate", "epoch", "threshold", "val_macro_f1")}
                     for r in sweep],
        "model": {"learning_rate": lr, "threshold": thr, "best_epoch": best_run["epoch"],
                  "val_macro_f1_at_best_threshold": best_run["val_macro_f1"],
                  "train_curve": best_run["history"], "metrics": to_json(metrics)},
    }
    with open(METRICS_DIR / "bert_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Metrics saved to {METRICS_DIR / 'bert_metrics.json'}")
    print(f"Best model saved to {BEST_DIR}")


if __name__ == "__main__":
    main()
