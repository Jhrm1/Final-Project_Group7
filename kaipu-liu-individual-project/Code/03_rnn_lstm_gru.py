"""Train portable Group B BiLSTM/BiGRU models and evaluate frozen checkpoints.

Recommended protocol (training never scores the test split):
    python scripts/03_rnn_lstm_gru.py train --model gru --output-dir reports/group_b/gru
    python scripts/03_rnn_lstm_gru.py evaluate --checkpoint reports/group_b/gru/gru_model.pt --output-dir reports/group_b/gru_test

The three Group B runners automate matched CUDA baselines, validation-only
architecture selection, and a separate frozen test evaluation. No-argument use
retains the original two-model workflow and report locations: both models are
selected on validation, then their frozen checkpoints are evaluated on test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import sklearn
from sklearn.metrics import f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))
from astroconcepts.rnn import RNNClassifier, TextDataset, build_vocab
from astroconcepts.rnn import load_checkpoint as _load_checkpoint
from astroconcepts.utils import (
    LOCAL_CACHE_DIR, load_data, evaluate_model, get_label_frequency_vector,
    print_metrics,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_DIR = PROJECT_DIR / "reports" / "figures"
METRICS_DIR = PROJECT_DIR / "reports" / "metrics"
MODELS_DIR = PROJECT_DIR / "reports" / "models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN, EMBED_DIM, HIDDEN_DIM, BATCH_SIZE = 256, 200, 128, 32
GRAD_ACCUM_STEPS, EPOCHS_MAX, PATIENCE = 1, 25, 3
LR, WEIGHT_DECAY, SEED = 1e-3, 0.0, 42
POS_WEIGHT_CLIP = (1.0, 100.0)
THRESHOLD_GRID = np.arange(0.05, 0.95, 0.05)
PREDICTION_RULE = "Score >= threshold, with top-1 fallback for empty predictions."


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _sha256_of_file(path):
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def split_fingerprints(cache_dir=None):
    cache = Path(cache_dir or LOCAL_CACHE_DIR)
    hashes = {part: _sha256_of_file(cache / f"{part}.jsonl")
              for part in ("train", "val", "test")}
    missing = [part for part, digest in hashes.items() if digest is None]
    if missing:
        raise FileNotFoundError(f"Missing cached split files: {', '.join(missing)} in {cache}")
    return hashes


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=PROJECT_DIR, stderr=subprocess.DEVNULL).decode().strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build_provenance(mlb, args):
    cache = Path(args.cache_dir)
    return {
        "script": "03_rnn_lstm_gru.py", "owner": "Group B", "git_sha": _git_sha(),
        "script_sha256": _sha256_of_file(__file__),
        "utils_sha256": _sha256_of_file(PROJECT_DIR / "src/astroconcepts/utils.py"),
        "rnn_sha256": _sha256_of_file(PROJECT_DIR / "src/astroconcepts/rnn.py"),
        "split_sha256": split_fingerprints(cache),
        "label_list_sha256": _sha256_of_file(cache / "label_list.json"),
        "classes_sha256": hashlib.sha256(json.dumps([str(c) for c in mlb.classes_],
                                    ensure_ascii=False, separators=(",", ":")).encode()).hexdigest(),
        "python": sys.version.split()[0], "numpy": np.__version__,
        "torch": str(torch.__version__), "sklearn": sklearn.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_name": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu",
        "run_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": args.seed, "max_len": args.max_len, "embed_dim": args.embed_dim,
        "hidden_dim": args.hidden_dim, "num_layers": args.num_layers,
        "dropout": args.dropout, "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "effective_batch_size": args.batch_size * args.grad_accum_steps,
        "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
        "epochs_max": args.epochs, "early_stopping_patience": args.patience,
        "pos_weight_clip": list(POS_WEIGHT_CLIP),
        "threshold_grid": THRESHOLD_GRID.tolist(),
        "num_labels_mlb": len(mlb.classes_), "prediction_rule": PREDICTION_RULE,
        "selection_split": "val", "test_used_for_selection": False,
        "scope": "smoke_nonbenchmark" if args.smoke_batches is not None else "validation_selected_training",
    }


def compute_pos_weight(freq, n_train):
    n_pos = np.maximum(np.asarray(freq, dtype=np.float64), 1.0)
    return np.clip(np.maximum(n_train - n_pos, 1.0) / n_pos,
                   *POS_WEIGHT_CLIP).astype(np.float32)


def top1_fallback(y_score, y_pred):
    y_pred = y_pred.copy()
    empty = y_pred.sum(axis=1) == 0
    y_pred[empty, y_score[empty].argmax(axis=1)] = 1
    return y_pred


def tune_threshold(y_true, y_score, grid=THRESHOLD_GRID):
    # Apply the same prediction rule on validation and final test evaluation.
    best_t, best_f1 = float(grid[0]), -1.0
    for threshold in grid:
        pred = top1_fallback(y_score, (y_score >= threshold).astype(np.int8))
        value = f1_score(y_true, pred, average="macro", zero_division=0)
        if value > best_f1:
            best_t, best_f1 = float(threshold), float(value)
    return best_t, best_f1


def predict_scores(model, loader, max_batches=None):
    model.eval()
    device = next(model.parameters()).device
    scores = []
    with torch.inference_mode():
        for step, (x, _) in enumerate(loader):
            if max_batches is not None and step >= max_batches:
                break
            scores.append(torch.sigmoid(model(x.to(device))).cpu().numpy())
    if not scores:
        raise ValueError("Cannot predict an empty data split")
    return np.vstack(scores)


def _json_metrics(metrics, per_label_f1_npz, model_name=None):
    out = {}
    for key, value in metrics.items():
        if key == "per_label_f1":
            arr = np.asarray(value)
            np.savez_compressed(per_label_f1_npz, per_label_f1=arr)
            counts, edges = np.histogram(arr, bins=10, range=(0.0, 1.0))
            out["per_label_f1_summary"] = {
                "n_labels": int(arr.size), "n_zero_f1": int((arr == 0).sum()),
                "n_nonzero_f1": int((arr > 0).sum()), "mean": float(arr.mean()),
                "median": float(np.median(arr)), "p90": float(np.percentile(arr, 90)),
                "p99": float(np.percentile(arr, 99)),
                "histogram": {"bin_edges": edges.tolist(), "counts": counts.tolist()},
            }
            out["per_label_f1_npz"] = Path(per_label_f1_npz).name
        elif isinstance(value, np.ndarray):
            out[key] = value.tolist()
        elif isinstance(value, np.generic):
            out[key] = value.item()
        else:
            out[key] = value
    return out


def plot_train_curve(history, model_name, figure_dir):
    epochs = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(epochs, [h["train_loss"] for h in history], "-o", color="#2C3E50", label="train loss")
    ax.set(xlabel="Epoch", ylabel="Train loss", title=f"{model_name.upper()} train curve")
    other = ax.twinx()
    other.plot(epochs, [h["val_macro_f1"] for h in history], "-s", color="#2E86AB", label="val macro-F1")
    other.plot(epochs, [h["val_micro_f1"] for h in history], "--s", color="#2E86AB", alpha=.6, label="val micro-F1")
    other.set_ylabel("Validation F1")
    handles, labels = ax.get_legend_handles_labels()
    handles2, labels2 = other.get_legend_handles_labels()
    ax.legend(handles + handles2, labels + labels2, loc="center right", frameon=False)
    fig.tight_layout()
    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    prefix = "11" if model_name == "lstm" else "12"
    fig.savefig(figure_dir / f"{prefix}_{model_name}_train_curve.png", dpi=180)
    plt.close(fig)


def train_one_model(args, artifact_dir, figure_dir=None):
    """Fit on train, select on validation, and save a complete frozen checkpoint."""
    set_seed(args.seed)
    train_texts, train_labels, mlb = load_data("train", cache_dir=args.cache_dir)
    val_texts, val_labels, val_mlb = load_data("val", cache_dir=args.cache_dir)
    if not train_texts or not val_texts or train_labels.shape[1] == 0:
        raise ValueError("Training and validation splits must be nonempty and labelled")
    if list(mlb.classes_) != list(val_mlb.classes_):
        raise ValueError("Training and validation label orders differ")
    freq = get_label_frequency_vector(train_labels)
    vocab = build_vocab(train_texts)
    settings = {
        "vocab_size": len(vocab), "embed_dim": args.embed_dim,
        "hidden_dim": args.hidden_dim, "num_labels": len(mlb.classes_),
        "rnn_type": args.model, "pad_idx": vocab["<pad>"],
        "dropout": args.dropout, "num_layers": args.num_layers,
    }
    config = {key: getattr(args, key) for key in
              ("model", "hidden_dim", "num_layers", "dropout", "seed", "epochs", "smoke_batches")}
    provenance = build_provenance(mlb, args)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(TextDataset(train_texts, train_labels, vocab, args.max_len),
                              batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(TextDataset(val_texts, val_labels, vocab, args.max_len),
                            batch_size=args.batch_size * 2, shuffle=False)
    model = RNNClassifier(**settings).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate,
                                 weight_decay=args.weight_decay)
    weights = compute_pos_weight(freq, len(train_texts))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weights, device=DEVICE))
    history, best_state = [], None
    best_f1, best_epoch, best_threshold, since_improvement = -1.0, 0, 0.5, 0
    print(f"Training {args.model.upper()} on {DEVICE}: {len(train_texts):,} train, "
          f"{len(val_texts):,} validation, {len(mlb.classes_):,} labels", flush=True)
    if args.smoke_batches is not None:
        print("SMOKE RUN: capped training/validation batches; unsuitable for final model comparison.", flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        optimizer.zero_grad(set_to_none=True)
        batch_count = min(len(train_loader), args.smoke_batches or len(train_loader))
        for step, (x, y) in enumerate(train_loader):
            if step >= batch_count:
                break
            loss = criterion(model(x.to(DEVICE)), y.to(DEVICE))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite RNN training loss")
            # Normalize the final, possibly incomplete accumulation window by
            # its actual number of batches, then flush it before validation.
            window_start = (step // args.grad_accum_steps) * args.grad_accum_steps
            window_size = min(args.grad_accum_steps, batch_count - window_start)
            (loss / window_size).backward()
            if (step + 1) % args.grad_accum_steps == 0 or step + 1 == batch_count:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
        score = predict_scores(model, val_loader, args.smoke_batches)
        truth = val_labels[:len(score)]
        threshold, macro = tune_threshold(truth, score)
        pred = top1_fallback(score, (score >= threshold).astype(np.int8))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "val_threshold": threshold, "val_macro_f1": macro,
                        "val_micro_f1": float(f1_score(truth, pred, average="micro", zero_division=0)),
                        "validation_records_evaluated": len(score)})
        print(f"Epoch {epoch:02d} | loss {history[-1]['train_loss']:.4f} | "
              f"val macro-F1 {macro:.4f} (thr {threshold:.2f})", flush=True)
        if macro > best_f1 + 1e-5:
            best_f1, best_epoch, best_threshold = macro, epoch, threshold
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            since_improvement = 0
        else:
            since_improvement += 1
            if since_improvement >= args.patience:
                break

    if best_state is None:
        raise RuntimeError("Training produced no finite validation result")
    checkpoint = {
        "schema_version": 1, "model_state_dict": best_state,
        "vocab": vocab, "classes": [str(c) for c in mlb.classes_],
        "model_settings": settings, "max_len": args.max_len,
        "threshold": best_threshold, "label_freq": [int(v) for v in freq],
        "split_sha256": provenance["split_sha256"], "config": config,
        "best_epoch": best_epoch, "val_macro_f1": best_f1,
        "prediction_rule": PREDICTION_RULE, "provenance": provenance,
        "is_smoke_run": args.smoke_batches is not None,
    }
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    path = artifact_dir / f"{args.model}_model.pt"
    temporary = path.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)
    plot_train_curve(history, args.model, figure_dir or artifact_dir)
    result = {
        "config": config, "threshold": best_threshold,
        "val_macro_f1_at_best_threshold": best_f1, "best_epoch": best_epoch,
        "train_curve": history, "checkpoint_path": path.name,
        "pos_weight_summary": {"min": float(weights.min()), "median": float(np.median(weights)),
                               "max": float(weights.max()), "clip": list(POS_WEIGHT_CLIP)},
        "test_evaluated": False, "is_smoke_run": args.smoke_batches is not None,
    }
    report = {"schema_version": 1, "provenance": provenance,
              "data": {"train_records": len(train_texts), "val_records": len(val_texts),
                       "num_labels": len(mlb.classes_),
                       "train_word_count_p95": int(np.percentile([len(t.split()) for t in train_texts], 95))},
              "models": {args.model: result}}
    return report, path


def load_checkpoint(path, device=None):
    return _load_checkpoint(path, device=DEVICE if device is None else device)


def evaluate_test(model, checkpoint, output_dir, cache_dir=None, max_batches=None, allow_smoke=False):
    """Evaluate with the stored threshold; reject changed splits or label order."""
    if checkpoint.get("is_smoke_run", False) and not allow_smoke:
        raise ValueError("Smoke checkpoints are not final results. Pass --allow-smoke for a pipeline check.")
    cache_dir = cache_dir or LOCAL_CACHE_DIR
    if checkpoint["split_sha256"] != split_fingerprints(cache_dir):
        raise ValueError("Dataset split fingerprint mismatch; use the checkpoint's frozen data splits")
    texts, labels, mlb = load_data("test", cache_dir=cache_dir)
    if checkpoint["classes"] != [str(c) for c in mlb.classes_]:
        raise ValueError("Checkpoint and test label order differ")
    if not texts:
        raise ValueError("Test split is empty")
    loader = DataLoader(TextDataset(texts, labels, checkpoint["vocab"], checkpoint["max_len"]),
                        batch_size=checkpoint.get("provenance", {}).get("batch_size", BATCH_SIZE) * 2,
                        shuffle=False)
    score = predict_scores(model, loader, max_batches)
    labels = labels[:len(score)]
    threshold = checkpoint["threshold"]
    pred = top1_fallback(score, (score >= threshold).astype(np.int8))
    metrics = evaluate_model(labels, score, y_pred=pred, threshold=threshold,
                              label_freq=np.asarray(checkpoint["label_freq"]))
    present = labels.sum(axis=0) > 0
    metrics["macro_f1_present_labels"] = (float(f1_score(labels[:, present], pred[:, present],
        average="macro", zero_division=0)) if present.any() else 0.0)
    metrics["is_smoke_evaluation"] = bool(checkpoint.get("is_smoke_run") or max_batches is not None)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    name = checkpoint["model_settings"]["rnn_type"]
    np.savez_compressed(output_dir / f"{name}_predictions_test.npz",
                         test_probs=score.astype(np.float32), test_labels=labels.astype(np.int8),
                         threshold=np.float64(threshold), classes=np.asarray(checkpoint["classes"], dtype=str))
    return _json_metrics(metrics, output_dir / f"{name}_per_label_f1.npz"), len(score)


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train and select using validation; do not evaluate test")
    train.add_argument("--model", choices=("lstm", "gru"), required=True)
    train.add_argument("--output-dir", type=Path, required=True)
    train.add_argument("--hidden-dim", type=int, default=HIDDEN_DIM)
    train.add_argument("--num-layers", type=int, default=1)
    train.add_argument("--dropout", type=float, default=0.3)
    train.add_argument("--seed", type=int, default=SEED)
    train.add_argument("--epochs", type=int, default=EPOCHS_MAX)
    train.add_argument("--embed-dim", type=int, default=EMBED_DIM)
    train.add_argument("--max-len", type=int, default=MAX_LEN)
    train.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    train.add_argument("--grad-accum-steps", type=int, default=GRAD_ACCUM_STEPS)
    train.add_argument("--learning-rate", type=float, default=LR)
    train.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    train.add_argument("--patience", type=int, default=PATIENCE)
    train.add_argument("--smoke-batches", type=int, help="Cap each training/validation epoch; marks checkpoint as smoke only")
    train.add_argument("--cache-dir", type=Path, default=Path(LOCAL_CACHE_DIR))
    train.add_argument("--require-cuda", action="store_true")
    evaluate = commands.add_parser("evaluate", help="Evaluate a frozen checkpoint and stored threshold on test")
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--output-dir", type=Path, required=True)
    evaluate.add_argument("--cache-dir", type=Path, default=Path(LOCAL_CACHE_DIR))
    evaluate.add_argument("--require-cuda", action="store_true")
    evaluate.add_argument("--allow-smoke", action="store_true")
    evaluate.add_argument("--smoke-batches", type=int, help="Cap test batches; output is labelled a smoke evaluation")
    return parser


def _validate_args(args):
    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this Group B run, but is unavailable. No CPU fallback was used.")
    if args.smoke_batches is not None and args.smoke_batches < 1:
        raise ValueError("--smoke-batches must be positive")
    if args.command == "train":
        for name in ("hidden_dim", "num_layers", "epochs", "embed_dim", "max_len", "batch_size", "patience", "grad_accum_steps"):
            if getattr(args, name) < 1:
                raise ValueError(f"--{name.replace('_', '-')} must be positive")
        if not 0 <= args.dropout < 1 or args.learning_rate <= 0 or args.weight_decay < 0:
            raise ValueError("Require dropout in [0,1), learning-rate > 0, and weight-decay >= 0")


def legacy_main():
    print("Legacy workflow: select both models on validation, then evaluate their frozen checkpoints.")
    parser = make_parser()
    reports, paths = [], []
    for name in ("lstm", "gru"):
        args = parser.parse_args(["train", "--model", name, "--output-dir", str(MODELS_DIR)])
        report, path = train_one_model(args, MODELS_DIR, FIG_DIR)
        reports.append(report)
        paths.append(path)
    combined = reports[0]
    combined["models"].update(reports[1]["models"])
    for path in paths:
        model, checkpoint = load_checkpoint(path)
        metrics, count = evaluate_test(model, checkpoint, MODELS_DIR)
        name = checkpoint["model_settings"]["rnn_type"]
        combined["models"][name].update({"metrics": metrics, "test_evaluated": True})
        combined["data"]["test_records"] = count
    write_json(METRICS_DIR / "rnn_metrics.json", combined)
    print(f"Saved {METRICS_DIR / 'rnn_metrics.json'}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        legacy_main()
        return
    parser = make_parser()
    args = parser.parse_args(argv)
    try:
        _validate_args(args)
        # A new directory prevents silent replacement of a selected/frozen run.
        args.output_dir = args.output_dir.resolve()
        args.output_dir.mkdir(parents=True, exist_ok=False)
        if args.command == "train":
            report, checkpoint = train_one_model(args, args.output_dir)
            write_json(args.output_dir / "rnn_metrics.json", report)
            print(f"Saved validation-selected checkpoint: {checkpoint}. Test has not been evaluated.")
        else:
            model, checkpoint = load_checkpoint(args.checkpoint)
            metrics, count = evaluate_test(model, checkpoint, args.output_dir,
                cache_dir=args.cache_dir, max_batches=args.smoke_batches, allow_smoke=args.allow_smoke)
            write_json(args.output_dir / "test_metrics.json", {
                "checkpoint": str(args.checkpoint.resolve()),
                "checkpoint_sha256": _sha256_of_file(args.checkpoint),
                "split_sha256": checkpoint["split_sha256"], "test_records": count,
                "threshold": checkpoint["threshold"], "metrics": metrics,
            })
            print_metrics({key: value for key, value in metrics.items()
                           if key not in {"per_label_f1_summary", "per_label_f1_npz"}})
    except (ValueError, RuntimeError, FileNotFoundError, FileExistsError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
