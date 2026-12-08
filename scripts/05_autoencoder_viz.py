"""Train reusable TF-IDF/SVD autoencoders and inspect held-out reconstructions.

Full defaults preserve 300 SVD dimensions, 2D and 32D autoencoders, a 60-epoch
ceiling and original figure names. --smoke performs genuine tiny training in
reports/smoke_autoencoder and is explicitly not a benchmark.

Examples:
    python scripts/05_autoencoder_viz.py --smoke
    python scripts/05_autoencoder_viz.py
    python scripts/05_autoencoder_viz.py --load-bundle reports/models/autoencoder --text "We study galaxy evolution."
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer
import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))
from astroconcepts.autoencoder import (
    AEConfig, AutoencoderBundle, dominant_display_labels, dominant_label_mapping,
    fit_preprocessor, fit_projection, reconstruct_arrays, resolve_device,
    scatter_latent, set_seed, train_autoencoder, train_validation_indices,
)
from astroconcepts.utils import LOCAL_CACHE_DIR, load_data


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", type=Path, default=Path(LOCAL_CACHE_DIR))
    parser.add_argument("--output-dir", type=Path, help="Output root containing figures/, metrics/, models/")
    parser.add_argument("--smoke", action="store_true", help="Tiny real training; not a performance benchmark")
    parser.add_argument("--max-train", type=int, help="Deterministic random training-document limit")
    parser.add_argument("--max-test", type=int, help="Deterministic random held-out test-document limit")
    parser.add_argument("--tfidf-features", type=int)
    parser.add_argument("--svd-components", type=int)
    parser.add_argument("--latent-dim", type=int, help="Main latent width; direct view always uses 2")
    parser.add_argument("--hidden-dims", type=int, nargs="+")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--projection", choices=("auto", "umap", "pca"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--top-labels", type=int, default=15)
    parser.add_argument("--load-bundle", type=Path, help="Inference only: saved models/autoencoder directory")
    parser.add_argument("--text", action="append", default=[], help="Inference document; may be repeated")
    parser.add_argument("--text-file", type=Path, help="UTF-8 inference file: one document per nonempty line")
    args = parser.parse_args(argv)
    for name in ("max_train", "max_test", "threads", "top_labels"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if (args.text or args.text_file) and not args.load_bundle:
        parser.error("--text and --text-file require --load-bundle")
    if args.load_bundle and not (args.text or args.text_file):
        parser.error("--load-bundle requires --text or --text-file")
    if args.smoke and args.load_bundle:
        parser.error("--smoke trains a small model; do not combine with --load-bundle")
    return args


def build_config(args):
    values = {
        "tfidf_features": 512 if args.smoke else 10_000,
        "svd_components": 24 if args.smoke else 300,
        "main_latent_dim": 8 if args.smoke else 32,
        "hidden_dims": (32, 16) if args.smoke else (1024, 256),
        "epochs": 2 if args.smoke else 60,
        "patience": 2 if args.smoke else 6,
        "batch_size": 16 if args.smoke else 64,
    }
    for name in values:
        value = getattr(args, "latent_dim" if name == "main_latent_dim" else name)
        if value is not None:
            values[name] = tuple(value) if name == "hidden_dims" else value
    config = AEConfig(**values, learning_rate=args.learning_rate,
                      weight_decay=args.weight_decay,
                      validation_fraction=args.validation_fraction, seed=args.seed)
    config.validate()
    return config


def selected_indices(n, limit, seed):
    if limit is None or limit >= n:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, size=limit, replace=False))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_DIR,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def package_versions():
    result = {}
    for name in ("numpy", "scikit-learn", "torch", "matplotlib", "joblib", "umap-learn"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def plot_recon_curve(histories, out_path, run_label):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for name, history in histories.items():
        epochs = [row["epoch"] for row in history]
        ax.plot(epochs, [row["train_loss"] for row in history], label=f"{name} train")
        ax.plot(epochs, [row["val_loss"] for row in history], "--", label=f"{name} validation")
    ax.set(xlabel="Epoch", ylabel="Normalized-SVD reconstruction MSE", yscale="log",
           title=f"Autoencoder reconstruction loss\n{run_label}")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def reconstruction_summary(X, reconstructed):
    error = ((np.asarray(reconstructed) - X) ** 2).mean(axis=1)
    return {"mean_mse": float(error.mean()), "median_mse": float(np.median(error)),
            "p95_mse": float(np.quantile(error, 0.95)), "n_documents": len(error)}


def export_reconstruction_diagnostics(models_dir, metrics_dir, arrays,
                                      source_rows, training_indices, validation_indices):
    """Export component/document errors, without claiming classifier explanation."""
    partition = {int(i): "optimization" for i in training_indices}
    partition.update({int(i): "reconstruction_validation" for i in validation_indices})
    scores_path = metrics_dir / "autoencoder_reconstruction_scores.csv"
    with scores_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "selected_row", "source_row", "partition", "mse_direct_2d", "mse_main"])
        for split in ("train", "test"):
            values = arrays[split]
            direct_error = (values["reconstruction_2d"] - values["normalized_svd"]) ** 2
            main_error = (values["reconstruction_main"] - values["normalized_svd"]) ** 2
            for i, (direct, main) in enumerate(zip(direct_error.mean(axis=1), main_error.mean(axis=1))):
                writer.writerow([split, i, int(source_rows[split][i]),
                                 partition[i] if split == "train" else "heldout_test",
                                 float(direct), float(main)])
            np.savez_compressed(models_dir / f"ae_reconstruction_{split}.npz",
                                normalized_svd=values["normalized_svd"],
                                reconstruction_2d=values["reconstruction_2d"],
                                reconstruction_main=values["reconstruction_main"],
                                squared_svd_feature_error_2d=direct_error,
                                squared_svd_feature_error_main=main_error,
                                source_row=source_rows[split])
    features_path = metrics_dir / "autoencoder_reconstruction_feature_error.csv"
    with features_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "normalized_svd_component", "mean_squared_error_direct_2d", "mean_squared_error_main"])
        for split in ("train", "test"):
            values = arrays[split]
            direct = ((values["reconstruction_2d"] - values["normalized_svd"]) ** 2).mean(axis=0)
            main = ((values["reconstruction_main"] - values["normalized_svd"]) ** 2).mean(axis=0)
            for i, (left, right) in enumerate(zip(direct, main)):
                writer.writerow([split, i, float(left), float(right)])
    return scores_path, features_path


def transform_new_text(args):
    texts = list(args.text)
    if args.text_file:
        texts.extend(line.strip() for line in args.text_file.read_text(encoding="utf-8").splitlines() if line.strip())
    if not texts:
        raise ValueError("No inference documents were supplied")
    destination = args.output_dir or PROJECT_DIR / "reports" / "autoencoder_inference"
    destination.mkdir(parents=True, exist_ok=True)
    bundle = AutoencoderBundle.load(args.load_bundle, device=args.device)
    result = bundle.transform_texts(texts)
    output = destination / "new_text_projection.jsonl"
    with output.open("w", encoding="utf-8") as handle:
        for i, text in enumerate(texts):
            record = {"text": text, "latent_2d": result["latent_2d"][i].tolist(),
                      "latent_main": result["latent_main"][i].tolist(),
                      "projection_2d": result["projection_2d"][i].tolist(),
                      "reconstruction_mse_2d": float(result["reconstruction_mse_2d"][i]),
                      "reconstruction_mse_main": float(result["reconstruction_mse_main"][i]),
                      "main_latent_dim": bundle.config["main_latent_dim"],
                      "target_meaning": bundle.config["target"],
                      "source_run_scope": bundle.config.get("run_scope")}
            handle.write(json.dumps(record, allow_nan=False) + "\n")
    print(f"Transformed {len(texts)} new documents without refitting: {output}")


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    if args.load_bundle:
        transform_new_text(args)
        return
    config = build_config(args)
    set_seed(config.seed)
    device = resolve_device(args.device)
    output_dir = args.output_dir or PROJECT_DIR / "reports" / ("smoke_autoencoder" if args.smoke else "")
    figures_dir, metrics_dir, models_dir = [output_dir / name for name in ("figures", "metrics", "models")]
    for directory in (figures_dir, metrics_dir, models_dir):
        directory.mkdir(parents=True, exist_ok=True)
    max_train = args.max_train if args.max_train is not None else (64 if args.smoke else None)
    max_test = args.max_test if args.max_test is not None else (24 if args.smoke else None)
    print("Loading cached text; existing classifier metrics are not AE results ...")
    all_train_texts, all_train_labels, _ = load_data("train", cache_dir=str(args.cache_dir), return_mlb=False)
    all_test_texts, all_test_labels, _ = load_data("test", cache_dir=str(args.cache_dir), return_mlb=False)
    if len(all_train_texts) < 4 or not all_test_texts:
        raise ValueError("Need at least four training documents and one held-out test document")
    source_rows = {"train": selected_indices(len(all_train_texts), max_train, config.seed),
                   "test": selected_indices(len(all_test_texts), max_test, config.seed + 1)}
    train_texts = [all_train_texts[i] for i in source_rows["train"]]
    test_texts = [all_test_texts[i] for i in source_rows["test"]]
    class_names = sorted({label for labels in all_train_labels for label in labels})
    mlb = MultiLabelBinarizer(classes=class_names).fit([class_names])
    known = set(class_names)
    train_labels = mlb.transform([all_train_labels[i] for i in source_rows["train"]])
    selected_test_labels = [all_test_labels[i] for i in source_rows["test"]]
    test_labels = mlb.transform([[label for label in labels if label in known] for labels in selected_test_labels])
    unseen_test_labels = sorted({label for labels in selected_test_labels for label in labels if label not in known})
    limited = len(train_texts) < len(all_train_texts) or len(test_texts) < len(all_test_texts)
    scope = "smoke_test_not_benchmark" if args.smoke else ("limited_data_experiment" if limited else "full_data_experiment")
    run_label = scope.replace("_", " ")
    print(f"Run scope: {scope}; train {len(train_texts)}, test {len(test_texts)}, device {device}")

    training_indices, validation_indices = train_validation_indices(len(train_texts), config.validation_fraction, config.seed)
    preprocessor, feature_metadata = fit_preprocessor([train_texts[i] for i in training_indices], config)
    X_train = np.asarray(preprocessor.transform(train_texts), dtype=np.float32)
    X_test = np.asarray(preprocessor.transform(test_texts), dtype=np.float32)
    print(f"Features: {feature_metadata['actual_tfidf_features']} TF-IDF terms -> {X_train.shape[1]} SVD dimensions")
    direct, direct_history, direct_val, direct_best = train_autoencoder(
        X_train, 2, config, training_indices, validation_indices, device, "ae_2d")
    main_model, main_history, main_val, main_best = train_autoencoder(
        X_train, config.main_latent_dim, config, training_indices, validation_indices, device,
        f"ae_{config.main_latent_dim}d")
    arrays = {}
    for split, features in (("train", X_train), ("test", X_test)):
        direct_recon, direct_latent = reconstruct_arrays(direct, features)
        main_recon, main_latent = reconstruct_arrays(main_model, features)
        arrays[split] = {"normalized_svd": features, "reconstruction_2d": direct_recon,
                         "reconstruction_main": main_recon, "latent_2d": direct_latent,
                         "latent_main": main_latent}
    method = args.projection or ("pca" if args.smoke else "auto")
    projector, train_projection, test_projection, projection_metadata = fit_projection(
        arrays["train"]["latent_main"], arrays["test"]["latent_main"], method, config.seed)
    mapping = dominant_label_mapping(train_labels, class_names, args.top_labels)
    display_test = dominant_display_labels(test_labels, mapping)
    direct_counts = scatter_latent(arrays["test"]["latent_2d"], display_test, mapping["top_names"],
                                  f"AE direct 2D latent space: held-out test\n{run_label}; colors use true dominant labels",
                                  figures_dir / "14a_ae_latent_2d.png")
    # Preserve historical filename; title and metadata state actual dimensions/method.
    main_counts = scatter_latent(test_projection, display_test, mapping["top_names"],
                                f"AE {config.main_latent_dim}D -> {projection_metadata['method']} 2D: held-out test\n{run_label}; projector fitted on train only",
                                figures_dir / "14b_ae_latent_32d_umap.png")
    plot_recon_curve({"2D": direct_history, f"{config.main_latent_dim}D": main_history},
                     figures_dir / "14c_ae_recon_curve.png", run_label)
    provenance = {"script": "05_autoencoder_viz.py", "git_sha": git_sha(),
                  "run_at_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
                  "packages": package_versions(), "device": str(device),
                  "cuda_available": bool(torch.cuda.is_available()), "run_scope": scope,
                  "classification_benchmark": False, "training_parameters": asdict(config),
                  "threads": args.threads, "train_file_sha256": sha256(args.cache_dir / "train.jsonl"),
                  "test_file_sha256": sha256(args.cache_dir / "test.jsonl"),
                  "script_sha256": sha256(Path(__file__)),
                  "module_sha256": sha256(PROJECT_DIR / "src" / "astroconcepts" / "autoencoder.py"),
                  "preprocessing": feature_metadata, "projection": projection_metadata,
                  "partition_policy": "reserve reconstruction validation before TF-IDF/SVD fitting; never fit test"}
    bundle = AutoencoderBundle(preprocessor, direct, main_model, projector,
                               {"run_scope": scope, "provenance": provenance, "label_mapping": mapping,
                                "projection": projection_metadata, "preprocessing": feature_metadata,
                                "training_parameters": asdict(config),
                                "limitations": ["Reconstruction error explains the AE objective, not a concept classifier.",
                                                "2D separation is descriptive, not a classification score.",
                                                "Coloring summarizes one true label per multi-label paper."]})
    bundle_dir = bundle.save(models_dir / "autoencoder")
    np.savez_compressed(bundle_dir / "partition_indices.npz", optimization=training_indices,
                        reconstruction_validation=validation_indices,
                        train_source_row=source_rows["train"], test_source_row=source_rows["test"])
    np.save(bundle_dir / "projection_train_2d.npy", train_projection)
    np.save(bundle_dir / "projection_test_2d.npy", test_projection)
    torch.save(direct.state_dict(), models_dir / "ae_model_2d.pt")
    torch.save(main_model.state_dict(), models_dir / f"ae_model_{config.main_latent_dim}d.pt")
    for split in ("train", "test"):
        np.save(models_dir / f"ae_latent_{split}_2d.npy", arrays[split]["latent_2d"])
        np.save(models_dir / f"ae_latent_{split}_{config.main_latent_dim}d.npy", arrays[split]["latent_main"])
    scores_path, features_path = export_reconstruction_diagnostics(
        models_dir, metrics_dir, arrays, source_rows, training_indices, validation_indices)
    model_metrics = {}
    for name, key, history, best, val, width in (
        ("ae_2d", "reconstruction_2d", direct_history, direct_best, direct_val, 2),
        ("ae_32d_umap", "reconstruction_main", main_history, main_best, main_val, config.main_latent_dim)):
        model_metrics[name] = {"latent_dim": width, "best_epoch": best, "best_val_mse": val,
                               "history": history,
                               "heldout_test": reconstruction_summary(X_test, arrays["test"][key]),
                               "reconstruction_validation": reconstruction_summary(X_train[validation_indices], arrays["train"][key][validation_indices])}
        if name != "ae_2d":
            model_metrics[name].update({"projection_method": projection_metadata["method"],
                                        "legacy_key_note": "Historical key; read latent_dim/projection_method for actual configuration"})
    manifest = {path.name: {"sha256": sha256(path), "bytes": path.stat().st_size}
                for path in sorted(bundle_dir.iterdir()) if path.is_file() and path.name != "manifest.json"}
    write_json(bundle_dir / "manifest.json", {"artifact_schema_version": 1, "run_scope": scope,
                                              "files": manifest, "manifest_self_hash_omitted": True})
    metrics = {"provenance": provenance,
               "data": {"train_records": len(train_texts), "test_records": len(test_texts),
                        "available_train_records": len(all_train_texts), "available_test_records": len(all_test_texts),
                        "optimization_records": len(training_indices), "reconstruction_validation_records": len(validation_indices),
                        "num_labels": len(class_names), "unseen_test_labels": unseen_test_labels},
               "models": model_metrics, "dominant_label_top_k": mapping["top_names"],
               "plot_counts": {"14a": direct_counts, "14b": main_counts},
               "figures": {"14a": "figures/14a_ae_latent_2d.png", "14b": "figures/14b_ae_latent_32d_umap.png",
                           "14c": "figures/14c_ae_recon_curve.png"},
               "artifacts": {"reusable_bundle": "models/autoencoder",
                             "reconstruction_scores": str(scores_path.relative_to(output_dir)),
                             "normalized_svd_component_errors": str(features_path.relative_to(output_dir))},
               "interpretation": "Reconstruction error measures representation compression; it is not classifier F1, a concept-prediction explanation, scientific correctness, or document quality."}
    write_json(metrics_dir / "autoencoder_metrics.json", metrics)
    print(f"Saved {scope} outputs to {output_dir}")
    print(f"Reusable features, weights, mappings and projector: {bundle_dir}")


if __name__ == "__main__":
    main()
"""
05_autoencoder_viz.py
Owner: Group D
Purpose: Text autoencoder on TF-IDF+SVD, 2D latent-space visualisation of
         UAT-concept separability, colored by dominant label.
Run:
    pip install umap-learn   # optional; t-SNE fallback used if absent
    python 05_autoencoder_viz.py
"""
from __future__ import annotations

import hashlib
import json
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))
from astroconcepts.utils import (
    LOCAL_CACHE_DIR,
    load_data,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
REPORTS_DIR = PROJECT_DIR / "reports"
FIG_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"
MODELS_DIR = REPORTS_DIR / "models"

N_TFIDF_FEATURES = 10_000
N_SVD_COMPONENTS = 300
N_SVD_FEATURES_WARN_BELOW = 0.05    # warn if explained variance < 5%

LATENT_DIM_MAIN = 32                # headline AE (then UMAP to 2D)
LATENT_DIM_FAITHFUL = 2             # proposal-faithful AE
HIDDEN_DIMS = (1024, 256)           # encoder path: input -> 1024 -> 256 -> latent

BATCH_SIZE = 64
EPOCHS_MAX = 60
PATIENCE = 6
LR = 1e-3
WEIGHT_DECAY = 0.0
VAL_FRAC = 0.10
SEED = 42

TOP_K_DOMINANT_LABELS = 15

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


def _data_loader_generator():
    g = torch.Generator()
    g.manual_seed(SEED)
    return g


# ---------------------------------------------------------------------------
# Autoencoder
# ---------------------------------------------------------------------------
class AutoEncoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int,
                 hidden_dims=(512, 128)):
        super().__init__()
        enc_layers = []
        prev = input_dim
        for h in hidden_dims:
            enc_layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        enc_layers.append(nn.Linear(prev, latent_dim))
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            dec_layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        dec_layers.append(nn.Linear(prev, input_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


def train_autoencoder(X_train: np.ndarray, latent_dim: int, tag: str):
    """
    Split X_train into train/val internally, train with early stopping,
    return (model, history, best_val_loss, latent_train_full).
    """
    set_seed(SEED)
    n = X_train.shape[0]
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n)
    n_val = max(1, int(round(VAL_FRAC * n)))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    X_tr = torch.tensor(X_train[tr_idx], dtype=torch.float32)
    X_va = torch.tensor(X_train[val_idx], dtype=torch.float32)

    tr_loader = DataLoader(
        TensorDataset(X_tr), batch_size=BATCH_SIZE, shuffle=True,
        generator=_data_loader_generator(),
    )
    va_loader = DataLoader(
        TensorDataset(X_va), batch_size=BATCH_SIZE * 2, shuffle=False,
    )

    model = AutoEncoder(X_train.shape[1], latent_dim, HIDDEN_DIMS).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR,
                                 weight_decay=WEIGHT_DECAY)
    criterion = nn.MSELoss()

    history = []
    best_val = float("inf")
    best_state = None
    best_epoch = 0
    epochs_no_improve = 0

    for epoch in range(1, EPOCHS_MAX + 1):
        model.train()
        tr_loss = 0.0
        for (batch,) in tr_loader:
            batch = batch.to(DEVICE)
            recon, _ = model(batch)
            loss = criterion(recon, batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tr_loss += loss.item()
        tr_loss /= max(len(tr_loader), 1)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for (batch,) in va_loader:
                batch = batch.to(DEVICE)
                recon, _ = model(batch)
                va_loss += criterion(recon, batch).item()
        va_loss /= max(len(va_loader), 1)

        history.append({"epoch": epoch, "train_loss": tr_loss,
                        "val_loss": va_loss})
        if epoch % 5 == 0 or epoch == 1:
            print(f"  [{tag}] epoch {epoch:02d} | train {tr_loss:.5f} | "
                  f"val {va_loss:.5f}")

        if va_loss < best_val - 1e-6:
            best_val = va_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"  [{tag}] early stopping at epoch {epoch} "
                      f"(best epoch {best_epoch}, val {best_val:.5f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, best_val, best_epoch


def encode(model, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        _, z = model(torch.tensor(X, dtype=torch.float32).to(DEVICE))
    return z.cpu().numpy()


# ---------------------------------------------------------------------------
# Dominant-label mapping
# ---------------------------------------------------------------------------
def compute_dominant_label_info(train_texts, train_labels, mlb):
    """
    For every label, count train positives. For every abstract, the dominant
    label is the one among its own labels with the highest train frequency.
    Return (dominant_idx per abstract, label freq vector, display labels).
    """
    freq = train_labels.sum(axis=0)
    dominant = []
    for row in train_labels:
        idxs = np.where(row == 1)[0]
        if len(idxs) == 0:
            dominant.append(-1)          # should not happen given filtering
            continue
        dominant.append(int(idxs[np.argmax(freq[idxs])]))

    dominant = np.asarray(dominant, dtype=int)
    # Order labels by global frequency, then by how often they are "dominant".
    dom_counts = Counter([d for d in dominant if d >= 0])
    ordered = [lab for lab, _ in dom_counts.most_common()]
    top = ordered[:TOP_K_DOMINANT_LABELS]
    top_set = set(top)
    display = []
    for d in dominant:
        if d in top_set:
            display.append(str(mlb.classes_[d]))
        else:
            display.append("other")
    return np.asarray(display), dominant, freq, top


# ---------------------------------------------------------------------------
# Scatter plotting
# ---------------------------------------------------------------------------
def scatter_latent(Z_2d, display_labels, top_labels, title, out_path,
                   point_size=3, alpha=0.45):
    FIG_DIR.mkdir(exist_ok=True)
    labels_seq = list(top_labels) + ["other"]
    # A deterministic, perceptually distinct palette
    cmap = plt.get_cmap("tab20")
    color_map = {lab: cmap(i % 20) for i, lab in enumerate(labels_seq)}

    fig, ax = plt.subplots(figsize=(9.0, 7.0))
    # Plot "other" first (background), then the named categories on top
    order = ["other"] + list(top_labels)
    for lab in order:
        mask = display_labels == lab
        if not mask.any():
            continue
        kwargs = dict(
            s=point_size, alpha=(alpha * 0.5 if lab == "other" else alpha),
            c=[color_map[lab]], label=lab, linewidths=0,
            rasterized=True,
        )
        ax.scatter(Z_2d[mask, 0], Z_2d[mask, 1], **kwargs)

    ax.set_title(title)
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    ax.legend(
        markerscale=4, fontsize=8, frameon=False, ncol=2,
        loc="best", bbox_to_anchor=(1.02, 1.0),
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_path}")


# ---------------------------------------------------------------------------
# Recon-loss curve
# ---------------------------------------------------------------------------
def plot_recon_curve(histories: dict, out_path):
    FIG_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for tag, hist in histories.items():
        epochs = [h["epoch"] for h in hist]
        tr = [h["train_loss"] for h in hist]
        va = [h["val_loss"] for h in hist]
        ax.plot(epochs, tr, "-", label=f"{tag} train")
        ax.plot(epochs, va, "--", label=f"{tag} val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Reconstruction MSE")
    ax.set_yscale("log")
    ax.set_title("Autoencoder reconstruction loss")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"  saved {out_path}")


# ---------------------------------------------------------------------------
# Projection helper (UMAP if available, else t-SNE)
# ---------------------------------------------------------------------------
def project_to_2d(Z: np.ndarray, seed: int):
    """Return (Z_2d, method_name)."""
    try:
        import umap  # noqa: WPS433
        reducer = umap.UMAP(n_components=2, random_state=seed,
                            n_neighbors=15, min_dist=0.1)
        Z2 = reducer.fit_transform(Z)
        return Z2, "UMAP"
    except Exception as e:
        print(f"  [info] UMAP unavailable ({e}); falling back to t-SNE.")
        Z2 = TSNE(n_components=2, random_state=seed, perplexity=30,
                  init="pca").fit_transform(Z)
        return Z2, "t-SNE"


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


def _try_umap_version():
    try:
        import umap  # noqa: WPS433
        return getattr(umap, "__version__", None)
    except Exception:
        return None


def build_provenance(svd_explained: float, svd_components: int,
                     latent_dim_main: int, latent_dim_faithful: int,
                     recon_method: str):
    return {
        "script": "05_autoencoder_viz.py",
        "owner": "Group D",
        "git_sha": _git_sha(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "torch": torch.__version__,
        "umap": _try_umap_version(),
        "cuda_available": bool(torch.cuda.is_available()),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "run_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": SEED,
        "tfidf_max_features": N_TFIDF_FEATURES,
        "svd_components": svd_components,
        "svd_explained_variance": float(svd_explained),
        "latent_dim_main": latent_dim_main,
        "latent_dim_faithful": latent_dim_faithful,
        "hidden_dims": list(HIDDEN_DIMS),
        "batch_size": BATCH_SIZE,
        "epochs_max": EPOCHS_MAX,
        "patience": PATIENCE,
        "val_frac": VAL_FRAC,
        "learning_rate": LR,
        "recon_projection_method": recon_method,
        "top_k_dominant_labels": TOP_K_DOMINANT_LABELS,
        "label_list_sha256": _sha256_of_file(
            Path(LOCAL_CACHE_DIR) / "label_list.json"
        ),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)

    print("Loading data ...")
    train_texts, train_labels, mlb = load_data(
        "train", cache_dir=LOCAL_CACHE_DIR
    )
    test_texts, test_labels, _ = load_data(
        "test", cache_dir=LOCAL_CACHE_DIR
    )
    print(f"Train: {len(train_texts)}, Test: {len(test_texts)}, "
          f"Labels: {len(mlb.classes_)}")
    if not train_texts or not test_texts:
        raise ValueError("Empty split(s) — run 01_split_data.py first.")

    # ---- TF-IDF + SVD (fit on TRAIN only; transform test) ----
    print("\nFitting TF-IDF + SVD on train ...")
    tfidf = TfidfVectorizer(max_features=N_TFIDF_FEATURES, stop_words="english")
    X_train_sparse = tfidf.fit_transform(train_texts)
    X_test_sparse = tfidf.transform(test_texts)

    svd = TruncatedSVD(n_components=N_SVD_COMPONENTS, random_state=SEED)
    X_train = svd.fit_transform(X_train_sparse).astype(np.float32)
    X_test = svd.transform(X_test_sparse).astype(np.float32)
    explained = float(svd.explained_variance_ratio_.sum())
    print(f"SVD: {N_SVD_COMPONENTS} dims, explained variance = {explained:.4f}")
    if explained < N_SVD_FEATURES_WARN_BELOW:
        print(f"  [WARN] explained variance < {N_SVD_FEATURES_WARN_BELOW:.0%}; "
              f"consider raising N_SVD_COMPONENTS.")

    # Row-wise L2 normalize so MSE is not dominated by first components.
    X_train = X_train / (np.linalg.norm(X_train, axis=1, keepdims=True) + 1e-8)
    X_test = X_test / (np.linalg.norm(X_test, axis=1, keepdims=True) + 1e-8)

    # ---- Dominant-label coloring ----
    display_train, dominant_train, freq, top_labels = compute_dominant_label_info(
        train_texts, train_labels, mlb,
    )
    # For test, map each label to the same top-k if it is among them; else "other".
    top_set = set(top_labels)
    display_test = np.asarray([
        str(mlb.classes_[d]) if d in top_set else "other"
        for d in dominant_train[:0]  # placeholder; overwritten below
    ]) if False else None

    # Compute test dominant labels using the SAME top_set
    freq_for_dom = freq
    display_test_list = []
    for row in test_labels:
        idxs = np.where(row == 1)[0]
        if len(idxs) == 0:
            display_test_list.append("other")
            continue
        d = int(idxs[np.argmax(freq_for_dom[idxs])])
        display_test_list.append(str(mlb.classes_[d]) if d in top_set else "other")
    display_test = np.asarray(display_test_list)
    print(f"Top {TOP_K_DOMINANT_LABELS} dominant labels (train): "
          f"{[str(mlb.classes_[i]) for i in top_labels]}")

    # ---- AE 1: faithful 2-D bottleneck ----
    print(f"\nTraining AE with LATENT_DIM={LATENT_DIM_FAITHFUL} ...")
    model_2d, hist_2d, val_2d, best_2d = train_autoencoder(
        X_train, LATENT_DIM_FAITHFUL, tag="ae_2d",
    )
    Z_train_2d = encode(model_2d, X_train)
    Z_test_2d = encode(model_2d, X_test)
    scatter_latent(
        Z_test_2d, display_test, top_labels,
        title=(f"AE latent space (2-D bottleneck), test split\n"
               f"colored by dominant label; AE trained on train "
               f"(best epoch {best_2d}, val MSE {val_2d:.4f})"),
        out_path=FIG_DIR / "14a_ae_latent_2d.png",
    )

    # ---- AE 2: 32-D bottleneck + UMAP ----
    print(f"\nTraining AE with LATENT_DIM={LATENT_DIM_MAIN} ...")
    model_32d, hist_32d, val_32d, best_32d = train_autoencoder(
        X_train, LATENT_DIM_MAIN, tag="ae_32d",
    )
    Z_train_32d = encode(model_32d, X_train)
    Z_test_32d = encode(model_32d, X_test)

    # Fit projection on train+test for a common frame; the visualization is
    # unsupervised either way, so this does not leak label information.
    Z_combined = np.vstack([Z_train_32d, Z_test_32d])
    Z_combined_2d, method = project_to_2d(Z_combined, SEED)
    Z_train_proj = Z_combined_2d[: len(Z_train_32d)]
    Z_test_proj = Z_combined_2d[len(Z_train_32d):]
    scatter_latent(
        Z_test_proj, display_test, top_labels,
        title=(f"AE latent space ({LATENT_DIM_MAIN}-D bottleneck -> 2-D "
               f"{method}), test split\ncolored by dominant label; "
               f"AE trained on train (best epoch {best_32d}, "
               f"val MSE {val_32d:.4f})"),
        out_path=FIG_DIR / "14b_ae_latent_32d_umap.png",
    )

    # ---- Recon-loss curve ----
    plot_recon_curve(
        {"2D": hist_2d, "32D": hist_32d},
        FIG_DIR / "14c_ae_recon_curve.png",
    )

    # ---- Artifacts ----
    torch.save(model_2d.state_dict(), MODELS_DIR / "ae_model_2d.pt")
    torch.save(model_32d.state_dict(), MODELS_DIR / "ae_model_32d.pt")
    np.save(MODELS_DIR / "ae_latent_train_2d.npy", Z_train_2d.astype(np.float32))
    np.save(MODELS_DIR / "ae_latent_test_2d.npy", Z_test_2d.astype(np.float32))
    np.save(MODELS_DIR / "ae_latent_train_32d.npy", Z_train_32d.astype(np.float32))
    np.save(MODELS_DIR / "ae_latent_test_32d.npy", Z_test_32d.astype(np.float32))
    print(f"\nSaved ae_model_*.pt and ae_latent_*.npy to {MODELS_DIR}.")

    metrics = {
        "provenance": build_provenance(
            explained, N_SVD_COMPONENTS, LATENT_DIM_MAIN,
            LATENT_DIM_FAITHFUL, method,
        ),
        "data": {
            "train_records": len(train_texts),
            "test_records": len(test_texts),
            "num_labels": len(mlb.classes_),
        },
        "models": {
            "ae_2d": {
                "latent_dim": LATENT_DIM_FAITHFUL,
                "best_epoch": int(best_2d),
                "best_val_mse": float(val_2d),
                "history": hist_2d,
            },
            "ae_32d_umap": {
                "latent_dim": LATENT_DIM_MAIN,
                "projection_method": method,
                "best_epoch": int(best_32d),
                "best_val_mse": float(val_32d),
                "history": hist_32d,
            },
        },
        "dominant_label_top_k": [str(mlb.classes_[i]) for i in top_labels],
        "figures": {
            "14a": "reports/figures/14a_ae_latent_2d.png",
            "14b": "reports/figures/14b_ae_latent_32d_umap.png",
            "14c": "reports/figures/14c_ae_recon_curve.png",
        },
    }
    out_path = METRICS_DIR / "autoencoder_metrics.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"Metrics saved to {out_path}")


if __name__ == "__main__":
    main()
