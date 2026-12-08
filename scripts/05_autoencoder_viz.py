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
