"""Reusable, held-out text projection and reconstruction diagnostics.

The reconstruction target is a row-normalized SVD representation of TF-IDF.
Its reconstruction error does not explain a classifier's concept predictions.
Only load joblib/torch artifacts that you trust: this module is not an artifact
sandbox. The command-line experiment is in ``scripts/05_autoencoder_viz.py``.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import inspect
import json
from pathlib import Path
import random
from typing import Any, Sequence

import joblib
import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class AEConfig:
    tfidf_features: int = 10_000
    svd_components: int = 300
    main_latent_dim: int = 32
    hidden_dims: tuple[int, ...] = (1024, 256)
    batch_size: int = 64
    epochs: int = 60
    patience: int = 6
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    validation_fraction: float = 0.10
    seed: int = 42

    def validate(self) -> None:
        positive = (
            "tfidf_features", "svd_components", "main_latent_dim",
            "batch_size", "epochs", "patience",
        )
        for name in positive:
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.tfidf_features < 2 or self.svd_components < 2:
            raise ValueError("At least two TF-IDF features and SVD components are required")
        if self.main_latent_dim < 3:
            raise ValueError("main_latent_dim must be at least three, distinct from the direct 2D view")
        if not self.hidden_dims or any(h < 1 for h in self.hidden_dims):
            raise ValueError("hidden_dims must contain positive layer widths")
        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be between zero and one")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay nonnegative")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but torch.cuda.is_available() is false")
    if requested not in ("cpu", "cuda"):
        raise ValueError("device must be auto, cpu, or cuda")
    return torch.device(requested)


def train_validation_indices(n: int, fraction: float, seed: int):
    """Reserve reconstruction validation before fitting any learned features."""
    if n < 4:
        raise ValueError("At least four training documents are needed")
    if not 0 < fraction < 1:
        raise ValueError("validation fraction must be between zero and one")
    n_val = min(n - 2, max(1, int(round(fraction * n))))
    permutation = np.random.default_rng(seed).permutation(n)
    return np.sort(permutation[n_val:]), np.sort(permutation[:n_val])


def fit_preprocessor(texts: Sequence[str], config: AEConfig):
    """Fit on the optimization partition only, never validation/test text.

    The actual SVD width is bounded by the number of training rows and terms,
    making deliberately tiny smoke runs work without changing full defaults.
    """
    config.validate()
    if len(texts) < 2:
        raise ValueError("Preprocessing requires at least two training documents")
    vectorizer = TfidfVectorizer(
        max_features=config.tfidf_features, stop_words="english",
    )
    sparse = vectorizer.fit_transform(texts)
    if sparse.shape[1] < 2:
        raise ValueError("Training text must contain at least two non-stop-word terms")
    actual_components = min(config.svd_components, sparse.shape[1], sparse.shape[0])
    svd = TruncatedSVD(n_components=actual_components, random_state=config.seed)
    reduced = svd.fit_transform(sparse)
    normalizer = Normalizer(norm="l2", copy=True).fit(reduced)
    pipeline = Pipeline([
        ("tfidf", vectorizer), ("svd", svd), ("normalize", normalizer),
    ])
    return pipeline, {
        "requested_svd_components": config.svd_components,
        "actual_svd_components": int(svd.components_.shape[0]),
        "actual_tfidf_features": int(sparse.shape[1]),
        "svd_explained_variance": float(svd.explained_variance_ratio_.sum()),
        "fit_documents": len(texts),
        "fit_scope": "autoencoder_optimization_partition_only",
        "normalization": "row L2; SVD components are not whitened",
    }


class AutoEncoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int,
                 hidden_dims: Sequence[int] = (1024, 256)):
        super().__init__()
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        encoder: list[nn.Module] = []
        previous = self.input_dim
        for width in self.hidden_dims:
            encoder.extend([nn.Linear(previous, width), nn.ReLU()])
            previous = width
        encoder.append(nn.Linear(previous, self.latent_dim))
        self.encoder = nn.Sequential(*encoder)
        decoder: list[nn.Module] = []
        previous = self.latent_dim
        for width in reversed(self.hidden_dims):
            decoder.extend([nn.Linear(previous, width), nn.ReLU()])
            previous = width
        decoder.append(nn.Linear(previous, self.input_dim))
        self.decoder = nn.Sequential(*decoder)

    def forward(self, x):
        latent = self.encoder(x)
        return self.decoder(latent), latent


def train_autoencoder(X: np.ndarray, latent_dim: int, config: AEConfig,
                      training_indices: np.ndarray, validation_indices: np.ndarray,
                      device: torch.device, tag: str = "ae"):
    config.validate()
    set_seed(config.seed)
    X = np.asarray(X, dtype=np.float32)
    train_idx = np.asarray(training_indices, dtype=int)
    val_idx = np.asarray(validation_indices, dtype=int)
    if len(train_idx) < 1 or len(val_idx) < 1:
        raise ValueError("Both optimization and validation partitions must be nonempty")
    if np.intersect1d(train_idx, val_idx).size:
        raise ValueError("Optimization and reconstruction validation indices overlap")
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X[train_idx])),
        batch_size=config.batch_size, shuffle=True, generator=generator,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X[val_idx])),
        batch_size=config.batch_size * 2, shuffle=False,
    )
    model = AutoEncoder(X.shape[1], latent_dim, config.hidden_dims).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay,
    )
    criterion = nn.MSELoss()
    history = []
    best_loss, best_epoch, stale_epochs = float("inf"), 0, 0
    best_state = None
    for epoch in range(1, config.epochs + 1):
        model.train()
        loss_sum, sample_count = 0.0, 0
        for (batch,) in train_loader:
            batch = batch.to(device)
            reconstructed, _ = model(batch)
            loss = criterion(reconstructed, batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(batch)
            sample_count += len(batch)
        train_loss = loss_sum / sample_count
        model.eval()
        loss_sum, sample_count = 0.0, 0
        with torch.inference_mode():
            for (batch,) in val_loader:
                batch = batch.to(device)
                reconstructed, _ = model(batch)
                loss_sum += float(criterion(reconstructed, batch).item()) * len(batch)
                sample_count += len(batch)
        val_loss = loss_sum / sample_count
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if epoch == 1 or epoch % 5 == 0 or epoch == config.epochs:
            print(f"  [{tag}] epoch {epoch:02d} | train {train_loss:.6f} | val {val_loss:.6f}")
        if val_loss < best_loss - 1e-6:
            best_loss, best_epoch, stale_epochs = val_loss, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                print(f"  [{tag}] stopped at epoch {epoch}; best epoch {best_epoch}")
                break
    if best_state is None:
        raise RuntimeError("Autoencoder training produced no finite validation checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    return model, history, float(best_loss), int(best_epoch)


def reconstruct_arrays(model: AutoEncoder, X: np.ndarray,
                       batch_size: int = 256):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2 or X.shape[1] != model.input_dim:
        raise ValueError("Input feature matrix does not match the saved autoencoder")
    if not len(X):
        return X.copy(), np.empty((0, model.latent_dim), dtype=np.float32)
    device = next(model.parameters()).device
    reconstructed, latents = [], []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(X), batch_size):
            recon, latent = model(torch.from_numpy(X[start:start + batch_size]).to(device))
            reconstructed.append(recon.cpu().numpy())
            latents.append(latent.cpu().numpy())
    return np.vstack(reconstructed), np.vstack(latents)


def fit_projection(Z_train: np.ndarray, Z_test: np.ndarray, method: str = "auto",
                   seed: int = 42):
    """Fit a reusable projector on train only and transform held-out vectors.

    UMAP supports transform; if unavailable, auto mode uses train-fitted PCA.
    There is deliberately no joint train/test t-SNE fit.
    """
    if method not in ("auto", "umap", "pca"):
        raise ValueError("projection must be auto, umap, or pca")
    fallback_reason = None
    projector = None
    if method in ("auto", "umap"):
        try:
            import umap
            if len(Z_train) < 4:
                raise ValueError("UMAP needs at least four training vectors in this workflow")
            umap_options = {
                "n_components": 2, "n_neighbors": min(15, len(Z_train) - 1),
                "min_dist": 0.1, "random_state": seed, "transform_seed": seed,
                "init": "random", "n_jobs": 1,
            }
            if "compatibility_layout" in inspect.signature(umap.UMAP).parameters:
                umap_options["compatibility_layout"] = True
            projector = umap.UMAP(**umap_options)
            projector.fit(Z_train)
            projected_train = np.asarray(projector.embedding_)
            projected_test = projector.transform(Z_test)
            actual_method = "UMAP"
        except Exception as exc:
            if method == "umap":
                raise RuntimeError(f"Requested UMAP projection failed: {exc}") from exc
            fallback_reason = f"{type(exc).__name__}: {exc}"
            projector = None
    if projector is None:
        projector = PCA(n_components=2, random_state=seed).fit(Z_train)
        projected_train = projector.transform(Z_train)
        projected_test = projector.transform(Z_test)
        actual_method = "PCA"
    return projector, np.asarray(projected_train), np.asarray(projected_test), {
        "method": actual_method,
        "requested_method": method,
        "fit_scope": "official_training_split_only",
        "heldout_transform": True,
        "fallback_reason": fallback_reason,
    }


def dominant_label_mapping(training_labels: np.ndarray, class_names: Sequence[str],
                           top_k: int = 15) -> dict[str, Any]:
    names = [str(name) for name in class_names]
    labels = np.asarray(training_labels)
    if labels.ndim != 2 or labels.shape[1] != len(names):
        raise ValueError("Training labels and class names have different dimensions")
    frequency = labels.sum(axis=0).astype(int)
    dominant = []
    for row in labels:
        indices = np.flatnonzero(row)
        dominant.append(int(indices[np.argmax(frequency[indices])]) if len(indices) else -1)
    counts = Counter(i for i in dominant if i >= 0)
    top_indices = [int(i) for i, _ in counts.most_common(top_k)]
    return {
        "class_names": names,
        "training_frequency": frequency.tolist(),
        "top_indices": top_indices,
        "top_names": [names[i] for i in top_indices],
        "rule": "highest training-frequency concept among each paper's true labels",
        "other_category": "other",
    }


def dominant_display_labels(labels: np.ndarray, mapping: dict[str, Any]) -> np.ndarray:
    labels = np.asarray(labels)
    names = mapping["class_names"]
    frequency = np.asarray(mapping["training_frequency"])
    if labels.ndim != 2 or labels.shape[1] != len(names):
        raise ValueError("Label matrix and stored class mapping have different dimensions")
    top_indices = set(mapping["top_indices"])
    display = []
    for row in labels:
        indices = np.flatnonzero(row)
        dominant = int(indices[np.argmax(frequency[indices])]) if len(indices) else -1
        display.append(names[dominant] if dominant in top_indices else "other")
    return np.asarray(display, dtype=str)


def scatter_latent(Z_2d, display_labels, top_labels, title, out_path,
                   point_size: float = 3, alpha: float = 0.45):
    """Plot every point; reject numeric categories instead of silently dropping them."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    coordinates = np.asarray(Z_2d)
    display = np.asarray(display_labels, dtype=str)
    categories = list(top_labels)
    if any(not isinstance(label, str) for label in categories):
        raise TypeError("top_labels must be concept-name strings, not integer label indices")
    categories = list(dict.fromkeys(categories))
    if coordinates.shape != (len(display), 2):
        raise ValueError("Coordinates must have exactly two columns and one row per label")
    unknown = set(display.tolist()) - set(categories) - {"other"}
    if unknown:
        raise ValueError(f"Display categories would be omitted from the plot: {sorted(unknown)}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    palette = plt.get_cmap("tab20")
    colors = {name: palette(i % 20) for i, name in enumerate(categories + ["other"])}
    colors["other"] = "#64748b"
    if len(display) < 300:
        point_size, alpha = max(point_size, 20), max(alpha, 0.8)
    fig, ax = plt.subplots(figsize=(9, 7))
    counts = {}
    for name in ["other"] + [name for name in categories if name != "other"]:
        mask = display == name
        count = int(mask.sum())
        counts[name] = count
        if count:
            ax.scatter(
                coordinates[mask, 0], coordinates[mask, 1], s=point_size,
                alpha=alpha * 0.65 if name == "other" else alpha,
                c=[colors[name]], label=name, linewidths=0, rasterized=True,
            )
    if sum(counts.values()) != len(display):
        plt.close(fig)
        raise RuntimeError("Not all documents were included in the scatter plot")
    ax.set(title=title, xlabel="Dimension 1", ylabel="Dimension 2")
    if len(display):
        ax.legend(markerscale=2 if len(display) < 300 else 4, fontsize=8,
                  frameon=False, ncol=1 if sum(v > 0 for v in counts.values()) <= 8 else 2,
                  loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return counts


class AutoencoderBundle:
    """Complete feature/model/projector bundle for new text.

    ``score_samples(texts)`` returns main-autoencoder reconstruction MSE, a
    scalar target suitable for a *regression* explainer. It is neither a class
    probability nor a measure of scientific correctness or document quality.
    """

    def __init__(self, preprocessor, direct_model: AutoEncoder,
                 main_model: AutoEncoder, projector, metadata: dict[str, Any]):
        self.preprocessor = preprocessor
        self.direct_model = direct_model
        self.main_model = main_model
        self.projector = projector
        self.metadata = dict(metadata)
        self.metadata.setdefault("input_dim", direct_model.input_dim)
        self.metadata.setdefault("direct_latent_dim", direct_model.latent_dim)
        self.metadata.setdefault("main_latent_dim", main_model.latent_dim)

    @property
    def config(self) -> dict[str, Any]:
        """Saved metadata, including actual main_latent_dim and run scope."""
        return self.metadata

    def transform_svd(self, texts: Sequence[str]) -> np.ndarray:
        """Transform text using saved TF-IDF/SVD/L2 only, with no neural/projector call."""
        texts = list(texts)
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("Every document must be a string")
        if not texts:
            return np.empty((0, self.direct_model.input_dim), dtype=np.float32)
        return np.asarray(self.preprocessor.transform(texts), dtype=np.float32)

    def transform_texts(self, texts: Sequence[str]) -> dict[str, np.ndarray]:
        X = self.transform_svd(texts)
        direct_recon, direct_latent = reconstruct_arrays(self.direct_model, X)
        main_recon, main_latent = reconstruct_arrays(self.main_model, X)
        projection = self.projector.transform(main_latent) if len(X) else np.empty((0, 2))
        direct_squared = (direct_recon - X) ** 2
        main_squared = (main_recon - X) ** 2
        result = {
            "normalized_svd": X,
            "latent_2d": direct_latent,
            "latent_main": main_latent,
            "projection_2d": np.asarray(projection),
            "reconstruction_2d": direct_recon,
            "reconstruction_main": main_recon,
            "squared_feature_error_2d": direct_squared,
            "squared_feature_error_main": main_squared,
            "reconstruction_mse_2d": direct_squared.mean(axis=1),
            "reconstruction_mse_main": main_squared.mean(axis=1),
        }
        # Descriptive aliases make full-default 32D integrations straightforward.
        result[f"latent_{self.main_model.latent_dim}d"] = main_latent
        result[f"reconstruction_mse_{self.main_model.latent_dim}d"] = result["reconstruction_mse_main"]
        return result

    def score_samples(self, texts: Sequence[str], latent_dim: int | None = None) -> np.ndarray:
        """Return normalized-SVD reconstruction MSE per document (lower fits better)."""
        if latent_dim is None or latent_dim == self.main_model.latent_dim:
            model = self.main_model
        elif latent_dim == self.direct_model.latent_dim:
            model = self.direct_model
        else:
            raise ValueError(f"Saved latent sizes are 2 and {self.main_model.latent_dim}")
        X = self.transform_svd(texts)
        if not len(X):
            return np.empty(0, dtype=np.float32)
        reconstruction, _ = reconstruct_arrays(model, X)
        return ((reconstruction - X) ** 2).mean(axis=1)

    def save(self, artifact_dir: str | Path) -> Path:
        artifact_dir = Path(artifact_dir)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.preprocessor, artifact_dir / "preprocess.joblib")
        joblib.dump(self.projector, artifact_dir / "projection.joblib")
        torch.save(self.direct_model.state_dict(), artifact_dir / "model_direct.pt")
        torch.save(self.main_model.state_dict(), artifact_dir / "model_main.pt")
        metadata = dict(self.metadata)
        metadata.update({
            "artifact_schema_version": 1,
            "input_dim": self.direct_model.input_dim,
            "direct_latent_dim": self.direct_model.latent_dim,
            "main_latent_dim": self.main_model.latent_dim,
            "hidden_dims": list(self.direct_model.hidden_dims),
            "target": "mean squared reconstruction error in row-L2-normalized SVD space",
            "files": {
                "preprocessor": "preprocess.joblib", "projection": "projection.joblib",
                "direct_model": "model_direct.pt", "main_model": "model_main.pt",
                "label_mapping": "label_mapping.json",
            },
        })
        with (artifact_dir / "config.json").open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2, allow_nan=False)
            handle.write("\n")
        with (artifact_dir / "label_mapping.json").open("w", encoding="utf-8") as handle:
            json.dump(metadata.get("label_mapping", {}), handle, indent=2, allow_nan=False)
            handle.write("\n")
        self.metadata = metadata
        return artifact_dir

    @classmethod
    def load(cls, artifact_dir: str | Path, device: str = "cpu"):
        artifact_dir = Path(artifact_dir)
        with (artifact_dir / "config.json").open(encoding="utf-8") as handle:
            metadata = json.load(handle)
        if metadata.get("artifact_schema_version") != 1:
            raise ValueError("Unsupported autoencoder artifact schema")
        target_device = resolve_device(device)
        direct = AutoEncoder(metadata["input_dim"], metadata["direct_latent_dim"], metadata["hidden_dims"])
        main = AutoEncoder(metadata["input_dim"], metadata["main_latent_dim"], metadata["hidden_dims"])
        direct.load_state_dict(torch.load(artifact_dir / "model_direct.pt", map_location="cpu", weights_only=True))
        main.load_state_dict(torch.load(artifact_dir / "model_main.pt", map_location="cpu", weights_only=True))
        direct.to(target_device).eval()
        main.to(target_device).eval()
        return cls(
            joblib.load(artifact_dir / "preprocess.joblib"), direct, main,
            joblib.load(artifact_dir / "projection.joblib"), metadata,
        )
