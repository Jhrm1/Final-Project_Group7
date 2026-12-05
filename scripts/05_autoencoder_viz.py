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