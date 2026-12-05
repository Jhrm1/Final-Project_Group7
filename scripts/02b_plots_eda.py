"""
02b_plots_eda.py
Owner: Group A
Purpose: Produce all EDA and baseline-comparison figures from
         baseline_metrics.json + all cached data splits.
Run: python 02b_plots_eda.py
Outputs (in reports/figures/ at the project root):
    fig1_label_distribution_loglog.png
    fig2_text_length_distribution.png
    fig3_labels_per_document.png
    fig4_frequency_bins.png
    fig5_baseline_overall_comparison.png
    fig6_baseline_frequency_stratified.png
    fig7_baseline_ranking_metrics.png
    fig8_nb_vs_lr_scatter.png
    fig9_validation_vs_test_macro_f1.png
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from collections import Counter
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))
from astroconcepts.utils import LOCAL_CACHE_DIR, load_data

SCRIPT_DIR = Path(__file__).resolve().parent
FIG_DIR = PROJECT_DIR / "reports" / "figures"
METRICS_PATH = PROJECT_DIR / "reports" / "metrics" / "baseline_metrics.json"
FIG_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

# ---------------------------------------------------------------------------
# Load artifacts
# ---------------------------------------------------------------------------
def load_metrics(path=METRICS_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_split(split):
    texts, labels, _ = load_data(
        split, cache_dir=LOCAL_CACHE_DIR, return_mlb=False
    )
    return texts, labels

# ---------------------------------------------------------------------------
# Fig 1 — Label frequency distribution (log-log)
# ---------------------------------------------------------------------------
def plot_label_distribution(label_freq):
    freq_sorted = np.sort(np.asarray(label_freq))[::-1]
    freq_sorted = freq_sorted[freq_sorted > 0]
    ranks = np.arange(1, len(freq_sorted) + 1)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(ranks, freq_sorted, "o-", markersize=3, linewidth=1, color="#1f77b4")

    # Fit power law on the tail (rank >= 10 to skip head)
    mask = ranks >= 10
    log_ranks = np.log(ranks[mask])
    log_freq = np.log(freq_sorted[mask])
    centered_ranks = log_ranks - np.mean(log_ranks)
    slope = np.sum(centered_ranks * (log_freq - np.mean(log_freq))) / np.sum(
        centered_ranks ** 2
    )
    intercept = np.mean(log_freq) - slope * np.mean(log_ranks)
    alpha = -slope
    fit_line = np.exp(intercept) * ranks ** slope
    ax.loglog(ranks, fit_line, "--", color="gray",
              label=f"power-law fit α≈{alpha:.2f}")

    ax.set_xlabel("Label rank (1 = most frequent)")
    ax.set_ylabel("Number of papers")
    ax.set_title(f"UAT label frequencies in full corpus (n={len(freq_sorted)} observed concepts)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig1_label_distribution_loglog.png")
    plt.close(fig)
    print(f"Saved fig1 (α≈{alpha:.2f})")

# ---------------------------------------------------------------------------
# Fig 2 — Text length distribution
# ---------------------------------------------------------------------------
def plot_text_lengths(train_texts, test_texts):
    train_lens = [len(t.split()) for t in train_texts]
    test_lens = [len(t.split()) for t in test_texts]

    fig, ax = plt.subplots(figsize=(7, 5))
    max_length = max(train_lens + test_lens)
    bins = np.linspace(0, max_length, 50)
    ax.hist(train_lens, bins=bins, alpha=0.6, label=f"train (n={len(train_lens)})",
            color="#1f77b4", density=True)
    ax.hist(test_lens, bins=bins, alpha=0.5, label=f"test (n={len(test_lens)})",
            color="#ff7f0e", density=True)
    ax.axvline(np.mean(train_lens), color="#1f77b4", linestyle="--",
               label=f"train mean={np.mean(train_lens):.0f}")
    ax.axvline(np.mean(test_lens), color="#ff7f0e", linestyle="--",
               label=f"test mean={np.mean(test_lens):.0f}")
    ax.set_xlabel("Words per document (title + abstract)")
    ax.set_ylabel("Density")
    ax.set_title("Text length distribution (train vs test)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig2_text_length_distribution.png")
    plt.close(fig)
    print(f"Saved fig2 (train mean={np.mean(train_lens):.0f}, test mean={np.mean(test_lens):.0f})")

# ---------------------------------------------------------------------------
# Fig 3 — Labels per document
# ---------------------------------------------------------------------------
def plot_labels_per_document(label_lists):
    counts = np.asarray([len(set(labels)) for labels in label_lists], dtype=int)
    dist = Counter(counts)
    ks = sorted(dist)
    vs = [dist[k] for k in ks]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(ks, vs, color="#2ca02c", edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Number of UAT labels per document")
    ax.set_ylabel("Number of documents")
    ax.set_title(
        f"Labels per paper (mean={counts.mean():.2f}, "
        f"median={np.median(counts):.0f})"
    )
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig3_labels_per_document.png")
    plt.close(fig)
    print(f"Saved fig3 (mean={counts.mean():.2f})")

# ---------------------------------------------------------------------------
# Fig 4 — Head/Torso/Tail bin summary (bar chart)
# ---------------------------------------------------------------------------
def plot_frequency_bins(freq):
    head = (freq > 500).sum()
    torso = ((freq >= 50) & (freq <= 500)).sum()
    tail = (freq < 50).sum()
    total = head + torso + tail

    # Also: how many of the total positive assignments fall in each bin
    assign_head = int(freq[freq > 500].sum())
    assign_torso = int(freq[(freq >= 50) & (freq <= 500)].sum())
    assign_tail = int(freq[freq < 50].sum())
    total_assign = assign_head + assign_torso + assign_tail

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    labels = ["Head\n(>500)", "Torso\n(50–500)", "Tail\n(<50)"]
    colors = ["#d62728", "#ff7f0e", "#1f77b4"]

    axes[0].bar(labels, [head, torso, tail], color=colors, edgecolor="black")
    axes[0].set_ylabel("Number of labels")
    axes[0].set_title(f"Label counts per bin (total = {total})")
    for i, v in enumerate([head, torso, tail]):
        axes[0].text(i, v, f"{v}\n({100*v/total:.1f}%)", ha="center", va="bottom", fontsize=9)

    axes[1].bar(labels, [assign_head, assign_torso, assign_tail], color=colors, edgecolor="black")
    axes[1].set_ylabel("Positive assignments (full corpus)")
    axes[1].set_title(f"Assignments per bin (total = {total_assign})")
    for i, v in enumerate([assign_head, assign_torso, assign_tail]):
        axes[1].text(i, v, f"{v}\n({100*v/total_assign:.1f}%)", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig4_frequency_bins.png")
    plt.close(fig)
    print(f"Saved fig4 (head={head}, torso={torso}, tail={tail})")

# ---------------------------------------------------------------------------
# Fig 5 — Baseline overall comparison (grouped bar)
# ---------------------------------------------------------------------------
def plot_baseline_overall(metrics):
    nb = metrics["models"]["naive_bayes"]["metrics"]
    lr = metrics["models"]["logistic_regression"]["metrics"]

    keys = ["micro_precision", "micro_recall", "micro_f1",
            "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
    nb_vals = [nb[k] for k in keys]
    lr_vals = [lr[k] for k in keys]

    x = np.arange(len(keys))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - w/2, nb_vals, w, label="Naive Bayes", color="#d62728", edgecolor="black")
    b2 = ax.bar(x + w/2, lr_vals, w, label="Logistic Regression", color="#1f77b4", edgecolor="black")

    ax.set_xticks(x)
    ax.set_xticklabels([k.replace("_", "\n") for k in keys], fontsize=9)
    ax.set_ylabel("Score")
    ax.set_title("Baseline overall metrics (test set)")
    ax.legend()
    ax.set_ylim(0, 1.05)

    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:.3f}", xy=(b.get_x() + b.get_width()/2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7, rotation=90)

    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig5_baseline_overall_comparison.png")
    plt.close(fig)
    print("Saved fig5")

# ---------------------------------------------------------------------------
# Fig 6 — Baseline frequency-stratified F1 (the key figure for the report)
# ---------------------------------------------------------------------------
def plot_baseline_frequency_stratified(metrics):
    nb = metrics["models"]["naive_bayes"]["metrics"]["frequency_bins"]
    lr = metrics["models"]["logistic_regression"]["metrics"]["frequency_bins"]

    bins = ["Head (>500)", "Torso (50\u2013500)", "Tail (<50)"]
    nb_f1 = [nb[b]["mean_label_f1"] for b in bins]
    lr_f1 = [lr[b]["mean_label_f1"] for b in bins]
    nb_micro = [nb[b]["micro_f1"] for b in bins]
    lr_micro = [lr[b]["micro_f1"] for b in bins]
    n_labels = [nb[b]["n_labels"] for b in bins]

    x = np.arange(len(bins))
    w = 0.2
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - 1.5*w, nb_f1, w, label="NB  mean per-label F1", color="#d62728", edgecolor="black", alpha=0.9)
    ax.bar(x - 0.5*w, nb_micro, w, label="NB  micro-F1", color="#d62728", edgecolor="black", alpha=0.5, hatch="//")
    ax.bar(x + 0.5*w, lr_f1, w, label="LR  mean per-label F1", color="#1f77b4", edgecolor="black", alpha=0.9)
    ax.bar(x + 1.5*w, lr_micro, w, label="LR  micro-F1", color="#1f77b4", edgecolor="black", alpha=0.5, hatch="//")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n(n={n})" for b, n in zip(bins, n_labels)], fontsize=9)
    ax.set_ylabel("F1 score")
    ax.set_title("Baseline performance by label-frequency bin")
    ax.legend(fontsize=8, ncol=2)
    ax.set_ylim(0, 0.65)

    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig6_baseline_frequency_stratified.png")
    plt.close(fig)
    print("Saved fig6")

# ---------------------------------------------------------------------------
# Fig 7 — Ranking metrics P@k / R@k
# ---------------------------------------------------------------------------
def plot_baseline_ranking(metrics):
    nb = metrics["models"]["naive_bayes"]["metrics"]
    lr = metrics["models"]["logistic_regression"]["metrics"]

    ks = [1, 3, 5]
    nb_p = [nb[f"precision@{k}"] for k in ks]
    nb_r = [nb[f"recall@{k}"] for k in ks]
    lr_p = [lr[f"precision@{k}"] for k in ks]
    lr_r = [lr[f"recall@{k}"] for k in ks]

    x = np.arange(len(ks))
    w = 0.2
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - 1.5*w, nb_p, w, label="NB  P@k", color="#d62728", edgecolor="black", alpha=0.9)
    ax.bar(x - 0.5*w, nb_r, w, label="NB  R@k", color="#d62728", edgecolor="black", alpha=0.5, hatch="//")
    ax.bar(x + 0.5*w, lr_p, w, label="LR  P@k", color="#1f77b4", edgecolor="black", alpha=0.9)
    ax.bar(x + 1.5*w, lr_r, w, label="LR  R@k", color="#1f77b4", edgecolor="black", alpha=0.5, hatch="//")

    ax.set_xticks(x)
    ax.set_xticklabels([f"k={k}" for k in ks])
    ax.set_ylabel("Score")
    ax.set_title("Baseline ranking metrics (P@k / R@k)")
    ax.legend(fontsize=8, ncol=2)
    ax.set_ylim(0, 0.75)

    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig7_baseline_ranking_metrics.png")
    plt.close(fig)
    print("Saved fig7")

# ---------------------------------------------------------------------------
# Fig 8 — NB vs LR per-label F1 scatter (diagnostic)
# ---------------------------------------------------------------------------
def plot_nb_vs_lr_scatter(metrics):
    nb_f1 = np.array(metrics["models"]["naive_bayes"]["metrics"]["per_label_f1"])
    lr_f1 = np.array(metrics["models"]["logistic_regression"]["metrics"]["per_label_f1"])

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(nb_f1, lr_f1, s=8, alpha=0.5, color="#2ca02c", edgecolor="none")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="y = x")
    ax.set_xlabel("Naive Bayes per-label F1")
    ax.set_ylabel("Logistic Regression per-label F1")
    ax.set_title("Per-label F1: LR vs NB\n(every point above the line = LR wins)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend()

    wins = int((lr_f1 > nb_f1).sum())
    ties = int((lr_f1 == nb_f1).sum())
    total = len(lr_f1)
    ax.text(0.05, 0.95,
            f"LR > NB on {wins}/{total} labels ({100*wins/total:.1f}%)\n"
            f"Ties: {ties}",
            transform=ax.transAxes, verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig8_nb_vs_lr_scatter.png")
    plt.close(fig)
    print(f"Saved fig8 (LR wins on {wins}/{total} labels)")


# ---------------------------------------------------------------------------
# Fig 9 — Validation vs test macro-F1
# ---------------------------------------------------------------------------
def plot_validation_vs_test_macro_f1(metrics):
    models = [
        ("Naive Bayes", metrics["models"]["naive_bayes"]),
        ("Logistic Regression", metrics["models"]["logistic_regression"]),
    ]
    validation_f1 = [result["val_macro_f1"] for _, result in models]
    test_f1 = [result["metrics"]["macro_f1"] for _, result in models]
    thresholds = [result["threshold"] for _, result in models]

    x = np.arange(len(models))
    width = 0.34
    fig, ax = plt.subplots(figsize=(7, 5))
    val_bars = ax.bar(
        x - width / 2, validation_f1, width,
        label="Validation macro-F1", color="#ff7f0e", edgecolor="black"
    )
    test_bars = ax.bar(
        x + width / 2, test_f1, width,
        label="Test macro-F1", color="#1f77b4", edgecolor="black"
    )

    ax.set_xticks(x)
    ax.set_xticklabels([
        f"{name}\n(threshold={threshold:.2e})"
        for (name, _), threshold in zip(models, thresholds)
    ])
    ax.set_ylabel("Macro-F1")
    ax.set_title("Validation-tuned vs held-out test performance")
    ax.set_ylim(0, max(validation_f1 + test_f1) * 1.2)
    ax.legend()

    for bars in (val_bars, test_bars):
        for bar in bars:
            ax.annotate(
                f"{bar.get_height():.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=9
            )

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig9_validation_vs_test_macro_f1.png")
    plt.close(fig)
    print("Saved fig9")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("Loading metrics ...")
    metrics = load_metrics()

    print("Loading cached splits for corpus analysis ...")
    split_data = {
        split: load_split(split)
        for split in ("train", "val", "test")
    }
    split_sizes = {
        split: len(texts)
        for split, (texts, _) in split_data.items()
    }
    metric_data = metrics.get("data", {})
    size_mismatches = {
        split: (metric_data.get(f"{split}_records"), size)
        for split, size in split_sizes.items()
        if metric_data.get(f"{split}_records") != size
    }
    if size_mismatches:
        raise ValueError(
            "baseline_metrics.json and data_cache contain different split sizes "
            f"(metrics, cache): {size_mismatches}. Rerun 02_baseline_nb_lr.py."
        )

    train_texts, train_label_lists = split_data["train"]
    _, val_label_lists = split_data["val"]
    test_texts, test_label_lists = split_data["test"]
    all_label_lists = train_label_lists + val_label_lists + test_label_lists
    full_label_freq = Counter(
        label
        for labels in all_label_lists
        for label in set(labels)
    )
    full_freq = np.asarray(list(full_label_freq.values()))

    if metric_data.get("num_labels") != len(full_label_freq):
        raise ValueError(
            "baseline_metrics.json and data_cache have different label counts "
            f"({metric_data.get('num_labels')} vs {len(full_label_freq)}). "
            "Rerun 02_baseline_nb_lr.py."
        )

    print("\n--- EDA figures ---")
    plot_label_distribution(full_freq)
    plot_text_lengths(train_texts, test_texts)
    plot_labels_per_document(all_label_lists)
    plot_frequency_bins(full_freq)

    print("\n--- Baseline figures ---")
    plot_baseline_overall(metrics)
    plot_baseline_frequency_stratified(metrics)
    plot_baseline_ranking(metrics)
    plot_nb_vs_lr_scatter(metrics)
    plot_validation_vs_test_macro_f1(metrics)

    print(f"\nAll figures saved to {FIG_DIR}")

if __name__ == "__main__":
    main()