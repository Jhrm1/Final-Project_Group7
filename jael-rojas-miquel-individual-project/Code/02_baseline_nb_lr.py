"""
02_baseline_nb_lr.py
Owner: Group A
Purpose: TF-IDF + Naive Bayes / Logistic Regression baseline.
Run: python 02_baseline_nb_lr.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from astroconcepts.utils import (
    load_data, evaluate_model, get_label_frequency_vector, print_metrics,
)

NB_GRID = np.logspace(-8, -0.1, 40)
LR_GRID = np.arange(0.05, 0.95, 0.05)
NB_ALPHAS = [0.001, 0.01, 0.1]


def _canonicalize_sparse(matrix):
    matrix.sum_duplicates()
    matrix.sort_indices()
    return matrix


def _json_metrics(metrics):
    return {
        k: v.tolist() if isinstance(v, np.ndarray) else v
        for k, v in metrics.items()
    }


def tune_threshold(y_true, y_score, grid=LR_GRID):
    """Pick the global threshold with the best macro-F1 on val."""
    best_t, best_f1 = grid[0], -1.0
    for t in grid:
        f1 = f1_score(y_true, (y_score >= t).astype(int),
                      average="macro", zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), float(f1)
    return best_t, best_f1


def top1_fallback(y_score, y_pred):
    """Ensure every abstract gets at least its top-scoring label."""
    y_pred = y_pred.copy()
    empty = y_pred.sum(axis=1) == 0
    y_pred[empty, y_score[empty].argmax(axis=1)] = 1
    return y_pred


def select_nb_alpha(data):
    tr_x, tr_y, va_x, va_y = data[:4]
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=50000,
                          stop_words="english")
    Xtr, Xva = vec.fit_transform(tr_x), vec.transform(va_x)
    best_a, best_f1 = None, -1.0
    for a in NB_ALPHAS:
        clf = OneVsRestClassifier(MultinomialNB(alpha=a), n_jobs=1).fit(Xtr, tr_y)
        _, f1 = tune_threshold(va_y, clf.predict_proba(Xva), NB_GRID)
        print(f"NB alpha={a}: val macro-F1 {f1:.4f}")
        if f1 > best_f1:
            best_a, best_f1 = a, f1
    return best_a


def run_model(name, pipe, data, freq, grid):
    tr_x, tr_y, va_x, va_y, te_x, te_y = data
    print(f"\n=== {name} ===")
    pipe.fit(tr_x, tr_y)

    va_score = pipe.predict_proba(va_x)
    thr, va_f1 = tune_threshold(va_y, va_score, grid)
    print(f"Best val threshold: {thr:.2e} (val macro-F1 {va_f1:.4f})")

    te_score = pipe.predict_proba(te_x)
    te_pred = top1_fallback(te_score, (te_score >= thr).astype(int))
    metrics = evaluate_model(te_y, te_score, y_pred=te_pred,
                             threshold=thr, label_freq=freq)

    # Macro-F1 restricted to labels that actually occur in test
    present = te_y.sum(axis=0) > 0
    metrics["macro_f1_present_labels"] = float(
        f1_score(te_y[:, present], te_pred[:, present],
                 average="macro", zero_division=0)
    )
    print_metrics(metrics)
    return {"threshold": thr, "val_macro_f1": va_f1,
            "metrics": _json_metrics(metrics)}


def main():
    print("Loading data ...")
    tr_x, tr_y, mlb = load_data("train")
    va_x, va_y, _ = load_data("val")
    te_x, te_y, _ = load_data("test")
    print(f"Train: {len(tr_x)}, Val: {len(va_x)}, Test: {len(te_x)}, "
          f"Labels: {len(mlb.classes_)}")

    freq = get_label_frequency_vector(tr_y)
    data = (tr_x, tr_y, va_x, va_y, te_x, te_y)

    def tfidf():
        return TfidfVectorizer(ngram_range=(1, 2), max_features=50000,
                               stop_words="english")

    best_alpha = select_nb_alpha(data)
    nb_pipe = Pipeline([
        ("tfidf", tfidf()),
        ("canonicalize", FunctionTransformer(_canonicalize_sparse)),
        ("clf", OneVsRestClassifier(MultinomialNB(alpha=best_alpha), n_jobs=1)),
    ])
    lr_pipe = Pipeline([
        ("tfidf", tfidf()),
        ("canonicalize", FunctionTransformer(_canonicalize_sparse)),
        ("clf", OneVsRestClassifier(
            # Sparse TF-IDF has more features than training records.
            LogisticRegression(solver="liblinear", dual=True, C=1.0,
                               class_weight="balanced"),
            n_jobs=-1)),
    ])

    report = {
        "data": {
            "train_records": len(tr_x),
            "val_records": len(va_x),
            "test_records": len(te_x),
            "num_labels": len(mlb.classes_),
        },
        "models": {
            "naive_bayes": run_model("Naive Bayes", nb_pipe, data, freq, NB_GRID),
            "logistic_regression": run_model(
                "Logistic Regression", lr_pipe, data, freq, LR_GRID
            ),
        },
    }

    output_path = (
        Path(__file__).resolve().parents[1]
        / "reports" / "metrics" / "baseline_metrics.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"\nBaseline finished. Metrics saved to {output_path}")


if __name__ == "__main__":
    main()