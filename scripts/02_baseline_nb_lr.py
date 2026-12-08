"""Train TF-IDF baselines, tune on validation, and save portable XAI bundles.

Default: full shared data and both models. Use --smoke --output-dir RUN_DIR
for a limited integration run whose results are not benchmark results.
"""
from __future__ import annotations
import argparse
import json
import sys
import warnings
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import f1_score

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))
from astroconcepts.baselines import make_pipeline
from astroconcepts.inference import file_sha256
from astroconcepts.utils import load_data, evaluate_model, LOCAL_CACHE_DIR

NB_GRID = np.logspace(-8, -0.1, 40)
LR_GRID = np.arange(0.05, 0.95, 0.05)
NB_ALPHAS = [0.001, 0.01, 0.1]


def top1_fallback(y_score, y_pred):
    result = np.asarray(y_pred).copy()
    empty = result.sum(axis=1) == 0
    if empty.any():
        result[empty, y_score[empty].argmax(axis=1)] = 1
    return result


def tune_threshold(y_true, y_score, grid=LR_GRID):
    """Tune the same threshold-plus-fallback rule used for final prediction."""
    best = (float(grid[0]), -1.0)
    for threshold in grid:
        predicted = top1_fallback(y_score, y_score >= threshold)
        score = float(f1_score(y_true, predicted, average="macro", zero_division=0))
        if score > best[1]:
            best = (float(threshold), score)
    return best


def json_metrics(metrics):
    return {key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in metrics.items()}


def fit_pipeline(pipe, texts, labels):
    missing = int((np.asarray(labels).sum(axis=0) == 0).sum())
    if missing:
        print(f"Training subset has {missing} unobserved labels; these remain constant-negative.")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Label .* is present in all training examples.*", category=UserWarning)
        return pipe.fit(texts, labels)


def train_baseline(name, train_texts, train_labels, val_texts, val_labels,
                   label_names, output_dir, *, max_features=50000, jobs=1,
                   metadata=None):
    """Train and persist one classifier; selection never uses test labels."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    grid = NB_GRID if name == "naive_bayes" else LR_GRID
    candidates = NB_ALPHAS if name == "naive_bayes" else [None]
    best, search = None, []
    for alpha in candidates:
        pipeline = make_pipeline(name, max_features=max_features,
                                 alpha=alpha if alpha is not None else 0.01, jobs=jobs)
        fit_pipeline(pipeline, train_texts, train_labels)
        threshold, value = tune_threshold(val_labels, pipeline.predict_proba(val_texts), grid)
        search.append({"alpha": alpha, "threshold": threshold, "val_macro_f1": value})
        print(f"{name}, alpha={alpha}: validation Macro-F1={value:.6f}, threshold={threshold:.6g}")
        if best is None or value > best["val_macro_f1"]:
            best = {"pipeline": pipeline, "threshold": threshold,
                    "val_macro_f1": value, "selected_alpha": alpha}
    meta = dict(metadata or {})
    meta.update({"training_records": len(train_texts), "validation_records": len(val_texts),
                 "max_features": max_features, "selection_metric": "val_macro_f1",
                 "selected_alpha": best["selected_alpha"],
                 "prediction_rule": "score >= threshold with top-1 fallback",
                 "score_units": "uncalibrated one-vs-rest probability"})
    artifact = output_dir / f"{name}.joblib"
    joblib.dump({"schema_version": 1, "model_name": name,
                 "pipeline": best["pipeline"], "label_names": list(label_names),
                 "threshold": best["threshold"], "metadata": meta}, artifact, compress=3)
    return best["pipeline"], {"threshold": best["threshold"],
                              "val_macro_f1": best["val_macro_f1"],
                              "selected_alpha": best["selected_alpha"],
                              "validation_search": search, "artifact": artifact.name,
                              "artifact_sha256": file_sha256(artifact)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=("naive_bayes", "logistic_regression"),
                        default=["naive_bayes", "logistic_regression"])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=Path(LOCAL_CACHE_DIR))
    parser.add_argument("--max-features", type=int, default=50000)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--val-limit", type=int)
    parser.add_argument("--test-limit", type=int)
    parser.add_argument("--skip-test", action="store_true", help="Train/select and persist without test evaluation.")
    parser.add_argument("--smoke", action="store_true", help="256 train, 64 val/test rows, 1000 TF-IDF features.")
    args = parser.parse_args(argv)
    if args.max_features < 1 or args.jobs == 0:
        parser.error("max-features must be positive and jobs must not be zero")
    for name in ("train_limit", "val_limit", "test_limit"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            parser.error(f"{name.replace('_', '-')} must be positive")
    limited = args.smoke or any(getattr(args, name) for name in ("train_limit", "val_limit", "test_limit"))
    if limited and args.output_dir is None:
        parser.error("Limited/smoke runs require --output-dir to keep benchmark artifacts separate.")
    if args.smoke:
        args.train_limit = args.train_limit or 256
        args.val_limit = args.val_limit or 64
        args.test_limit = args.test_limit or 64
        args.max_features = min(args.max_features, 1000)
    output = args.output_dir or PROJECT_DIR / "reports/models/baselines"
    output.mkdir(parents=True, exist_ok=True)
    tr_x, tr_y, mlb = load_data("train", cache_dir=str(args.cache_dir))
    va_x, va_y, _ = load_data("val", cache_dir=str(args.cache_dir))
    tr_x, tr_y = tr_x[:args.train_limit], tr_y[:args.train_limit]
    va_x, va_y = va_x[:args.val_limit], va_y[:args.val_limit]
    if not tr_x or not va_x:
        parser.error("Training and validation must both contain usable records.")
    metadata = {"scope": "smoke_or_limited_integration" if limited else "full_shared_dataset",
                "split_sha256": {split: file_sha256(args.cache_dir / f"{split}.jsonl")
                                 for split in ("train", "val", "test")},
                "label_mapping_sha256": file_sha256(args.cache_dir / "mlb_classes.json")}
    report = {"data": {"train_records": len(tr_x), "val_records": len(va_x),
                       "num_labels": len(mlb.classes_)}, "provenance": metadata,
              "models": {}}
    for name in args.models:
        pipeline, record = train_baseline(name, tr_x, tr_y, va_x, va_y,
                                          mlb.classes_, output, max_features=args.max_features,
                                          jobs=args.jobs, metadata=metadata)
        if not args.skip_test:
            te_x, te_y, _ = load_data("test", cache_dir=str(args.cache_dir))
            te_x, te_y = te_x[:args.test_limit], te_y[:args.test_limit]
            scores = pipeline.predict_proba(te_x)
            predictions = top1_fallback(scores, scores >= record["threshold"])
            metrics = evaluate_model(te_y, scores, y_pred=predictions, label_freq=tr_y.sum(axis=0))
            present = te_y.sum(axis=0) > 0
            metrics["macro_f1_present_labels"] = float(f1_score(te_y[:, present], predictions[:, present],
                                                        average="macro", zero_division=0))
            record["metrics"] = json_metrics(metrics)
            report["data"]["test_records"] = len(te_x)
            np.savez_compressed(output / f"{name}_predictions_test.npz", test_probs=scores.astype(np.float32),
                                test_labels=te_y.astype(np.int8), threshold=record["threshold"])
        report["models"][name] = record
        del pipeline
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (output / "baseline_metrics.json").write_text(encoded, encoding="utf-8")
    if args.output_dir is None and not args.skip_test:
        metrics_path = PROJECT_DIR / "reports/metrics/baseline_metrics.json"
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(encoded, encoding="utf-8")
    print(f"Saved model bundles and metrics to {output.resolve()}")


if __name__ == "__main__":
    main()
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
