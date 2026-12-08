"""Evaluate the frozen Group B checkpoints on the shared test split."""

import argparse
import json
from pathlib import Path
import runpy


TRAINER = Path(__file__).with_name("03_rnn_lstm_gru.py")
BASELINE_NAMES = {"lstm": "BiLSTM baseline", "gru": "BiGRU baseline"}
REFERENCE_NAMES = {
    "naive_bayes": "TF-IDF + Naive Bayes",
    "logistic_regression": "TF-IDF + Logistic Regression",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sources(baseline_root, selection_path):
    for name, display in BASELINE_NAMES.items():
        yield display, name, (baseline_root / name / f"{name}_model.pt").resolve(), None
    selection = read_json(selection_path)
    selected = selection["selected"]
    if selection["selection_metric"] != "val_macro_f1" or selected != max(
        selection["runs"], key=lambda row: row["val_macro_f1"]
    ):
        raise ValueError("The selected BiGRU must be the validation Macro-F1 winner.")
    yield "BiGRU selected on validation", "gru", Path(selected["checkpoint"]).resolve(), selected


def write_table(path, rows):
    keys = ["macro_f1", "micro_f1", "precision@1", "precision@3", "precision@5",
            "recall@1", "recall@3", "recall@5"]
    headings = ["Model", "Macro-F1", "Micro-F1", "P@1", "P@3", "P@5", "R@1",
                "R@3", "R@5", "Head F1", "Torso F1", "Tail F1"]
    lines = ["| " + " | ".join(headings) + " |",
             "| " + " | ".join(["---"] + ["---:"] * (len(headings) - 1)) + " |"]
    for name, metrics in rows.items():
        bins = metrics["frequency_bins"]
        values = [metrics[key] for key in keys]
        values.extend(bins[key].get("mean_label_f1") for key in (
            "Head (>500)", "Torso (50–500)", "Tail (<50)"
        ))
        lines.append("| " + name + " | " + " | ".join(
            f"{value:.4f}" if value is not None else "n/a" for value in values) + " |")
        values.extend(bins[key]["mean_label_f1"] for key in (
            "Head (>500)", "Torso (50–500)", "Tail (<50)"
        ))
        lines.append("| " + name + " | " + " | ".join(f"{value:.4f}" for value in values) + " |")
    lstm = rows["BiLSTM baseline"]["macro_f1"]
    gru = rows["BiGRU baseline"]["macro_f1"]
    selected = rows["BiGRU selected on validation"]["macro_f1"]
    lines.extend((
        "",
        f"- Matched architecture comparison (BiGRU minus BiLSTM): {100 * (gru - lstm):+.2f} percentage points Macro-F1.",
        f"- Validation-selected BiGRU minus matched BiGRU: {100 * (selected - gru):+.2f} percentage points Macro-F1.",
        "- Architecture search budget: one BiLSTM configuration and four BiGRU configurations "
        "(one matched baseline and three single-setting variants).",
        "- Group A rows are imported historical references, not rerun results. Counts alone do not prove identical split contents; check the evaluation plan for fingerprint availability.",
        "- Group A rows are the existing reported references for the shared test split.",
    ))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--group-a-metrics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-noncanonical-data", action="store_true",
                        help="Allow another dataset size for explicit integration tests; outputs are labelled accordingly")
    args = parser.parse_args()

    trainer = runpy.run_path(str(TRAINER))
    split_sha256 = trainer["split_fingerprints"]()
    _, test_labels, test_binarizer = trainer["load_data"]("test")
    classes = [str(label) for label in test_binarizer.classes_]
    test_count = len(test_labels)
    reference_data = read_json(args.group_a_metrics)
    if not args.allow_noncanonical_data and (test_count, len(classes)) != (3328, 1864):
        raise ValueError("Expected the shared test split with 3,328 records and 1,864 labels.")
    if reference_data["data"]["test_records"] != test_count or reference_data["data"]["num_labels"] != len(classes):
        raise ValueError("Group A's reported test and label counts differ from the shared split.")
    reference_hashes = reference_data.get("provenance", {}).get("split_sha256")
    if reference_hashes is not None and reference_hashes != split_sha256:
        raise ValueError("Group A split fingerprints differ from the evaluation split.")
    if (test_count, len(classes)) != (3328, 1864):
        raise ValueError("Expected the shared test split with 3,328 records and 1,864 labels.")
    if reference_data["data"]["test_records"] != test_count or reference_data["data"]["num_labels"] != len(classes):
        raise ValueError("Group A's reported test and label counts differ from the shared split.")
    reference = {
        label: reference_data["models"][key]["metrics"]
        for key, label in REFERENCE_NAMES.items()
    }

    frozen = {}
    checkpoints = {}
    label_freq = None
    for name, rnn_type, checkpoint_path, selection in sources(args.baseline_dir, args.selection):
        model, checkpoint = trainer["load_checkpoint"](checkpoint_path)
        if checkpoint.get("is_smoke_run", False):
            raise ValueError(f"Smoke checkpoints cannot be used for final Group B comparisons: {name}.")
        if checkpoint["split_sha256"] != split_sha256 or checkpoint["classes"] != classes:
            raise ValueError(f"Split fingerprint or label order mismatch for {name}.")
        if checkpoint["model_settings"]["rnn_type"] != rnn_type:
            raise ValueError(f"Checkpoint architecture mismatch for {name}.")

        record = read_json(checkpoint_path.parent / "rnn_metrics.json")["models"][rnn_type]
        if any(record["config"][key] != checkpoint["model_settings"][key]
               for key in ("hidden_dim", "num_layers", "dropout")):
            raise ValueError(f"Checkpoint model settings mismatch for {name}.")
        if record["threshold"] != checkpoint["threshold"]:
            raise ValueError(f"Checkpoint threshold mismatch for {name}.")
        if (record["config"], record["best_epoch"], record["val_macro_f1_at_best_threshold"]) != (
            checkpoint["config"], checkpoint["best_epoch"], checkpoint["val_macro_f1"]
        ):
            raise ValueError(f"Checkpoint and frozen validation record disagree for {name}.")
        if selection and (
            selection["threshold"], selection["best_epoch"], selection["config"],
            selection["val_macro_f1"],
        ) != (
            record["threshold"], record["best_epoch"], record["config"],
            record["val_macro_f1_at_best_threshold"],
        ):
            raise ValueError("The selected checkpoint does not match the frozen validation result.")
        if label_freq is not None and label_freq != checkpoint["label_freq"]:
            raise ValueError("Training-label frequencies differ across frozen checkpoints.")
        label_freq = checkpoint["label_freq"]

        frozen[name] = {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": trainer["_sha256_of_file"](checkpoint_path),
            "config": record["config"],
            "model_settings": checkpoint["model_settings"],
            "best_epoch": record["best_epoch"],
            "threshold": checkpoint["threshold"],
            "validation_macro_f1": record["val_macro_f1_at_best_threshold"],
        }
        checkpoints[name] = (model, checkpoint)

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    trainer["write_json"](output / "evaluation_plan.json", {
        "split_sha256": split_sha256,
        "test_records": test_count,
        "label_order": classes,
        "prediction_rule": "Score >= checkpoint threshold, with top-1 fallback for empty predictions.",
        "models": frozen,
        "group_a_metrics_sha256": trainer["_sha256_of_file"](args.group_a_metrics),
        "group_a_split_fingerprints_verified": reference_hashes is not None,
        "group_a_source": "Historical reported metrics; not rerun by this evaluation.",
        "noncanonical_data": args.allow_noncanonical_data,
    })

    evaluated = {}
    metrics_by_checkpoint = {}
    for name, (model, checkpoint) in checkpoints.items():
        checkpoint_sha = frozen[name]["checkpoint_sha256"]
        if checkpoint_sha not in metrics_by_checkpoint:
            model_dir = output / name.lower().replace(" ", "-")
            model_dir.mkdir()
            print(f"Evaluating {name} on {test_count:,} test records", flush=True)
            metrics, count = trainer["evaluate_test"](model, checkpoint, model_dir)
            if count != test_count:
                raise ValueError(f"Unexpected test row count for {name}: {count}")
            trainer["write_json"](model_dir / "test_metrics.json", {
                "frozen_run": frozen[name], "test_records": count, "metrics": metrics,
            })
            metrics_by_checkpoint[checkpoint_sha] = metrics
        evaluated[name] = metrics_by_checkpoint[checkpoint_sha]

    comparison = reference | evaluated
    trainer["write_json"](output / "test_comparison.json", comparison)
    write_table(output / "test_comparison.md", comparison)
    print((output / "test_comparison.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
