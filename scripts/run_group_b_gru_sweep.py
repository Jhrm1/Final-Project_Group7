"""Run Issue #8's three BiGRU variants and select by validation Macro-F1."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys


PROJECT_DIR = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = PROJECT_DIR / "scripts" / "03_rnn_lstm_gru.py"
VARIANTS = (
    ("gru-hidden-256", "hidden_dim", 256),
    ("gru-layers-2", "num_layers", 2),
    ("gru-dropout-05", "dropout", 0.5),
)
SHARED_SETTINGS = (
    "script_sha256", "utils_sha256", "rnn_sha256", "split_sha256", "label_list_sha256", "classes_sha256",
    "script_sha256", "utils_sha256", "split_sha256", "label_list_sha256",
    "num_labels_mlb", "python", "numpy", "torch", "sklearn", "cuda_version",
    "device_name", "embed_dim", "max_len", "batch_size", "grad_accum_steps",
    "learning_rate", "weight_decay", "early_stopping_patience",
    "pos_weight_clip", "threshold_grid",
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_result(run_dir):
    payload = json.loads((run_dir / "rnn_metrics.json").read_text(encoding="utf-8"))
    result = payload["models"]["gru"]
    if not (run_dir / "gru_model.pt").is_file():
        raise FileNotFoundError(f"Missing checkpoint: {run_dir / 'gru_model.pt'}")
    if not math.isfinite(result["val_macro_f1_at_best_threshold"]):
        raise ValueError(f"Invalid validation Macro-F1 in {run_dir}")
    return payload["provenance"], result


def verify_baseline(provenance, config):
    expected_config = {
        "model": "gru", "hidden_dim": 128, "num_layers": 1, "dropout": 0.3,
        "seed": 42, "epochs": 25, "smoke_batches": None,
    }
    if config != expected_config:
        raise ValueError("Expected the completed matched BiGRU baseline from Issue #7")

    cache = Path(os.environ.get("ASTROCONCEPTS_CACHE", PROJECT_DIR / "data" / "data_cache"))
    current = {
        "script_sha256": sha256(TRAIN_SCRIPT),
        "utils_sha256": sha256(PROJECT_DIR / "src" / "astroconcepts" / "utils.py"),
        "rnn_sha256": sha256(PROJECT_DIR / "src" / "astroconcepts" / "rnn.py"),
        "label_list_sha256": sha256(cache / "label_list.json"),
        "split_sha256": {part: sha256(cache / f"{part}.jsonl") for part in ("train", "val", "test")},
    }
    for key, value in current.items():
        if provenance[key] != value:
            raise ValueError(f"Baseline and current training inputs differ: {key}")


def run_variant(run_dir, config, allow_cpu=False):
    command = [
        sys.executable, "-u", str(TRAIN_SCRIPT), "train", "--model", "gru",
        "--output-dir", str(run_dir),
    ]
    if not allow_cpu:
        command.append("--require-cuda")
def run_variant(run_dir, config):
    command = [
        sys.executable, "-u", str(TRAIN_SCRIPT), "train", "--model", "gru",
        "--require-cuda", "--output-dir", str(run_dir),
    ]
    for setting in ("hidden_dim", "num_layers", "dropout", "seed", "epochs"):
        command.extend(("--" + setting.replace("_", "-"), str(config[setting])))

    print(f"\nStarting {run_dir.name}: {config}", flush=True)
    with run_dir.with_suffix(".log").open("x", encoding="utf-8") as log:
        with subprocess.Popen(
            command, cwd=PROJECT_DIR, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
        ) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)
    return read_result(run_dir)


def selection_row(name, run_dir, result):
    return {
        "name": name,
        "config": result["config"],
        "val_macro_f1": result["val_macro_f1_at_best_threshold"],
        "best_epoch": result["best_epoch"],
        "threshold": result["threshold"],
        "checkpoint": str(run_dir / "gru_model.pt"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-cpu", action="store_true",
                        help="Explicitly allow CPU training; CUDA remains the default requirement")
    args = parser.parse_args()
    baseline_dir = args.baseline_dir.resolve()
    output_dir = args.output_dir.resolve()
    baseline_provenance, baseline = read_result(baseline_dir)
    base_config = baseline["config"]
    verify_baseline(baseline_provenance, base_config)
    if not args.allow_cpu and not baseline_provenance["cuda_available"]:
        raise ValueError("The default Group B protocol requires a CUDA baseline; use --allow-cpu only deliberately.")
    output_dir.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    results = [selection_row("gru-baseline", baseline_dir, baseline)]
    for name, setting, value in VARIANTS:
        config = dict(base_config, **{setting: value})
        run_dir = output_dir / name
        provenance, result = run_variant(run_dir, config, allow_cpu=args.allow_cpu)
        provenance, result = run_variant(run_dir, config)
        if result["config"] != config:
            raise ValueError(f"Unexpected run configuration for {name}")
        for key in SHARED_SETTINGS:
            if provenance[key] != baseline_provenance[key]:
                raise ValueError(f"Baseline and {name} differ on {key}")
        results.append(selection_row(name, run_dir, result))
        print(f"Completed {name}: validation Macro-F1 {results[-1]['val_macro_f1']:.6f}", flush=True)

    selected = max(results, key=lambda row: row["val_macro_f1"])
    report = {"selection_metric": "val_macro_f1", "selected": selected, "runs": results,
              "test_used_for_selection": False,
              "split_sha256": baseline_provenance["split_sha256"],
              "prediction_rule": baseline_provenance["prediction_rule"]}
    report = {"selection_metric": "val_macro_f1", "selected": selected, "runs": results}
    summary = output_dir / "validation_selection.json"
    summary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Selected {selected['name']} at {selected['val_macro_f1']:.6f}. Saved {summary}", flush=True)


if __name__ == "__main__":
    main()
