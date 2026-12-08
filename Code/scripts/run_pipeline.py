"""Run selected AstroConcepts workflows in dependency order."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import subprocess
import sys


PROJECT_DIR = Path(__file__).resolve().parents[1]
STAGE_ORDER = (
    "data",
    "baselines",
    "eda",
    "rnn",
    "bert",
    "autoencoder",
    "explanations",
)
SMOKE_UNSUPPORTED_STAGES = {"eda", "bert"}
CACHE_REQUIRED_STAGES = {"baselines", "eda", "rnn", "bert", "autoencoder"}


def normalize_stages(stages: list[str], mode: str) -> list[str]:
    if mode not in {"smoke", "full"}:
        raise ValueError("Mode must be 'smoke' or 'full'.")
    if not stages:
        raise ValueError("Select at least one stage.")
    if "all" in stages:
        if len(stages) != 1:
            raise ValueError("'all' cannot be combined with individual stages")
        selected = tuple(stage for stage in STAGE_ORDER if stage != "data")
        if mode == "smoke":
            selected = tuple(stage for stage in selected if stage not in SMOKE_UNSUPPORTED_STAGES)
    else:
        unknown = set(stages).difference(STAGE_ORDER)
        if unknown:
            raise ValueError(f"Unknown stages: {', '.join(sorted(unknown))}")
        if len(stages) != len(set(stages)):
            raise ValueError("Stages cannot be repeated")
        selected = tuple(stage for stage in STAGE_ORDER if stage in stages)

    if mode == "smoke" and {"eda", "bert"}.intersection(selected):
        raise ValueError("Smoke mode does not support EDA or AstroBERT fine-tuning.")
    return list(selected)


def build_plan(
    stages: list[str],
    mode: str,
    run_dir: Path,
    *,
    rebuild_data: bool = False,
    require_cuda: bool = False,
    python_executable: str = sys.executable,
) -> list[tuple[str, list[list[str]]]]:
    selected = normalize_stages(stages, mode)
    if ("data" in selected) != rebuild_data:
        raise ValueError("Select the data stage together with --rebuild-data.")

    plan: list[tuple[str, list[list[str]]]] = []
    scripts = PROJECT_DIR / "scripts"

    if "data" in selected:
        plan.append(("data", [[python_executable, str(scripts / "01_split_data.py")]]))

    if "baselines" in selected:
        command = [python_executable, str(scripts / "02_baseline_nb_lr.py")]
        if mode == "smoke":
            command.extend(["--smoke", "--output-dir", str(run_dir / "baselines")])
        plan.append(("baselines", [command]))

    if "eda" in selected:
        plan.append(("eda", [[python_executable, str(scripts / "02b_plots_eda.py")]]))

    if "rnn" in selected:
        commands = []
        for model in ("lstm", "gru"):
            checkpoint_dir = run_dir / "rnn" / model
            train = [
                python_executable, str(scripts / "03_rnn_lstm_gru.py"),
                "train", "--model", model, "--output-dir", str(checkpoint_dir),
            ]
            evaluate = [
                python_executable, str(scripts / "03_rnn_lstm_gru.py"),
                "evaluate", "--checkpoint", str(checkpoint_dir / f"{model}_model.pt"),
                "--output-dir", str(run_dir / "rnn" / f"{model}-test"),
            ]
            if mode == "smoke":
                train.extend(["--smoke-batches", "2"])
                evaluate.extend(["--allow-smoke", "--smoke-batches", "1"])
            if require_cuda:
                train.append("--require-cuda")
                evaluate.append("--require-cuda")
            commands.extend((train, evaluate))
        plan.append(("rnn", commands))

    if "bert" in selected:
        plan.append(("bert", [[python_executable, str(scripts / "04_bert_finetune.py")]]))

    if "autoencoder" in selected:
        command = [
            python_executable, str(scripts / "05_autoencoder_viz.py"),
            "--output-dir", str(run_dir / "autoencoder"),
        ]
        if mode == "smoke":
            command.append("--smoke")
        if require_cuda:
            command.extend(["--device", "cuda"])
        plan.append(("autoencoder", [command]))

    if "explanations" in selected:
        plan.append((
            "explanations",
            [[python_executable, str(scripts / "run_explanation_demo.py"),
              "--output-dir", str(run_dir / "explanations")]],
        ))

    return plan


def _cache_directory() -> Path:
    cache_dir = Path(os.environ.get("ASTROCONCEPTS_CACHE", "data/data_cache")).expanduser()
    if not cache_dir.is_absolute():
        cache_dir = PROJECT_DIR / cache_dir
    return cache_dir.resolve()


def _validate_cache() -> None:
    cache_dir = _cache_directory()
    required = ("train.jsonl", "val.jsonl", "test.jsonl")
    missing = [name for name in required if not (cache_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing cached data under {cache_dir}: {', '.join(missing)}. "
            "Use --stages data --rebuild-data to regenerate the splits."
        )


def _check_cuda() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("--require-cuda was set, but CUDA is unavailable on this machine.")


def _default_run_dir() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return PROJECT_DIR / "reports" / "pipeline_runs" / timestamp


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stages", nargs="+", choices=(*STAGE_ORDER, "all"), default=["all"],
        help="Stages to run in dependency order; 'all' selects all mode-compatible stages.",
    )
    parser.add_argument(
        "--mode", choices=("smoke", "full"), default="smoke",
        help="Smoke uses small runs where supported; full uses standard training settings.",
    )
    parser.add_argument("--run-dir", type=Path, help="Root for isolated run artifacts.")
    parser.add_argument(
        "--rebuild-data", action="store_true",
        help="Required with the data stage; regenerating splits overwrites the selected cache.",
    )
    parser.add_argument(
        "--require-cuda", action="store_true",
        help="Fail unless CUDA is available; require it for RNN and autoencoder stages.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without running them.")
    args = parser.parse_args(argv)

    try:
        run_dir = Path(args.run_dir or _default_run_dir()).expanduser()
        if not run_dir.is_absolute():
            run_dir = PROJECT_DIR / run_dir
        run_dir = run_dir.resolve()
        plan = build_plan(
            args.stages, args.mode, run_dir,
            rebuild_data=args.rebuild_data, require_cuda=args.require_cuda,
        )
        selected = {stage for stage, _ in plan}
        if args.require_cuda and not args.dry_run:
            _check_cuda()
        if "eda" in selected and "baselines" not in selected:
            metrics = PROJECT_DIR / "reports" / "metrics" / "baseline_metrics.json"
            if not metrics.is_file():
                raise FileNotFoundError(
                    f"EDA requires {metrics}; include the baselines stage or create the metrics first."
                )
        if (not args.dry_run and selected.intersection(CACHE_REQUIRED_STAGES)
                and "data" not in selected):
            _validate_cache()
        if "bert" in selected:
            print(
                "AstroBERT uses its existing reports/ output paths and resumes any saved sweep progress.",
                file=sys.stderr,
            )

        run_dir_is_used = bool(selected.intersection({"rnn", "autoencoder", "explanations"}))
        run_dir_is_used |= args.mode == "smoke" and "baselines" in selected
        if not args.dry_run and run_dir_is_used:
            run_dir.mkdir(parents=True, exist_ok=False)
        if run_dir_is_used:
            print(f"Run artifacts: {run_dir}")
        for stage, commands in plan:
            print(f"\n== {stage} ==")
            for command in commands:
                print("+ " + shlex.join(command), flush=True)
                if not args.dry_run:
                    subprocess.run(command, cwd=PROJECT_DIR, check=True)
            if stage == "data" and not args.dry_run:
                _validate_cache()
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        parser.error(str(error))
    except subprocess.CalledProcessError as error:
        print(f"Stage command failed with exit status {error.returncode}: {shlex.join(error.cmd)}",
              file=sys.stderr)
        return error.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
