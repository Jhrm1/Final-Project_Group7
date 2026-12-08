from pathlib import Path
import subprocess

import pytest

from scripts import run_pipeline


def test_smoke_all_uses_supported_stages_and_isolates_outputs(tmp_path):
    plan = run_pipeline.build_plan(["all"], "smoke", tmp_path, python_executable="python")

    assert [stage for stage, _ in plan] == [
        "baselines", "rnn", "autoencoder", "explanations",
    ]
    baseline = plan[0][1][0]
    assert "--smoke" in baseline
    assert Path(baseline[baseline.index("--output-dir") + 1]) == tmp_path / "baselines"
    assert all("--smoke-batches" in command for command in plan[1][1][::2])


def test_full_all_preserves_dependency_order(tmp_path):
    plan = run_pipeline.build_plan(["all"], "full", tmp_path, python_executable="python")

    assert [stage for stage, _ in plan] == [
        "baselines", "eda", "rnn", "bert", "autoencoder", "explanations",
    ]
    assert len(plan[2][1]) == 4
    assert "--smoke" not in plan[4][1][0]


def test_data_rebuild_requires_explicit_matching_flag(tmp_path):
    with pytest.raises(ValueError, match="--rebuild-data"):
        run_pipeline.build_plan(["data"], "full", tmp_path)
    with pytest.raises(ValueError, match="--rebuild-data"):
        run_pipeline.build_plan(["baselines"], "full", tmp_path, rebuild_data=True)
    plan = run_pipeline.build_plan(["data", "baselines"], "full", tmp_path, rebuild_data=True)
    assert [stage for stage, _ in plan] == ["data", "baselines"]


def test_cache_preflight_does_not_require_lazy_label_mapping(tmp_path, monkeypatch):
    monkeypatch.setenv("ASTROCONCEPTS_CACHE", str(tmp_path))
    for split in ("train", "val", "test"):
        (tmp_path / f"{split}.jsonl").write_text("", encoding="utf-8")

    run_pipeline._validate_cache()


def test_smoke_rejects_stages_without_smoke_support(tmp_path):
    with pytest.raises(ValueError, match="does not support"):
        run_pipeline.build_plan(["bert"], "smoke", tmp_path)
    with pytest.raises(ValueError, match="cannot be combined"):
        run_pipeline.build_plan(["all", "rnn"], "full", tmp_path)


def test_driver_stops_at_first_failed_command(tmp_path, monkeypatch):
    calls = []

    def fail_second_command(command, **kwargs):
        calls.append(command)
        if len(calls) == 2:
            raise subprocess.CalledProcessError(7, command)

    monkeypatch.setattr(run_pipeline, "_validate_cache", lambda: None)
    monkeypatch.setattr(run_pipeline.subprocess, "run", fail_second_command)
    result = run_pipeline.main([
        "--mode", "smoke", "--stages", "rnn",
        "--run-dir", str(tmp_path / "run"),
    ])

    assert result == 7
    assert len(calls) == 2
