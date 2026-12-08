import json

import matplotlib.pyplot as plt
import numpy as np
import pytest

from scripts.streamlit_app import (
    _embedding_figure,
    _influence_figure,
    _reconstruction_figure,
    _load_reconstruction_reference,
    aggregate_token_influences,
    combine_paper_text,
    ranked_predictions,
    reconstruction_interpretation,
)


def test_combine_paper_text_matches_training_order_and_rejects_missing_fields():
    assert combine_paper_text("  Title  ", " Abstract text ") == "Title Abstract text"
    with pytest.raises(ValueError, match="both"):
        combine_paper_text("Title", " ")


def test_ranked_predictions_obey_threshold_and_top_one_fallback():
    assert ranked_predictions(
        [0.2, 0.8, 0.65], ["first", "second", "third"], threshold=0.6
    ) == ["second", "third"]
    assert ranked_predictions(
        [0.2, 0.4], ["first", "second"], threshold=0.7
    ) == ["second"]


def test_reconstruction_interpretation_uses_reference_bands_without_raw_scores():
    assert reconstruction_interpretation(0.1, 0.1, 0.3)[0] == "Strong representation fit"
    assert reconstruction_interpretation(0.2, 0.1, 0.3)[0] == "Within the usual range"
    assert reconstruction_interpretation(0.4, 0.1, 0.3)[0] == "Less typical reconstruction"
    with pytest.raises(ValueError, match="percentiles"):
        reconstruction_interpretation(0.2, 0.3, 0.1)


def test_load_reconstruction_reference_matches_saved_latent_width(tmp_path, monkeypatch):
    monkeypatch.delenv("ASTROCONCEPTS_AUTOENCODER_METRICS", raising=False)
    output_dir = tmp_path / "run"
    autoencoder_dir = output_dir / "models" / "autoencoder"
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True)
    (metrics_dir / "autoencoder_metrics.json").write_text(json.dumps({
        "models": {
            "ae_2d": {"latent_dim": 2, "heldout_test": {"median_mse": 0.2, "p95_mse": 0.4}},
            "ae_main": {"latent_dim": 8, "heldout_test": {"median_mse": 0.1, "p95_mse": 0.3}},
        }
    }), encoding="utf-8")

    assert _load_reconstruction_reference(autoencoder_dir, 8) == (0.1, 0.3)


def test_aggregate_token_influences_combines_repeated_occurrences():
    tokens = [
        {"token": "galaxy", "weight": 0.2},
        {"token": " galaxy ", "weight": 0.3},
        {"token": "noise", "weight": -0.4},
        {"token": " ", "weight": 9.0},
    ]
    assert aggregate_token_influences(tokens) == [
        ("galaxy", pytest.approx(0.5)),
        ("noise", pytest.approx(-0.4)),
    ]


def test_visuals_show_interpretations_without_numeric_axes():
    figures = [
        _embedding_figure(
            np.array([[0.0, 0.0], [1.0, 1.0]]),
            np.array([0.5, 0.6]),
        ),
        _reconstruction_figure(0.2, 0.1, 0.3),
        _influence_figure(
            [{"token": "galaxy", "weight": 0.4}, {"token": "noise", "weight": -0.2}],
            "Galaxy evolution",
            "SHAP",
        ),
    ]
    try:
        assert "galaxy" in [label.get_text() for label in figures[2].axes[0].get_yticklabels()]
        for figure in figures:
            assert all(not label.get_text() for label in figure.axes[0].get_xticklabels())
    finally:
        for figure in figures:
            plt.close(figure)
