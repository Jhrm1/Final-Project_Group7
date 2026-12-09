import json

import matplotlib.pyplot as plt
import numpy as np
import pytest

from scripts.streamlit_app import (
    _embedding_figure,
    _influence_figure,
    _comparison_chart_data,
    _reconstruction_figure,
    _load_reconstruction_reference,
    aggregate_token_influences,
    combine_paper_text,
    load_model_comparison,
    prediction_detail_rows,
    ranked_predictions,
    reconstruction_interpretation,
)


def test_model_comparison_reads_nested_baselines_and_handles_missing_metrics(tmp_path):
    path = tmp_path / "baseline_metrics.json"
    bert_path = tmp_path / "bert_metrics.json"
    data = {"models": {
        "naive_bayes": {"metrics": {"accuracy": 0.123456}},
        "logistic_regression": {"metrics": {"precision@1": 0.75}},
    }}
    path.write_text(json.dumps(data), encoding="utf-8")
    bert_path.write_text(json.dumps({"model": {"metrics": {
        "accuracy": 0.005108, "recall@5": 0.50203,
    }}}), encoding="utf-8")

    comparison = load_model_comparison(path, bert_path).set_index("Metric")
    assert comparison.shape == (11, 3)
    assert comparison.loc["accuracy"].tolist() == ["0.1235", "N/A", "0.0051"]
    assert comparison.loc["precision@1"].tolist() == ["N/A", "0.7500", "N/A"]
    assert comparison.loc["recall@5", "astroBERT (Fine-tuned)"] == "0.5020"
    chart = _comparison_chart_data(comparison.reset_index())
    accuracy = chart[chart["Metric"] == "accuracy"].set_index("Model")["Score"]
    assert accuracy.to_dict() == {
        "Naive Bayes": 0.1235,
        "astroBERT (Fine-tuned)": 0.0051,
    }

    data["models"]["naive_bayes"]["metrics"]["accuracy"] = 0.9
    path.write_text(json.dumps(data), encoding="utf-8")
    bert_path.write_text(json.dumps({"model": {"metrics": {"accuracy": 0.8}}}), encoding="utf-8")
    updated = load_model_comparison(path, bert_path)
    assert updated.loc[0, "Naive Bayes"] == "0.9000"
    assert updated.loc[0, "astroBERT (Fine-tuned)"] == "0.8000"
    assert _comparison_chart_data(updated).iloc[0]["Score"] == 0.9


@pytest.mark.parametrize("data", [
    {},
    {"models": []},
    {"models": {"naive_bayes": {"metrics": []}}},
    {"models": {"naive_bayes": {"metrics": {"accuracy": None}}}},
])
def test_model_comparison_rejects_malformed_data(tmp_path, data):
    path = tmp_path / "baseline_metrics.json"
    bert_path = tmp_path / "bert_metrics.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    bert_path.write_text('{"model": {"metrics": {}}}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_model_comparison(path, bert_path)


@pytest.mark.parametrize("data", [{}, {"model": []}, {"model": {}},
                                  {"model": {"metrics": {"accuracy": None}}}])
def test_model_comparison_rejects_malformed_astrobert_metrics(tmp_path, data):
    baseline_path = tmp_path / "baseline_metrics.json"
    bert_path = tmp_path / "bert_metrics.json"
    baseline_path.write_text('{"models": {}}', encoding="utf-8")
    bert_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        load_model_comparison(baseline_path, bert_path)


def test_combine_paper_text_accepts_either_field_and_preserves_training_order():
    assert combine_paper_text("  Title  ", " Abstract text ") == "Title Abstract text"
    assert combine_paper_text("  Title  ", " ") == "Title"
    assert combine_paper_text(" ", " Abstract text ") == "Abstract text"
    with pytest.raises(ValueError, match="title or an abstract"):
        combine_paper_text(" ", "\n")


def test_ranked_predictions_obey_threshold_and_top_one_fallback():
    assert ranked_predictions(
        [0.2, 0.8, 0.65], ["first", "second", "third"], threshold=0.6
    ) == ["second", "third"]
    assert ranked_predictions(
        [0.2, 0.4], ["first", "second"], threshold=0.7
    ) == ["second"]


def test_prediction_details_use_ranked_scores_and_simulated_keyword_overlap():
    concepts = [
        "Exoplanet atmospheres", "Spectroscopy", "Galaxy evolution",
        "Stars and galaxies", "Clusters", "Nebulae",
    ]
    scores = dict(zip(concepts, [0.98, 0.8, 0.7, 0.6, 0.5, 0.4]))
    rows = prediction_detail_rows(
        "EXOPLANET atmosphere transmission spectroscopy", concepts, scores
    )
    assert len(rows) == 6
    assert rows[-1]["UAT Concept"] == "Nebulae"
    assert rows[0] == {
        "Rank": 1,
        "UAT Concept": "Exoplanet atmospheres",
        "Score": 0.98,
        "Source": "AstroBERT",
        "Evidence (keyword overlap)": "exoplanet",
    }
    assert rows[1]["Evidence (keyword overlap)"] == "spectroscopy"
    assert rows[2]["Evidence (keyword overlap)"] == "No keyword overlap"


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
