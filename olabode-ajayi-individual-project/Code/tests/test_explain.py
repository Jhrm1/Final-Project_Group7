"""Small mathematical checks using real LIME/SHAP and a transparent frozen model."""
from pathlib import Path
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from astroconcepts.explain import (CachedScores, ExplanationConfig, explain_case,
                                   mask_positions, save_explanation_report,
                                   select_targets, token_spans, _version)


class ToyClassifier:
    model_name = "toy_classifier"
    task = "classification"
    label_names = ["stars", "gas"]
    threshold = 0.5
    metadata = {"source": "deterministic unit-test model"}

    def predict_scores(self, texts):
        rows = []
        for text in texts:
            words = text.split()
            rows.append([0.2 + 0.5 * ("stars" in words) - 0.1 * ("noise" in words),
                         0.2 + 0.5 * ("gas" in words)])
        return np.array(rows)

    def describe_input(self, text):
        return {"input_tokens": len(text.split()), "max_tokens": None, "truncated": False}


class ToyRegression:
    model_name = "toy_svd"
    task = "regression"
    label_names = ["svd_component_0", "svd_component_1"]
    metadata = {"score_units": "SVD component value"}

    def predict_scores(self, texts):
        return np.array([[0.5 + 2 * ("stars" in t.split()) - 3 * ("noise" in t.split()),
                          -1.5 + 0.25 * ("gas" in t.split())] for t in texts])


SMALL = ExplanationConfig(num_samples=96, max_evals=40, num_features=10,
                          batch_size=8, deletion_k=1, seed=42)


def test_scientific_tokens_and_repeated_positions_are_preserved():
    text = "  C/N  He<SUP>2+</SUP>\nC/N [O-III] "
    spans = token_spans(text)
    assert [s["token"] for s in spans] == ["C/N", "He<SUP>2+</SUP>", "C/N", "[O-III]"]
    for span in spans:
        assert text[span["start"]:span["end"]] == span["token"]
    assert mask_positions(text, spans, [2]) == "  C/N  He<SUP>2+</SUP>\n[MASK] [O-III] "


def test_cache_deduplicates_and_enforces_multilabel_shape():
    cache = CachedScores(ToyClassifier(), batch_size=2)
    result = cache(["stars gas", "noise", "stars gas"])
    assert result.shape == (3, 2)
    assert result[0].sum() > 1  # independent probabilities are not a softmax.
    assert cache.evaluated_rows == 2
    assert cache.model_calls == 1
    np.testing.assert_equal(cache(["stars gas"])[0], result[0])
    assert cache.evaluated_rows == 2


def test_target_selection_is_explicit_or_model_based_never_ground_truth():
    assert select_targets(np.array([0.8, 0.2]), ["a", "b"], labels=["b"]) == [1]
    assert select_targets(np.array([0.8, -2]), ["a", "b"], task="regression") == [1]
    with pytest.raises(ValueError, match="Unknown target"):
        select_targets(np.array([0.8, 0.2]), ["a", "b"], labels=["missing"])
    with pytest.raises(ValueError, match="indices"):
        select_targets(np.array([0.8, 0.2]), ["a", "b"], label_indices=[-1])


def test_real_lime_binary_probability_target_and_fit():
    pytest.importorskip("lime.lime_text")
    case = explain_case(ToyClassifier(), "stars gas noise", methods=["lime"],
                        config=SMALL, label_indices=[0], true_labels=["gas"])
    target = case["targets"][0]
    exp = target["methods"]["lime"]
    weights = {t["token"]: t["weight"] for t in exp["tokens"]}
    assert target["name"] == "stars"
    assert target["in_recorded_ground_truth"] is False
    assert np.isclose(target["score"], 0.6)
    assert weights["stars"] > 0
    assert weights["noise"] < 0
    assert exp["local_weighted_r2"] > 0.7
    assert exp["local_prediction_absolute_error"] < 0.12
    assert exp["deletion_diagnostic"]["score_drop"] > 0
    assert case["input_info"]["truncated"] is False


def test_real_shap_additive_scores_units_and_alignment():
    pytest.importorskip("shap")
    case = explain_case(ToyClassifier(), "stars gas noise", methods=["shap"],
                        config=SMALL, label_indices=[0, 1])
    for target in case["targets"]:
        exp = target["methods"]["shap"]
        assert abs(exp["additivity_residual"]) < 1e-7
        assert np.isclose(exp["base_plus_sum"], target["score"])
        assert target["units"] == "probability"
        for token in exp["tokens"]:
            assert case["text"][token["start"]:token["end"]] == token["token"]
    stars = case["targets"][0]["methods"]["shap"]
    weights = {t["token"].strip(): t["weight"] for t in stars["tokens"]}
    assert np.isclose(weights["stars"], 0.5)
    assert np.isclose(weights["noise"], -0.1)


def test_real_regression_lime_and_shap_do_not_fake_probabilities():
    pytest.importorskip("lime.lime_tabular")
    pytest.importorskip("shap")
    case = explain_case(ToyRegression(), "stars gas noise", config=SMALL, label_indices=[0])
    target = case["targets"][0]
    assert target["score"] == -0.5
    assert target["units"] == "SVD component value"
    assert "threshold" not in target
    lime = target["methods"]["lime"]
    shap = target["methods"]["shap"]
    assert "LimeTabularExplainer" in lime["implementation"]
    assert lime["local_weighted_r2"] > 0.9
    assert abs(shap["additivity_residual"]) < 1e-7
    weights = {t["token"].strip(): t["weight"] for t in shap["tokens"]}
    assert np.isclose(weights["stars"], 2)
    assert np.isclose(weights["noise"], -3)


def test_shap_budget_adjustment_is_reported():
    pytest.importorskip("shap")
    config = ExplanationConfig(num_samples=10, max_evals=1, deletion_k=0)
    with pytest.warns(RuntimeWarning, match="raising max_evals"):
        case = explain_case(ToyClassifier(), "stars gas noise", config=config, methods=["shap"])
    exp = case["targets"][0]["methods"]["shap"]
    assert exp["requested_max_evals"] == 1
    assert exp["effective_max_evals"] >= exp["minimum_evals"]


def test_seeded_explanations_repeat_and_report_is_standalone_escaped(tmp_path):
    pytest.importorskip("lime.lime_text")
    pytest.importorskip("shap")
    text = "stars gas <script>alert(1)</script> noise"
    first = explain_case(ToyClassifier(), text, config=SMALL, case_id="xss_case", label_indices=[0])
    second = explain_case(ToyClassifier(), text, config=SMALL, case_id="xss_case", label_indices=[0])
    for method in ("lime", "shap"):
        one = first["targets"][0]["methods"][method]["tokens"]
        two = second["targets"][0]["methods"][method]["tokens"]
        np.testing.assert_allclose([t["weight"] for t in one], [t["weight"] for t in two])
    first["predictor_metadata"]["scope"] = "smoke_test_not_benchmark"
    first["predictor_metadata"]["main_latent_dim"] = 8
    paths = save_explanation_report([first], tmp_path)
    page = Path(paths["html"]).read_text()
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "data:image/png;base64," in page
    assert "Smoke-test model" in page
    assert "smoke_test_not_benchmark" in page
    assert "Saved main autoencoder dimension: <strong>8</strong>" in page
    assert Path(paths["tokens_csv"]).exists()
    manifest = json.loads(Path(paths["manifest"]).read_text())
    assert manifest["case_count"] == 1
    stored = json.loads((tmp_path / "toy_classifier_xss_case.json").read_text())
    assert stored["text"] == text


def test_empty_text_or_invalid_config_fails_explicitly():
    with pytest.raises(ValueError, match="non-whitespace"):
        explain_case(ToyClassifier(), "  ")
    with pytest.raises(ValueError, match="at least 2"):
        explain_case(ToyClassifier(), "stars", config=ExplanationConfig(num_samples=1))


def test_library_version_uses_imported_runtime_before_stale_distribution_metadata(monkeypatch):
    monkeypatch.setitem(sys.modules, "test_explainer_package", SimpleNamespace(__version__="9.9.runtime"))
    monkeypatch.setattr("importlib.metadata.version", lambda package: "0.1.stale")
    assert _version("test_explainer_package") == "9.9.runtime"
