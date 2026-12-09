import json
from pathlib import Path
import shutil

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import astroconcepts.autoencoder as autoencoder_module
import astroconcepts.explain as explain_module
import astroconcepts.inference as inference_module


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FakePredictor:
    label_names = ["Galaxy evolution", "Exoplanet atmospheres"]
    threshold = 0.5

    def __init__(self):
        self.inputs = []

    def predict_scores(self, texts):
        self.inputs.append(list(texts))
        return np.array([[0.91, 0.12]], dtype=np.float32)

    def describe_input(self, text):
        return {"truncated": False}


class FakeAutoencoder:
    config = {"main_latent_dim": 2, "run_scope": "full"}

    def __init__(self):
        self.inputs = []

    def transform_texts(self, texts):
        self.inputs.append(list(texts))
        return {
            "projection_2d": np.array([[0.3, 0.7]]),
            "reconstruction_mse_main": np.array([0.2]),
        }


def test_model_comparison_tab_is_available_before_submission():
    app = AppTest.from_file(str(PROJECT_ROOT / "scripts" / "streamlit_app.py")).run()

    assert not app.exception
    assert not app.error
    assert [tab.label for tab in app.tabs] == ["Paper assistant", "Model comparison"]
    comparison = app.dataframe[0].value
    assert comparison.shape == (11, 4)
    assert comparison.loc[0, "Metric"] == "accuracy"
    assert comparison.loc[0, "astroBERT (Fine-tuned)"] == "0.0051"
    assert any("bert_metrics.json" in caption.value for caption in app.tabs[1].caption)
    charts = app.get("vega_lite_chart")
    assert len(charts) == 1
    spec = json.loads(charts[0].proto.spec)
    assert spec["encoding"]["yOffset"]["field"] == "Model"
    assert spec["encoding"]["y"]["sort"] == comparison["Metric"].tolist()
    text = "\n".join(element.value for element in app.markdown)
    assert "**LIME**" in text and "**SHAP**" in text
    assert "performance, not bias or fairness" in text
    assert any("To see your paper's graphs" in item.value for item in app.tabs[1].info)


def test_model_comparison_tab_reports_missing_and_invalid_files(tmp_path):
    script_dir = tmp_path / "scripts"
    script_dir.mkdir()
    script = script_dir / "streamlit_app.py"
    shutil.copyfile(PROJECT_ROOT / "scripts" / "streamlit_app.py", script)

    app = AppTest.from_file(str(script)).run()
    assert not app.exception
    assert any("Could not load comparison metrics" in error.value for error in app.error)
    assert not app.dataframe

    metrics_dir = tmp_path / "reports" / "metrics"
    metrics_dir.mkdir(parents=True)
    (metrics_dir / "baseline_metrics.json").write_text("{", encoding="utf-8")
    app.run()
    assert not app.exception
    assert any("Could not load comparison metrics" in error.value for error in app.error)
    assert not app.dataframe

    (metrics_dir / "baseline_metrics.json").write_text('{"models": {}}', encoding="utf-8")
    app.run()
    assert not app.exception
    assert any("bert_metrics.json" in error.value for error in app.error)
    assert not app.dataframe

    (metrics_dir / "bert_metrics.json").write_text('{"model": {"metrics": {}}}', encoding="utf-8")
    app.run()
    assert not app.exception
    assert not app.error
    assert any("No comparison metrics are available to plot" in info.value for info in app.info)
    assert not app.get("vega_lite_chart")


@pytest.mark.parametrize(
    ("example", "title", "abstract_start"),
    [
        ("CMB lensing", "A new cosmological constraint from CMB lensing",
         "We analyze cosmic microwave background lensing"),
        ("Star formation", "Star formation and feedback in a nearby galaxy",
         "Using radio interferometry we map molecular clouds"),
    ],
)
def test_streamlit_examples_are_editable_and_use_the_predictor(
    tmp_path, monkeypatch, example, title, abstract_start
):
    predictor = FakePredictor()
    autoencoder = FakeAutoencoder()
    monkeypatch.setattr(inference_module, "load_predictor", lambda *args, **kwargs: predictor)
    monkeypatch.setattr(
        autoencoder_module.AutoencoderBundle,
        "load",
        classmethod(lambda cls, artifact_dir, device="cpu": autoencoder),
    )
    monkeypatch.setenv("ASTROCONCEPTS_AUTOENCODER_DIR", str(tmp_path / "autoencoder"))
    app = AppTest.from_file(str(PROJECT_ROOT / "scripts" / "streamlit_app.py")).run()

    next(button for button in app.button if button.label == f"Load {example} example").click().run()
    assert not app.exception
    assert app.text_input(key="paper_title").value == title
    abstract = app.text_area(key="paper_abstract").value
    assert abstract.startswith(abstract_start)
    app.text_input(key="paper_title").set_value(title + " edited")
    next(button for button in app.button if button.label == "Analyze paper").click().run()
    assert not app.exception
    assert not app.error
    assert predictor.inputs == [[f"{title} edited {abstract}"]]
    assert autoencoder.inputs == predictor.inputs
    assert app.tabs[0].dataframe[0].value.iloc[0]["Source"] == "AstroBERT"

    next(button for button in app.button if button.label == f"Load {example} example").click().run()
    assert app.text_input(key="paper_title").value == title
    assert app.session_state.get("paper_analysis") is None


def test_streamlit_paper_submission_and_explanations_end_to_end(tmp_path, monkeypatch):
    predictor = FakePredictor()
    autoencoder = FakeAutoencoder()
    explanation_calls = []
    autoencoder_dir = tmp_path / "run" / "models" / "autoencoder"
    autoencoder_dir.mkdir(parents=True)
    np.save(
        autoencoder_dir / "projection_train_2d.npy",
        np.array([[0.0, 0.0], [1.0, 1.0]]),
    )
    metrics_dir = tmp_path / "run" / "metrics"
    metrics_dir.mkdir(parents=True)
    (metrics_dir / "autoencoder_metrics.json").write_text(
        json.dumps({
            "models": {
                "main": {
                    "latent_dim": 2,
                    "heldout_test": {"median_mse": 0.1, "p95_mse": 0.3},
                },
            },
        }),
        encoding="utf-8",
    )

    def fake_load_predictor(model_name, **kwargs):
        assert model_name == "astrobert"
        return predictor

    def fake_explain_case(_predictor, **kwargs):
        explanation_calls.append(kwargs)
        return {
            "targets": [{
                "methods": {
                    "lime": {"tokens": [{"token": "galaxy", "weight": 0.4}]},
                    "shap": {"tokens": [{"token": "evolution", "weight": -0.2}]},
                },
            }],
        }

    monkeypatch.setenv("ASTROCONCEPTS_ASTROBERT_DIR", str(tmp_path / "astrobert"))
    monkeypatch.setenv("ASTROCONCEPTS_AUTOENCODER_DIR", str(autoencoder_dir))
    monkeypatch.setattr(inference_module, "load_predictor", fake_load_predictor)
    monkeypatch.setattr(
        autoencoder_module.AutoencoderBundle,
        "load",
        classmethod(lambda cls, artifact_dir, device="cpu": autoencoder),
    )
    monkeypatch.setattr(explain_module, "explain_case", fake_explain_case)

    app = AppTest.from_file(str(PROJECT_ROOT / "scripts" / "streamlit_app.py")).run()
    next(widget for widget in app.text_input if widget.label == "Paper title").set_value(
        "A Galaxy Paper"
    )
    next(widget for widget in app.text_area if widget.label == "Abstract").set_value(
        "We study galaxy evolution."
    )
    next(button for button in app.button if button.label == "Analyze paper").click()
    app.run()

    assert not app.exception
    assert not app.error
    submitted_text = "A Galaxy Paper We study galaxy evolution."
    assert predictor.inputs == [[submitted_text]]
    assert autoencoder.inputs == [[submitted_text]]
    assert app.session_state["paper_analysis"]["concepts"] == ["Galaxy evolution"]
    visible_text = "\n".join(element.value for element in app.markdown)
    assert "Suggested UAT concepts" in visible_text
    assert "Galaxy evolution" in visible_text
    assert "Within the usual range" in visible_text
    assert "0.91" not in visible_text
    details = app.tabs[0].dataframe[0].value
    assert details.to_dict("records") == [{
        "Rank": 1,
        "UAT Concept": "Galaxy evolution",
        "Score": pytest.approx(0.91),
        "Source": "AstroBERT",
        "Evidence (keyword overlap)": "galaxy, evolution",
    }]
    assert any("Total predicted labels: 1" in item.value and "0.500" in item.value
               for item in app.tabs[0].caption)
    assert any("not LIME/SHAP attribution" in item.value for item in app.tabs[0].caption)
    assert any("Top AstroBERT suggestions for this paper: Galaxy evolution" in item.value
               for item in app.tabs[0].caption)
    assert any("star marks this paper (top suggestion: Galaxy evolution)" in item.value
               for item in app.tabs[0].caption)
    assert any("do not determine the map" in item.value for item in app.tabs[0].caption)

    next(
        widget for widget in app.selectbox
        if widget.label == "Choose a predicted concept"
    ).set_value("Galaxy evolution")
    next(
        button for button in app.button
        if button.label == "Explain with LIME and SHAP"
    ).click()
    app.run()

    assert not app.exception
    assert not app.error
    assert len(explanation_calls) == 1
    assert explanation_calls[0]["text"] == submitted_text
    assert explanation_calls[0]["methods"] == ("lime", "shap")
    assert explanation_calls[0]["labels"] == ("Galaxy evolution",)
    visible_text = "\n".join(element.value for element in app.markdown)
    assert "Why did the model suggest Galaxy evolution?" in visible_text
    assert app.session_state["paper_explanation"]["concept"] == "Galaxy evolution"
    comparison_tab = app.tabs[1]
    assert any(
        "Why did the model suggest Galaxy evolution?" in item.value
        for item in comparison_tab.markdown
    )
    assert len(comparison_tab.get("image")) == 2

    app.run()
    assert len(explanation_calls) == 1
    assert len(app.tabs[1].get("image")) == 2

    predictor.label_names = ["Exoplanet atmospheres", "Galaxy evolution"]
    next(widget for widget in app.text_input if widget.label == "Paper title").set_value(
        "Exoplanet mission"
    )
    next(button for button in app.button if button.label == "Analyze paper").click().run()
    assert not app.exception
    assert predictor.inputs[-1] == autoencoder.inputs[-1] == [
        "Exoplanet mission We study galaxy evolution."
    ]
    assert any("Top AstroBERT suggestions for this paper: Exoplanet atmospheres" in item.value
               for item in app.tabs[0].caption)
    assert any("star marks this paper (top suggestion: Exoplanet atmospheres)" in item.value
               for item in app.tabs[0].caption)
    assert not app.tabs[1].get("image")
    assert any("To see your paper's graphs" in item.value for item in app.tabs[1].info)

    app.session_state["paper_analysis"].pop("prediction_details")
    app.run()
    assert not app.exception
    assert any("Analyze the paper again" in item.value for item in app.tabs[0].info)


def test_prediction_details_identify_below_threshold_fallback(tmp_path, monkeypatch):
    predictor = FakePredictor()
    predictor.threshold = 0.95
    autoencoder = FakeAutoencoder()
    monkeypatch.setenv("ASTROCONCEPTS_ASTROBERT_DIR", str(tmp_path / "astrobert"))
    monkeypatch.setenv("ASTROCONCEPTS_AUTOENCODER_DIR", str(tmp_path / "autoencoder"))
    monkeypatch.setattr(inference_module, "load_predictor", lambda *args, **kwargs: predictor)
    monkeypatch.setattr(
        autoencoder_module.AutoencoderBundle,
        "load",
        classmethod(lambda cls, artifact_dir, device="cpu": autoencoder),
    )
    app = AppTest.from_file(str(PROJECT_ROOT / "scripts" / "streamlit_app.py")).run()
    next(widget for widget in app.text_input if widget.label == "Paper title").set_value("Galaxy")
    next(button for button in app.button if button.label == "Analyze paper").click().run()

    assert not app.exception
    assert app.tabs[0].dataframe[0].value.iloc[0]["UAT Concept"] == "Galaxy evolution"
    assert any("Total predicted labels: 0" in item.value and "0.950" in item.value
               for item in app.tabs[0].caption)
    assert any("highest-scoring concept" in item.value for item in app.tabs[0].info)


@pytest.mark.parametrize(
    ("title", "abstract", "expected_text"),
    [
        ("  Galaxy evolution  ", "", "Galaxy evolution"),
        ("", "  We study galaxy evolution.  ", "We study galaxy evolution."),
    ],
)
def test_streamlit_accepts_one_paper_field(
    tmp_path, monkeypatch, title, abstract, expected_text
):
    predictor = FakePredictor()
    autoencoder = FakeAutoencoder()
    explanation_calls = []

    def fake_explain_case(_predictor, **kwargs):
        explanation_calls.append(kwargs)
        return {"targets": [{"methods": {}}]}

    monkeypatch.setenv("ASTROCONCEPTS_ASTROBERT_DIR", str(tmp_path / "astrobert"))
    monkeypatch.setenv("ASTROCONCEPTS_AUTOENCODER_DIR", str(tmp_path / "autoencoder"))
    monkeypatch.setattr(inference_module, "load_predictor", lambda *args, **kwargs: predictor)
    monkeypatch.setattr(
        autoencoder_module.AutoencoderBundle,
        "load",
        classmethod(lambda cls, artifact_dir, device="cpu": autoencoder),
    )
    monkeypatch.setattr(explain_module, "explain_case", fake_explain_case)

    app = AppTest.from_file(str(PROJECT_ROOT / "scripts" / "streamlit_app.py")).run()
    next(widget for widget in app.text_input if widget.label == "Paper title").set_value(title)
    next(widget for widget in app.text_area if widget.label == "Abstract").set_value(abstract)
    next(button for button in app.button if button.label == "Analyze paper").click().run()

    assert not app.exception
    assert not app.error
    assert predictor.inputs == [[expected_text]]
    assert autoencoder.inputs == [[expected_text]]
    assert app.session_state["paper_analysis"]["text"] == expected_text
    assert any("less reliable" in info.value for info in app.info)
    if not title:
        assert any("Abstract only" in element.value for element in app.markdown)

    next(
        button for button in app.button if button.label == "Explain with LIME and SHAP"
    ).click().run()
    assert not app.exception
    assert not app.error
    assert explanation_calls[0]["text"] == expected_text


def test_streamlit_rejects_two_blank_fields_before_loading_models(monkeypatch):
    def unexpected_load(*args, **kwargs):
        raise AssertionError("Models must not load for an empty submission")

    monkeypatch.setattr(inference_module, "load_predictor", unexpected_load)
    app = AppTest.from_file(str(PROJECT_ROOT / "scripts" / "streamlit_app.py")).run()
    next(widget for widget in app.text_input if widget.label == "Paper title").set_value(" ")
    next(widget for widget in app.text_area if widget.label == "Abstract").set_value(" \n ")
    next(button for button in app.button if button.label == "Analyze paper").click().run()

    assert not app.exception
    assert any("title or an abstract" in error.value for error in app.error)
    assert not any("artifact folders" in info.value for info in app.info)
