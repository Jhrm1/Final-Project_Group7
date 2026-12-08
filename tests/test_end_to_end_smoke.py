import json
from pathlib import Path

import numpy as np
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
