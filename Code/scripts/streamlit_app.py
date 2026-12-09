"""Chat-style Streamlit demo for UAT concept prediction and explanations."""
from __future__ import annotations

from collections import defaultdict
import html
import inspect
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

COMPARISON_METRICS = (
    "accuracy", "micro_precision", "micro_recall", "micro_f1", "macro_f1",
    "precision@1", "recall@1", "precision@3", "recall@3",
    "precision@5", "recall@5",
)
PAPER_EXAMPLES = {
    "CMB lensing": (
        "A new cosmological constraint from CMB lensing",
        "We analyze cosmic microwave background lensing to constrain cosmology and dark energy. "
        "The power spectrum is consistent with the standard cosmological model.",
    ),
    "Star formation": (
        "Star formation and feedback in a nearby galaxy",
        "Using radio interferometry we map molecular clouds and star formation in a nearby galaxy. "
        "Stellar feedback drives galaxy evolution and regulates star formation.",
    ),
}


def load_model_comparison(baseline_path: Path, astrobert_path: Path) -> pd.DataFrame:
    """Load evaluation scores for the baselines and AstroBERT."""
    with baseline_path.open(encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict) or not isinstance(data.get("models"), dict):
        raise ValueError("Expected a JSON object containing a 'models' object.")

    baseline_metrics = []
    for model_name in ("naive_bayes", "logistic_regression"):
        model = data["models"].get(model_name, {})
        if not isinstance(model, dict) or not isinstance(model.get("metrics", {}), dict):
            raise ValueError(f"Expected '{model_name}' and its 'metrics' to be objects.")
        baseline_metrics.append(model.get("metrics", {}))

    with astrobert_path.open(encoding="utf-8") as file:
        astrobert_data = json.load(file)
    if not isinstance(astrobert_data, dict) or not isinstance(astrobert_data.get("model"), dict):
        raise ValueError(f"Expected a 'model' object in {astrobert_path}.")
    astrobert_metrics = astrobert_data["model"].get("metrics")
    if not isinstance(astrobert_metrics, dict):
        raise ValueError(f"Expected a 'model.metrics' object in {astrobert_path}.")

    rows = []
    for metric in COMPARISON_METRICS:
        values = []
        for metrics in (*baseline_metrics, astrobert_metrics):
            if metric not in metrics:
                values.append("N/A")
                continue
            value = metrics[metric]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Metric '{metric}' must be a finite number.")
            values.append(f"{value:.4f}")
        rows.append({
            "Metric": metric,
            "Naive Bayes": values[0],
            "Logistic Regression": values[1],
            "astroBERT (Fine-tuned)": values[2],
        })
    return pd.DataFrame(rows)


def _comparison_chart_data(comparison: pd.DataFrame) -> pd.DataFrame:
    data = comparison.melt(id_vars="Metric", var_name="Model", value_name="Score")
    data = data.loc[data["Score"] != "N/A"].copy()
    data["Score"] = pd.to_numeric(data["Score"], errors="raise")
    return data


def _render_model_comparison() -> None:
    st.header("Model comparison")
    st.caption(
        "Baseline scores come from reports/metrics/baseline_metrics.json; AstroBERT "
        "scores come from reports/metrics/bert_metrics.json. Values are rounded "
        "to four decimal places; missing metrics are shown as N/A."
    )
    st.caption(
        "These are aggregate evaluation metrics, not predictions for the submitted "
        "paper. Confirm that runs and data splits match before comparing models."
    )
    metrics_dir = PROJECT_ROOT / "reports" / "metrics"
    try:
        comparison = load_model_comparison(
            metrics_dir / "baseline_metrics.json", metrics_dir / "bert_metrics.json"
        )
    except (OSError, UnicodeError, ValueError) as error:
        st.error(f"Could not load comparison metrics: {error}")
        return
    table_options = {}
    if "alt" in inspect.signature(st.dataframe).parameters:
        table_options["alt"] = (
            "Eleven evaluation metrics for Naive Bayes and logistic regression "
            "alongside AstroBERT evaluation scores."
        )
    st.dataframe(comparison, hide_index=True, **table_options)

    st.subheader("Metric comparison")
    st.caption(
        "Bars show the rounded table values. Missing scores are omitted; "
        "zero scores remain in the table."
    )
    chart_options = {}
    if "alt" in inspect.signature(st.vega_lite_chart).parameters:
        chart_options["alt"] = (
            "Evaluation scores by metric for the baseline models and AstroBERT."
        )
    chart_data = _comparison_chart_data(comparison)
    if chart_data.empty:
        st.info("No comparison metrics are available to plot.")
    else:
        score_domain = [
            float(min(0.0, chart_data["Score"].min())),
            float(max(1.0, chart_data["Score"].max())),
        ]
        st.vega_lite_chart(
            chart_data,
            {
                "mark": "bar",
                "height": 500,
                "encoding": {
                    "y": {"field": "Metric", "type": "nominal", "sort": list(COMPARISON_METRICS)},
                    "yOffset": {"field": "Model", "type": "nominal"},
                    "x": {
                        "field": "Score", "type": "quantitative", "title": "Score",
                        "stack": None, "scale": {"domain": score_domain},
                    },
                    "color": {"field": "Model", "type": "nominal"},
                    "tooltip": [
                        {"field": "Metric", "type": "nominal"},
                        {"field": "Model", "type": "nominal"},
                        {"field": "Score", "type": "quantitative", "format": ".4f"},
                    ],
                },
            },
            **chart_options,
        )
    st.subheader("LIME, SHAP and bias")
    st.markdown(
        "**LIME** tests small changes to a paper's text to show which words "
        "influence a prediction. **SHAP** estimates each word's contribution by "
        "comparing masked versions of the text."
    )
    st.markdown(
        "Neither changes the model or adds bias to its predictions, but their "
        "explanations are approximate and depend on how words are masked. "
        "The comparison above measures performance, not bias or fairness. "
        "To assess bias, compare errors across relevant groups of papers using "
        "the same test data."
    )
    explanation = st.session_state.get("paper_explanation")
    if (
        st.session_state.get("paper_analysis")
        and explanation
        and explanation["concept"] == st.session_state.get("selected_explanation_concept")
    ):
        _render_explanation(explanation["concept"], explanation["target"]["methods"])
    else:
        st.info(
            "To see your paper's graphs, analyze a paper in the Paper assistant tab, "
            "choose a concept, and select Explain with LIME and SHAP."
        )


def combine_paper_text(title: str, abstract: str) -> str:
    """Match the title-then-abstract text format used when preparing the corpus."""
    if not isinstance(title, str) or not isinstance(abstract, str):
        raise TypeError("Title and abstract must be strings.")
    parts = [part.strip() for part in (title, abstract) if part.strip()]
    if not parts:
        raise ValueError("Enter a paper title or an abstract.")
    return " ".join(parts)


def ranked_predictions(
    scores: Sequence[float],
    label_names: Sequence[str],
    threshold: float,
) -> list[str]:
    """Return threshold-selected concept names, ranked without exposing scores."""
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or values.shape[0] != len(label_names) or not len(label_names):
        raise ValueError("Prediction scores do not match the saved concept labels.")
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("The classifier returned invalid concept scores.")
    selected = np.flatnonzero(values >= threshold)
    if not len(selected):
        selected = np.asarray([int(np.argmax(values))])
    selected = sorted(selected.tolist(), key=lambda index: (-values[index], index))
    return [str(label_names[index]) for index in selected]


def prediction_detail_rows(
    text: str,
    concepts: Sequence[str],
    scores: dict[str, float],
) -> list[dict[str, Any]]:
    """Describe ranked predictions using simulated keyword overlap."""
    ignored_words = {"and", "or", "of", "in", "the", "a", "to", "for", "with", "on", "by", "at"}
    text_lower = text.lower()
    rows = []
    for rank, concept in enumerate(concepts, start=1):
        keywords = [word.strip("(),.-/") for word in concept.lower().split()]
        matches = [
            word for word in keywords
            if len(word) > 2 and word not in ignored_words and word in text_lower
        ]
        rows.append({
            "Rank": rank,
            "UAT Concept": concept,
            "Score": scores[concept],
            "Source": "AstroBERT",
            "Evidence (keyword overlap)": ", ".join(matches) if matches else "No keyword overlap",
        })
    return rows


def reconstruction_interpretation(
    score: float,
    reference_median: float,
    reference_p95: float,
) -> tuple[str, str, str]:
    """Describe autoencoder reconstruction relative to held-out papers."""
    values = (score, reference_median, reference_p95)
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise ValueError("Reconstruction comparison values must be finite and nonnegative.")
    if reference_median > reference_p95:
        raise ValueError("The reconstruction reference percentiles are inconsistent.")
    if score <= reference_median:
        return (
            "Strong representation fit",
            "This paper is reconstructed at least as well as the held-out median.",
            "#1a9b8a",
        )
    if score <= reference_p95:
        return (
            "Within the usual range",
            "Its reconstruction error falls within the held-out reference range.",
            "#d6a53a",
        )
    return (
        "Less typical reconstruction",
        "The compressed representation reconstructs this paper less faithfully than most held-out papers.",
        "#d66c61",
    )


def aggregate_token_influences(
    tokens: Sequence[dict[str, Any]],
    limit: int = 12,
) -> list[tuple[str, float]]:
    """Combine repeated token occurrences for a compact word-influence chart."""
    if limit < 1:
        raise ValueError("The token limit must be positive.")
    combined: dict[str, float] = defaultdict(float)
    for token in tokens:
        word = str(token.get("token", "")).strip()
        weight = float(token.get("weight", 0.0))
        if not math.isfinite(weight):
            raise ValueError("An explanation returned a non-finite token influence.")
        if word:
            combined[word] += weight
    return sorted(combined.items(), key=lambda item: (-abs(item[1]), item[0]))[:limit]


def _resolve_path(value: str) -> Path:
    value = value.strip()
    if not value:
        raise ValueError("An artifact path is required.")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


@st.cache_resource(show_spinner=False)
def _load_assets(
    astrobert_dir: str,
    autoencoder_dir: str,
    device: str,
):
    from astroconcepts.autoencoder import AutoencoderBundle
    from astroconcepts.inference import load_predictor

    predictor = load_predictor(
        "astrobert",
        project_dir=PROJECT_ROOT,
        model_dir=Path(astrobert_dir),
        device=device,
    )
    autoencoder = AutoencoderBundle.load(Path(autoencoder_dir), device=device)
    return predictor, autoencoder


def _load_reconstruction_reference(
    autoencoder_dir: Path,
    main_latent_dim: int,
) -> tuple[float, float] | None:
    configured = os.environ.get("ASTROCONCEPTS_AUTOENCODER_METRICS")
    metrics_path = (
        _resolve_path(configured)
        if configured
        else autoencoder_dir.parent.parent / "metrics" / "autoencoder_metrics.json"
    )
    if not metrics_path.is_file():
        return None

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    models = metrics.get("models")
    if not isinstance(models, dict):
        raise ValueError(f"Autoencoder metrics have an unsupported format: {metrics_path}")
    matching = [
        item for item in models.values()
        if isinstance(item, dict) and item.get("latent_dim") == main_latent_dim
    ]
    if len(matching) != 1 or not isinstance(matching[0].get("heldout_test"), dict):
        raise ValueError(
            "Could not identify held-out reconstruction statistics matching the saved autoencoder."
        )
    heldout = matching[0]["heldout_test"]
    return float(heldout["median_mse"]), float(heldout["p95_mse"])


def _analyze_paper(
    title: str,
    abstract: str,
    predictor: Any,
    autoencoder: Any,
    autoencoder_dir: Path,
) -> dict[str, Any]:
    text = combine_paper_text(title, abstract)
    scores = predictor.predict_scores([text])[0]
    concepts = ranked_predictions(scores, predictor.label_names, predictor.threshold)
    selected = set(concepts)
    selected_scores = {
        name: float(score)
        for name, score in zip(predictor.label_names, scores)
        if name in selected
    }
    autoencoder_outputs = autoencoder.transform_texts([text])
    projection = np.asarray(autoencoder_outputs["projection_2d"], dtype=float)
    reconstruction = float(autoencoder_outputs["reconstruction_mse_main"][0])
    if projection.shape != (1, 2) or not np.isfinite(projection).all():
        raise ValueError("The autoencoder returned an invalid 2D representation.")

    training_projection_path = autoencoder_dir / "projection_train_2d.npy"
    training_projection = None
    if training_projection_path.is_file():
        training_projection = np.load(training_projection_path, allow_pickle=False)
        if (training_projection.ndim != 2 or training_projection.shape[1] != 2
                or not np.isfinite(training_projection).all()):
            raise ValueError("The saved autoencoder training projection is invalid.")

    description = predictor.describe_input(text)
    return {
        "title": title.strip(),
        "partial_input": not title.strip() or not abstract.strip(),
        "text": text,
        "concepts": concepts,
        "prediction_details": prediction_detail_rows(text, concepts, selected_scores),
        "prediction_threshold": float(predictor.threshold),
        "predicted_label_count": int(np.count_nonzero(np.asarray(scores) >= predictor.threshold)),
        "projection": projection[0],
        "training_projection": training_projection,
        "reconstruction": reconstruction,
        "reference": _load_reconstruction_reference(
            autoencoder_dir,
            int(autoencoder.config["main_latent_dim"]),
        ),
        "input_truncated": bool(description.get("truncated", False)),
        "autoencoder_scope": autoencoder.config.get(
            "run_scope", autoencoder.config.get("scope", "unspecified")
        ),
    }


def _embedding_figure(training_projection: np.ndarray, paper_projection: np.ndarray):
    figure, axis = plt.subplots(figsize=(8, 5), facecolor="#101a2b")
    axis.set_facecolor("#101a2b")
    if len(training_projection):
        axis.scatter(
            training_projection[:, 0],
            training_projection[:, 1],
            s=10,
            alpha=0.2,
            color="#8ca4bc",
            linewidths=0,
            label="Reference papers",
            rasterized=True,
        )
    axis.scatter(
        [paper_projection[0]],
        [paper_projection[1]],
        s=240,
        marker="*",
        color="#ffb454",
        edgecolors="#fff4dd",
        linewidths=1.2,
        label="Submitted paper",
        zorder=3,
    )
    axis.set_xlabel("Learned representation dimension 1", color="#c6d3e2")
    axis.set_ylabel("Learned representation dimension 2", color="#c6d3e2")
    axis.tick_params(colors="#8296ad", labelbottom=False, labelleft=False, length=0)
    for spine in axis.spines.values():
        spine.set_color("#263a52")
    axis.grid(color="#263a52", linewidth=0.5, alpha=0.7)
    legend = axis.legend(frameon=False, loc="best")
    for label in legend.get_texts():
        label.set_color("#dce6f1")
    figure.tight_layout()
    return figure


def _reconstruction_figure(
    score: float,
    reference_median: float,
    reference_p95: float,
):
    figure, axis = plt.subplots(figsize=(8, 2.2), facecolor="#101a2b")
    axis.set_facecolor("#101a2b")
    upper = max(score, reference_p95, 1e-12) * 1.15
    axis.axvspan(0, reference_median, color="#1a9b8a", alpha=0.5, label="At or below median")
    if reference_p95 > reference_median:
        axis.axvspan(
            reference_median,
            reference_p95,
            color="#d6a53a",
            alpha=0.4,
            label="Typical held-out range",
        )
    axis.axvline(score, color="#ffb454", linewidth=3, label="Submitted paper")
    axis.set_xlim(0, upper)
    axis.set_yticks([])
    axis.set_xticks([])
    axis.set_xlabel("Reconstruction error (lower is better)", color="#c6d3e2")
    axis.tick_params(colors="#8296ad", length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    legend = axis.legend(frameon=False, loc="upper left", ncol=3, fontsize=8)
    for label in legend.get_texts():
        label.set_color("#dce6f1")
    figure.tight_layout()
    return figure


def _influence_figure(
    tokens: Sequence[dict[str, Any]],
    concept: str,
    method: str,
):
    influences = aggregate_token_influences(tokens)
    figure, axis = plt.subplots(
        figsize=(8, max(2.8, 0.42 * len(influences) + 1.4)),
        facecolor="#101a2b",
    )
    axis.set_facecolor("#101a2b")
    if influences:
        words, weights = zip(*influences)
        positions = np.arange(len(words))
        colors = ["#37b6a2" if weight >= 0 else "#e47f76" for weight in weights]
        axis.barh(positions, weights, color=colors, height=0.68)
        axis.set_yticks(positions, labels=words)
        axis.axvline(0, color="#dce6f1", linewidth=0.8, alpha=0.7)
        maximum = max(abs(weight) for weight in weights)
        if maximum:
            axis.set_xlim(-maximum * 1.15, maximum * 1.15)
        else:
            axis.set_xlim(-1, 1)
    else:
        axis.text(
            0.5,
            0.5,
            "No clear word-level signal surfaced.",
            ha="center",
            va="center",
            color="#dce6f1",
            transform=axis.transAxes,
        )
        axis.set_yticks([])
    axis.set_title(f"{method} view · {concept}", color="#f0f5fb", loc="left", pad=12)
    axis.set_xticks([])
    axis.tick_params(axis="y", colors="#dce6f1", length=0, labelsize=10)
    axis.tick_params(axis="x", length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.tight_layout()
    return figure


def _render_concept_cards(concepts: Sequence[str], limit: int = 6) -> None:
    visible = concepts[:limit]
    columns = st.columns(3)
    for index, concept in enumerate(visible):
        with columns[index % len(columns)]:
            st.markdown(
                '<div class="concept-card"><span>UAT CONCEPT</span>'
                f"<strong>{html.escape(concept)}</strong></div>",
                unsafe_allow_html=True,
            )
    remaining = concepts[limit:]
    if remaining:
        with st.expander("View additional predicted concepts"):
            st.markdown(" · ".join(html.escape(name) for name in remaining), unsafe_allow_html=True)


def _render_prediction_details(analysis: dict[str, Any]) -> None:
    st.markdown("#### Prediction details")
    if "prediction_details" not in analysis:
        st.info("Analyze the paper again to see prediction scores and keyword overlap.")
        return
    table_options = {}
    if "alt" in inspect.signature(st.dataframe).parameters:
        table_options["alt"] = (
            "Predicted astronomy concepts with AstroBERT scores and keyword overlap."
        )
    st.dataframe(
        pd.DataFrame(analysis["prediction_details"]),
        hide_index=True,
        column_config={"Score": st.column_config.NumberColumn(format="%.3f")},
        **table_options,
    )
    st.caption(
        f"Total predicted labels: {analysis['predicted_label_count']} | "
        f"Saved model threshold: {analysis['prediction_threshold']:.3f}."
    )
    if analysis["predicted_label_count"] == 0:
        st.info("No score met the threshold; the highest-scoring concept is shown as a fallback.")
    st.caption(
        "Scores are uncalibrated model outputs, not confidence guarantees. "
        "Keyword overlap is simulated from the submitted text; it is not "
        "LIME/SHAP attribution and does not change the prediction."
    )


def _render_results(analysis: dict[str, Any]) -> None:
    with st.chat_message("user"):
        st.markdown(f"**{analysis['title']}**" if analysis["title"] else "**Abstract only**")
        st.caption("Analyze this paper for Unified Astronomy Thesaurus concepts.")

    with st.chat_message("assistant", avatar="🌌"):
        if analysis.get("partial_input", False):
            st.info(
                "Only a title or an abstract was supplied. Predictions may be less reliable "
                "than when both are provided."
            )
        st.markdown("### Suggested UAT concepts")
        st.caption("Ranked model suggestions.")
        _render_concept_cards(analysis["concepts"])

        if analysis["input_truncated"]:
            st.info(
                "The submitted text is longer than the model's input window. "
                "AstroBERT may not use all of the submitted text."
            )

        _render_prediction_details(analysis)
        st.markdown("### How the autoencoder represents this paper")
        st.caption(
            "Top AstroBERT suggestions for this paper: "
            + ", ".join(analysis["concepts"][:3])
        )
        st.caption(
            "The autoencoder independently represents the same submitted text. "
            "The suggested concepts provide context; they do not determine the map "
            "position or reconstruction."
        )
        map_column, reconstruction_column = st.columns([1.2, 1])
        with map_column:
            st.markdown("**Position in the learned paper map**")
            training_projection = analysis["training_projection"]
            if training_projection is None:
                st.info("The saved reference map is unavailable for this autoencoder bundle.")
            else:
                figure = _embedding_figure(training_projection, analysis["projection"])
                plot_options = {}
                if "alt" in inspect.signature(st.pyplot).parameters:
                    plot_options["alt"] = (
                        "Submitted paper among reference embeddings; top AstroBERT suggestion: "
                        + analysis["concepts"][0]
                    )
                st.pyplot(figure, clear_figure=True, **plot_options)
                plt.close(figure)
                st.caption(
                    f"The star marks this paper (top suggestion: {analysis['concepts'][0]}) "
                    "among reference embeddings. "
                    "The axes are learned representation dimensions, not physical measurements."
                )
        with reconstruction_column:
            st.markdown("**Representation reconstruction**")
            reference = analysis["reference"]
            if reference is None:
                st.info(
                    "Held-out comparison statistics were not found, so no reconstruction "
                    "rating is shown."
                )
            else:
                median, p95 = reference
                heading, explanation, color = reconstruction_interpretation(
                    analysis["reconstruction"], median, p95
                )
                st.markdown(
                    f'<div class="fit-card" style="border-color:{color}">'
                    f"<strong>{html.escape(heading)}</strong><p>{html.escape(explanation)}</p></div>",
                    unsafe_allow_html=True,
                )
                figure = _reconstruction_figure(analysis["reconstruction"], median, p95)
                plot_options = {}
                if "alt" in inspect.signature(st.pyplot).parameters:
                    plot_options["alt"] = (
                        f"Submitted paper's reconstruction compared with held-out papers: {heading}."
                    )
                st.pyplot(figure, clear_figure=True, **plot_options)
                plt.close(figure)
                st.caption(
                    "This describes compression fit only. It is not a concept confidence, "
                    "novelty, quality, or scientific-correctness score."
                )

        if "smoke" in str(analysis["autoencoder_scope"]).lower():
            st.warning("The selected autoencoder is a smoke-test model, not a full-data model.")


def _render_explanation(
    target: str,
    methods: dict[str, Any],
) -> None:
    st.markdown(f"#### Why did the model suggest {target}?")
    st.caption(
        "Bars to the right support this model output; bars to the left weaken it. "
        "These are local explanations, not causal evidence."
    )
    lime_column, shap_column = st.columns(2)
    for column, method in ((lime_column, "lime"), (shap_column, "shap")):
        with column:
            explanation = methods.get(method)
            if explanation is None:
                st.info(f"{method.upper()} did not return an explanation.")
                continue
            figure = _influence_figure(explanation.get("tokens", []), target, method.upper())
            plot_options = {}
            if "alt" in inspect.signature(st.pyplot).parameters:
                plot_options["alt"] = (
                    f"{method.upper()} estimated word influences supporting or weakening {target}."
                )
            st.pyplot(figure, clear_figure=True, **plot_options)
            plt.close(figure)
            description = (
                "Local word perturbations show which terms support or weaken this concept."
                if method == "lime"
                else "Masked-word comparisons show how each text segment shifts this concept."
            )
            st.caption(description)


def main() -> None:
    st.set_page_config(
        page_title="AstroConcepts Paper Assistant",
        page_icon="🌌",
        layout="wide",
    )
    st.markdown(
        """
        <style>
        .stApp { background: #0b1422; color: #e7eef7; }
        .block-container { max-width: 1180px; padding-top: 2rem; }
        h1, h2, h3 { color: #f0f5fb; }
        [data-testid="stSidebar"] { background: #101a2b; }
        .hero-card {
            background: linear-gradient(120deg, #14253a, #173b4c);
            border: 1px solid #2d5264; border-radius: 20px;
            padding: 1.5rem 1.8rem; margin-bottom: 1rem;
        }
        .hero-kicker { color: #59c7b5; font-size: .78rem; font-weight: 700;
            letter-spacing: .12em; text-transform: uppercase; }
        .hero-card p { color: #c4d2e1; margin-bottom: 0; }
        .concept-card {
            min-height: 92px; background: #142338; border: 1px solid #2b425b;
            border-radius: 14px; padding: 1rem; margin: .25rem 0 .65rem;
        }
        .concept-card span { display: block; color: #70cfc0; font-size: .68rem;
            font-weight: 700; letter-spacing: .1em; margin-bottom: .45rem; }
        .concept-card strong { color: #f0f5fb; font-size: 1rem; }
        .fit-card { background: #142338; border-left: 4px solid;
            border-radius: 10px; padding: 1rem; margin: .5rem 0 1rem; }
        .fit-card strong { color: #f0f5fb; font-size: 1.1rem; }
        .fit-card p { color: #c4d2e1; margin: .4rem 0 0; }
        div.stButton > button {
            border: 0; border-radius: 10px; color: #061521;
            background: linear-gradient(90deg, #66d0bc, #8ed8ca);
            font-weight: 700; min-height: 2.8rem;
        }
        div.stButton > button:hover { color: #061521; border: 1px solid #d5fff5; }
        </style>
        <div class="hero-card">
          <div class="hero-kicker">AstroConcepts · Research assistant</div>
          <h1>From paper text to astronomy concepts</h1>
          <p>Share a title, an abstract, or both to see suggested UAT concepts, a learned
          representation view, and focused LIME/SHAP explanations.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### Local model setup")
        default_astrobert = os.environ.get(
            "ASTROCONCEPTS_ASTROBERT_DIR", "reports/models/best_astrobert"
        )
        default_autoencoder = os.environ.get(
            "ASTROCONCEPTS_AUTOENCODER_DIR", "reports/models/autoencoder"
        )
        astrobert_dir = st.text_input("AstroBERT checkpoint folder", default_astrobert)
        autoencoder_dir = st.text_input("Autoencoder bundle folder", default_autoencoder)
        device = st.selectbox(
            "Inference device",
            ("auto", "cpu", "cuda"),
            index=0,
            help="Auto uses CUDA when available and otherwise uses CPU.",
        )
        st.caption("Models load from local artifact folders; text is not written to report files.")

    paper_tab, comparison_tab = st.tabs(["Paper assistant", "Model comparison"])
    with paper_tab:
        _render_paper_assistant(astrobert_dir, autoencoder_dir, device)
    with comparison_tab:
        _render_model_comparison()


def _load_paper_example(name: str) -> None:
    title, abstract = PAPER_EXAMPLES[name]
    st.session_state["paper_title"] = title
    st.session_state["paper_abstract"] = abstract
    st.session_state.pop("paper_analysis", None)
    st.session_state.pop("paper_explanation", None)


def _render_paper_assistant(astrobert_dir: str, autoencoder_dir: str, device: str) -> None:
    st.caption("Load an example, or enter your own paper below.")
    example_columns = st.columns(len(PAPER_EXAMPLES))
    for column, name in zip(example_columns, PAPER_EXAMPLES):
        with column:
            st.button(f"Load {name} example", on_click=_load_paper_example, args=(name,))

    with st.form("paper_input"):
        st.caption("Enter a paper title, an abstract, or both.")
        title = st.text_input(
            "Paper title", key="paper_title", placeholder="e.g. Atmospheres of transiting exoplanets"
        )
        abstract = st.text_area(
            "Abstract",
            key="paper_abstract",
            height=190,
            placeholder="Paste the paper abstract here...",
        )
        button_options = (
            {"width": "stretch"}
            if "width" in inspect.signature(st.form_submit_button).parameters
            else {"use_container_width": True}
        )
        submitted = st.form_submit_button("Analyze paper", **button_options)

    if submitted:
        st.session_state.pop("paper_analysis", None)
        st.session_state.pop("paper_explanation", None)
        try:
            combine_paper_text(title, abstract)
        except ValueError as error:
            st.error(str(error))
            return
        try:
            resolved_astrobert = _resolve_path(astrobert_dir)
            resolved_autoencoder = _resolve_path(autoencoder_dir)
            with st.spinner("Reading the paper with AstroBERT and the autoencoder..."):
                predictor, autoencoder = _load_assets(
                    str(resolved_astrobert),
                    str(resolved_autoencoder),
                    device,
                )
                result = _analyze_paper(
                    title,
                    abstract,
                    predictor,
                    autoencoder,
                    resolved_autoencoder,
                )
            result.update({
                "astrobert_dir": str(resolved_astrobert),
                "autoencoder_dir": str(resolved_autoencoder),
                "device": device,
            })
            st.session_state["paper_analysis"] = result
        except (FileNotFoundError, ImportError, OSError, RuntimeError, ValueError) as error:
            st.error(f"Could not analyze this paper: {error}")
            st.info(
                "Check that both artifact folders contain the saved model files. "
                "The README describes the outputs produced by the full EC2 run."
            )

    analysis = st.session_state.get("paper_analysis")
    if analysis is None:
        st.chat_message("assistant", avatar="🌌").markdown(
            "Hello! Add a paper title, an abstract, or both above, and I will suggest UAT "
            "concepts with visual explanations."
        )
        return

    _render_results(analysis)
    with st.chat_message("assistant", avatar="🌌"):
        st.markdown("### Explore one concept")
        explainable_concepts = analysis["concepts"][:6]
        selected_concept = st.selectbox(
            "Choose a predicted concept",
            explainable_concepts,
            key="selected_explanation_concept",
        )
        explain_clicked = st.button("Explain with LIME and SHAP")
        if explain_clicked:
            try:
                with st.spinner(
                    "Comparing masked versions of the paper. Longer abstracts take more time..."
                ):
                    predictor, _ = _load_assets(
                        analysis["astrobert_dir"],
                        analysis["autoencoder_dir"],
                        analysis["device"],
                    )
                    from astroconcepts.explain import ExplanationConfig, explain_case

                    explanation = explain_case(
                        predictor,
                        text=analysis["text"],
                        methods=("lime", "shap"),
                        config=ExplanationConfig(
                            seed=42,
                            num_samples=96,
                            max_evals=129,
                            num_features=20,
                            batch_size=8,
                            deletion_k=0,
                        ),
                        labels=(selected_concept,),
                        case_id="streamlit_paper",
                    )
                st.session_state["paper_explanation"] = {
                    "concept": selected_concept,
                    "target": explanation["targets"][0],
                }
            except (FileNotFoundError, ImportError, OSError, RuntimeError, ValueError) as error:
                st.error(f"Could not generate the explanation: {error}")

        explanation_state = st.session_state.get("paper_explanation")
        if explanation_state and explanation_state["concept"] == selected_concept:
            _render_explanation(
                selected_concept,
                explanation_state["target"]["methods"],
            )
        else:
            st.caption("Choose a concept and generate its word-level explanation.")


if __name__ == "__main__":
    main()
