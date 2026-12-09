"""Real, model-agnostic LIME and SHAP explanations for AstroConcepts.

Optional explanation libraries, plotting, and model adapters are imported lazily.
Nothing in this module trains or changes a predictor. See docs/EXPLAINABILITY.md
for the different meanings of classifier, SVD, and reconstruction explanations.
"""
from __future__ import annotations

import base64
from collections import defaultdict
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import html
import importlib.metadata
import json
from pathlib import Path
import re
import sys
from typing import Any, Sequence
import warnings

import numpy as np


MASK_TOKEN = "[MASK]"


@dataclass(frozen=True)
class ExplanationConfig:
    seed: int = 42
    num_samples: int = 256
    max_evals: int = 256
    num_features: int = 20
    batch_size: int = 8
    deletion_k: int = 3

    def validate(self) -> None:
        if self.num_samples < 2:
            raise ValueError("LIME num_samples must be at least 2.")
        if self.max_evals < 1:
            raise ValueError("SHAP max_evals must be positive.")
        if self.num_features < 1 or self.batch_size < 1 or self.deletion_k < 0:
            raise ValueError("num_features/batch_size must be positive and deletion_k nonnegative.")


def token_spans(text: str) -> list[dict[str, Any]]:
    """Position-specific whitespace tokens; hyphens, formulae, and tags survive."""
    return [{"token_index": i, "token": m.group(), "start": m.start(), "end": m.end()}
            for i, m in enumerate(re.finditer(r"\S+", text))]


def mask_positions(text: str, spans: Sequence[dict], positions: Sequence[int],
                   replacement: str = MASK_TOKEN) -> str:
    """Replace token spans without normalizing the remaining source text."""
    selected = set(int(i) for i in positions)
    chunks, last = [], 0
    for item in spans:
        start, end = item.get("start"), item.get("end")
        if item["token_index"] not in selected or start is None or end is None:
            continue
        chunks.extend((text[last:start], replacement))
        last = end
    chunks.append(text[last:])
    return "".join(chunks)


class CachedScores:
    """Deduplicate perturbations and limit batches reaching the frozen model."""

    def __init__(self, predictor: Any, batch_size: int = 8):
        self.predictor = predictor
        self.batch_size = int(batch_size)
        self.cache: dict[str, np.ndarray] = {}
        self.requested_rows = 0
        self.evaluated_rows = 0
        self.model_calls = 0
        self.names = list(predictor.label_names)
        self.task = getattr(predictor, "task", "classification")
        if self.task not in {"classification", "regression"}:
            raise ValueError(f"Unsupported prediction task: {self.task}")

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        texts = [str(t) for t in texts]
        self.requested_rows += len(texts)
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        predict = getattr(self.predictor, "predict_scores", None)
        if predict is None:
            predict = self.predictor.predict_proba
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start:start + self.batch_size]
            values = np.asarray(predict(batch), dtype=float)
            if values.ndim == 1 and len(self.names) == 1:
                values = values[:, None]
            if values.shape != (len(batch), len(self.names)):
                raise ValueError(f"Predictor returned {values.shape}; expected "
                                 f"({len(batch)}, {len(self.names)}).")
            if not np.isfinite(values).all():
                raise ValueError("Predictor returned non-finite scores.")
            if self.task == "classification" and ((values < -1e-7) | (values > 1 + 1e-7)).any():
                raise ValueError("Classification explanation requires probabilities in [0, 1].")
            for t, row in zip(batch, values):
                self.cache[t] = row.copy()
            self.evaluated_rows += len(batch)
            self.model_calls += 1
        return np.vstack([self.cache[t] for t in texts]) if texts else np.empty((0, len(self.names)))


def select_targets(scores: np.ndarray, names: Sequence[str], *, task: str = "classification",
                   labels: Sequence[str] | None = None,
                   label_indices: Sequence[int] | None = None,
                   top_labels: int = 1) -> list[int]:
    if labels and label_indices:
        raise ValueError("Choose label names or label indices, not both.")
    if labels:
        lookup = {name: i for i, name in enumerate(names)}
        missing = [name for name in labels if name not in lookup]
        if missing:
            raise ValueError(f"Unknown target names: {missing}. Names must match the checkpoint label list.")
        result = [lookup[name] for name in labels]
    elif label_indices:
        result = [int(i) for i in label_indices]
        if any(i < 0 or i >= len(names) for i in result):
            raise ValueError(f"Target indices must be between 0 and {len(names) - 1}.")
    else:
        if top_labels < 1:
            raise ValueError("top_labels must be at least one.")
        order = np.abs(scores) if task == "regression" else scores
        result = np.argsort(-order, kind="stable")[:min(top_labels, len(names))].tolist()
    return list(dict.fromkeys(result))


def _require(module: str, package: str | None = None):
    try:
        return __import__(module, fromlist=["*"])
    except ImportError as exc:
        raise RuntimeError(f"{module} is required for this method. Install it with "
                           f"`python -m pip install {package or module.split('.')[0]}`.") from exc
    except (TypeError, AttributeError, RuntimeError) as exc:
        raise RuntimeError(f"{module} could not be imported: {exc}. Check the installed "
                           "library and NumPy versions for compatibility; use the project's "
                           "documented dependency versions. No substitute explainer was used.") from exc


def _version(package: str) -> str:
    module = sys.modules.get(package)
    runtime_version = getattr(module, "__version__", None)
    if runtime_version is not None:
        return str(runtime_version)
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _weights(spans: Sequence[dict], mapping: dict[int, float]) -> list[dict]:
    return [{**s, "weight": float(mapping.get(s["token_index"], 0.0)),
             "selected_in_surrogate": s["token_index"] in mapping} for s in spans]


def _lime(text: str, target: int, scores: CachedScores,
          config: ExplanationConfig) -> dict:
    spans = token_spans(text)
    n_features = min(config.num_features, len(spans))
    if scores.task == "classification":
        lime_text = _require("lime.lime_text", "lime")
        explainer = lime_text.LimeTextExplainer(
            class_names=["target absent", scores.names[target]], split_expression=r"\s+",
            bow=False, mask_string=MASK_TOKEN, random_state=config.seed)

        def binary_probabilities(texts):
            p = scores(texts)[:, target]
            return np.column_stack((1.0 - p, p))

        explanation = explainer.explain_instance(
            text, binary_probabilities, labels=(1,), num_features=n_features,
            num_samples=config.num_samples)
        implementation = "lime.lime_text.LimeTextExplainer (position-specific binary target)"
    else:
        # Upstream LimeTextExplainer is classification-only. Use the genuine
        # regression implementation on interpretable binary text-presence masks.
        lime_tabular = _require("lime.lime_tabular", "lime")
        count = len(spans)
        explainer = lime_tabular.LimeTabularExplainer(
            training_data=np.vstack((np.zeros(count), np.ones(count))),
            mode="regression", feature_names=[f"token_{i}" for i in range(count)],
            categorical_features=list(range(count)),
            categorical_names={i: ["masked", "present"] for i in range(count)},
            discretize_continuous=False, random_state=config.seed)

        def regression_scores(masks):
            texts = [mask_positions(text, spans, np.flatnonzero(np.asarray(row) < 0.5))
                     for row in masks]
            return scores(texts)[:, target]

        explanation = explainer.explain_instance(
            np.ones(count), regression_scores, num_features=n_features,
            num_samples=config.num_samples)
        implementation = "lime.lime_tabular.LimeTabularExplainer (regression on text-presence masks)"
    mapping = {int(i): float(weight) for i, weight in explanation.local_exp[1]}
    predicted = float(np.asarray(explanation.local_pred).reshape(-1)[0])
    original = float(scores([text])[0, target])
    intercept = float(explanation.intercept[1])
    return {
        "method": "lime", "implementation": implementation, "library_version": _version("lime"),
        "mask_token": MASK_TOKEN, "tokenization": "position-specific whitespace tokens",
        "num_samples": config.num_samples, "num_features_selected": len(mapping),
        "intercept": intercept, "local_prediction": predicted,
        "original_score": original, "local_prediction_error": predicted - original,
        "local_prediction_absolute_error": abs(predicted - original),
        "local_weighted_r2": float(explanation.score),
        "fit_note": "Weighted in-neighborhood surrogate fit, not held-out predictive accuracy.",
        "tokens": _weights(spans, mapping),
    }


def _segment_spans(text: str, segments: Sequence[str]) -> list[dict]:
    """Recover exact spans from SHAP's displayed text segments, including spaces."""
    spans, cursor = [], 0
    for i, raw in enumerate(segments):
        token = str(raw)
        start = text.find(token, cursor) if token else cursor
        if start < 0:
            # Never invent offsets if a tokenizer changes source representation.
            spans.append({"token_index": i, "token": token, "start": None, "end": None})
        else:
            end = start + len(token)
            spans.append({"token_index": i, "token": token, "start": start, "end": end})
            cursor = end
    return spans


def _shap(text: str, targets: Sequence[int], scores: CachedScores,
          config: ExplanationConfig) -> dict[int, dict]:
    shap = _require("shap")
    # Text's whitespace tokenizer stores separators with the preceding segment.
    # An unpadded mask would join the next word ("[MASK]noise"), accidentally
    # perturbing two features at once. Padding preserves word boundaries.
    masker = shap.maskers.Text(r"\s+", mask_token=f" {MASK_TOKEN} ", collapse_mask_token=False)
    segments, _ = masker.token_segments(text)
    count = len(segments)
    minimum = 2 * count + 1
    budget = max(config.max_evals, minimum)
    if budget != config.max_evals:
        warnings.warn(f"SHAP needs at least 2 × {count} + 1 = {minimum} evaluations for "
                      f"this text; raising max_evals from {config.max_evals} to {budget}.",
                      RuntimeWarning, stacklevel=2)

    def target_scores(texts):
        return scores(texts)[:, list(targets)]

    explainer = shap.Explainer(target_scores, masker=masker, algorithm="permutation",
                               output_names=[scores.names[i] for i in targets], seed=config.seed)
    explanation = explainer([text], max_evals=budget, batch_size=config.batch_size,
                            silent=True)
    values = np.asarray(explanation.values, dtype=float)[0]
    if values.ndim == 1:
        values = values[:, None]
    bases = np.asarray(explanation.base_values, dtype=float).reshape(1, -1)[0]
    if values.shape != (count, len(targets)):
        raise RuntimeError(f"Unexpected SHAP output shape {values.shape}; expected {(count, len(targets))}.")
    spans = _segment_spans(text, segments)
    original = scores([text])[0]
    result = {}
    for output, target in enumerate(targets):
        weighted = [{**span, "weight": float(values[i, output])} for i, span in enumerate(spans)]
        total = float(values[:, output].sum())
        base = float(bases[output])
        result[target] = {
            "method": "shap", "implementation": "shap.Explainer / permutation / text masker",
            "library_version": _version("shap"), "mask_token": MASK_TOKEN,
            "masker_mask_string": f" {MASK_TOKEN} ",
            "tokenization": "position-specific whitespace text masker",
            "requested_max_evals": config.max_evals, "effective_max_evals": budget,
            "minimum_evals": minimum, "token_count": count,
            "base_value": base, "sum_attributions": total, "base_plus_sum": base + total,
            "original_score": float(original[target]),
            "additivity_residual": float(original[target] - base - total),
            "baseline_note": "The same text with all masker tokens replaced by [MASK].",
            "additivity_note": "An accounting check; does not establish faithfulness or model correctness.",
            "tokens": weighted,
        }
    return result


def _deletion(text: str, target: int, tokens: Sequence[dict], scores: CachedScores,
              config: ExplanationConfig) -> dict:
    eligible = [t for t in tokens if t["weight"] > 0 and t["start"] is not None
                and str(t["token"]).strip()]
    eligible.sort(key=lambda t: (-t["weight"], t["token_index"]))
    selected = eligible[:config.deletion_k]
    if not selected:
        return {"status": "not_applicable", "reason": "No positive-weight tokens selected, or deletion_k=0."}
    positions = [t["token_index"] for t in selected]
    candidates = [t["token_index"] for t in tokens if t["start"] is not None and str(t["token"]).strip()]
    rng = np.random.default_rng(config.seed)
    random_positions = sorted(rng.choice(candidates, size=len(positions), replace=False).tolist())
    deleted = mask_positions(text, tokens, positions, replacement="")
    random_deleted = mask_positions(text, tokens, random_positions, replacement="")
    before, after, random_after = scores([text, deleted, random_deleted])[:, target]
    return {"status": "computed", "removed_token_indices": positions,
            "removed_tokens": [t["token"] for t in selected], "k": len(positions),
            "original_score": float(before), "score_after_deletion": float(after),
            "score_drop": float(before - after),
            "random_removed_token_indices": random_positions,
            "random_score_after_deletion": float(random_after),
            "random_score_drop": float(before - random_after),
            "note": "Descriptive single-case perturbation check with one seeded random comparator; "
                    "not a causal effect, significance test, or proof of faithfulness. "
                    "Deletion can change grammar and model truncation."}


def explain_case(predictor: Any, text: str, *, methods: Sequence[str] = ("lime", "shap"),
                 config: ExplanationConfig | None = None, labels: Sequence[str] | None = None,
                 label_indices: Sequence[int] | None = None, top_labels: int = 1,
                 case_id: str = "custom", source: dict | None = None,
                 true_labels: Sequence[str] | None = None) -> dict:
    """Explain frozen classifier probabilities or named scalar regression scores."""
    config = config or ExplanationConfig()
    config.validate()
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Explanation text must contain at least one non-whitespace token.")
    methods = list(dict.fromkeys(str(m).lower() for m in methods))
    if not methods or set(methods) - {"lime", "shap"}:
        raise ValueError("Methods must be lime and/or shap.")
    scores = CachedScores(predictor, config.batch_size)
    original = scores([text])[0]
    targets = select_targets(original, scores.names, task=scores.task, labels=labels,
                             label_indices=label_indices, top_labels=top_labels)
    metadata = getattr(predictor, "metadata", {}) or {}
    if hasattr(predictor, "describe_input"):
        input_info = predictor.describe_input(text)
    else:
        input_info = {"input_characters": len(text), "whitespace_tokens": len(token_spans(text)),
                      "truncated": None,
                      "note": "Predictor supplies no token-count API; truncation status is unknown.",
                      "model_metadata": {k: metadata[k] for k in ("max_length", "max_len", "tokenization")
                                         if k in metadata}}
    units = "probability" if scores.task == "classification" else metadata.get("score_units", "model score")
    results = {i: {} for i in targets}
    if "lime" in methods:
        for target in targets:
            results[target]["lime"] = _lime(text, target, scores, config)
    if "shap" in methods:
        for target, item in _shap(text, targets, scores, config).items():
            results[target]["shap"] = item
    target_records = []
    for target in targets:
        for item in results[target].values():
            item["units"] = units
            item["deletion_diagnostic"] = _deletion(text, target, item["tokens"], scores, config)
        record = {"index": target, "name": scores.names[target], "score": float(original[target]),
                  "units": units, "methods": results[target]}
        if scores.task == "classification":
            threshold = float(getattr(predictor, "threshold", 0.5))
            record.update({"threshold": threshold, "meets_threshold": bool(original[target] >= threshold),
                           "in_recorded_ground_truth": None if true_labels is None else scores.names[target] in true_labels})
        target_records.append(record)
    return {"schema_version": "1.0", "case_id": case_id,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "model": predictor.model_name, "task": scores.task, "source": source or {"type": "custom_text"},
            "text": text, "true_labels": list(true_labels) if true_labels is not None else None,
            "predictor_metadata": metadata, "input_info": input_info,
            "selection": {"rule": "explicit" if labels or label_indices else
                          ("largest_absolute_score" if scores.task == "regression" else "highest_probability"),
                          "top_labels": top_labels},
            "config": asdict(config), "targets": target_records,
            "prediction_work": {"requested_rows": scores.requested_rows,
                                "unique_texts_evaluated": scores.evaluated_rows,
                                "model_batch_calls": scores.model_calls},
            "interpretation": "Local input influence for this frozen model and masking scheme; "
                              "not causal importance, scientific truth, or interaction values."}


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._") or "case"


def _plot_tokens(tokens: Sequence[dict], title: str, path: Path, units: str,
                 absolute: bool = False) -> None:
    matplotlib = _require("matplotlib")
    matplotlib.use("Agg")
    pyplot = _require("matplotlib.pyplot", "matplotlib")
    selected = sorted(tokens, key=lambda t: abs(t["weight"]), reverse=True)[:15][::-1]
    fig, ax = pyplot.subplots(figsize=(9, max(3, len(selected) * 0.32 + 1.7)))
    y = np.arange(len(selected))
    vals = [t["weight"] for t in selected]
    ax.barh(y, vals, color=["#087F8C" if v >= 0 else "#B4485C" for v in vals])
    labels = [t["token"].strip()[:48] if absolute else f'{t["token_index"]}: {t["token"].strip()[:48]}'
              for t in selected]
    ax.set_yticks(y, labels, fontsize=9)
    ax.axvline(0, color="#526174", linewidth=0.8)
    ax.set_xlabel(f"{'Mean absolute' if absolute else 'Signed'} influence ({units})")
    ax.set_title(title, loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    pyplot.close(fig)


def _image_tag(path: Path, alt: str) -> str:
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<img alt="{html.escape(alt, quote=True)}" src="data:image/png;base64,{payload}"/>'


def save_explanation_report(cases: Sequence[dict], output_dir: str | Path) -> dict[str, str]:
    """Write portable JSON/CSV/PNG artifacts and a self-contained escaped HTML page."""
    if not cases:
        raise ValueError("No explanation cases to save.")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_rows, html_sections = [], []
    aggregates: dict[tuple, list[dict]] = defaultdict(list)
    artifact_names = []
    used = set()
    for case in cases:
        stem = _slug(f'{case["model"]}_{case["case_id"]}')
        if stem in used:
            raise ValueError(f"Duplicate model/case identifier in report: {stem}")
        used.add(stem)
        json_path = out / f"{stem}.json"
        json_path.write_text(json.dumps(_jsonable(case), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        artifact_names.append(json_path.name)
        heading = f'{case["model"]} · {case["case_id"]}'
        model_metadata = case.get("predictor_metadata") or {}
        scope = str(model_metadata.get("scope", model_metadata.get("run_scope", "unspecified")))
        section = [f'<section><h2>{html.escape(heading)}</h2>',
                   f'<p>Task: <strong>{html.escape(case["task"])}</strong>. '
                   f'Source: {html.escape(json.dumps(case["source"], ensure_ascii=False))}</p>',
                   f'<p>Model artifact scope: <strong>{html.escape(scope)}</strong>.</p>',
                   f'<details><summary>Source text and input limits</summary><pre>{html.escape(case["text"])}</pre>'
                   f'<pre>{html.escape(json.dumps(_jsonable(case["input_info"]), indent=2))}</pre></details>']
        if "smoke" in scope.lower() or model_metadata.get("smoke_test"):
            section.append('<p class="note"><strong>Smoke-test model: these examples verify that the '
                           'pipeline works. They are not benchmark results or evidence of model quality.</strong></p>')
        if "main_latent_dim" in model_metadata:
            section.append(f'<p>Saved main autoencoder dimension: <strong>{html.escape(str(model_metadata["main_latent_dim"]))}</strong>. '
                           'The adapter name is stable; the artifact supplies the actual dimension.</p>')
        section.append('<details><summary>Model artifact provenance</summary><pre>'
                       + html.escape(json.dumps(_jsonable(model_metadata), indent=2, ensure_ascii=False))
                       + '</pre></details>')
        for target in case["targets"]:
            section.append(f'<h3>{html.escape(target["name"])} · score {target["score"]:.6f} '
                           f'({html.escape(target["units"])})</h3>')
            for method, explanation in target["methods"].items():
                png = out / f'{stem}_target{target["index"]}_{method}.png'
                _plot_tokens(explanation["tokens"], f'{method.upper()} · {target["name"]}', png, target["units"])
                artifact_names.append(png.name)
                section.append(_image_tag(png, f'{method.upper()} signed token influences'))
                if method == "lime":
                    section.append(f'<p>LIME local weighted R²: <strong>{explanation["local_weighted_r2"]:.4f}</strong>; '
                                   f'absolute local prediction error: {explanation["local_prediction_absolute_error"]:.6g}. '
                                   'This measures the local surrogate fit.</p>')
                else:
                    section.append(f'<p>SHAP base {explanation["base_value"]:.6f} + sum '
                                   f'{explanation["sum_attributions"]:.6f} = {explanation["base_plus_sum"]:.6f}; '
                                   f'additivity residual {explanation["additivity_residual"]:.3g}. '
                                   'Additivity is an accounting check, not a fidelity score.</p>')
                diagnostic = explanation["deletion_diagnostic"]
                if diagnostic["status"] == "computed":
                    section.append(f'<p>Deleting {diagnostic["k"]} supporting tokens changes the score by '
                                   f'{-diagnostic["score_drop"]:+.6f}; one seeded random deletion changes it by '
                                   f'{-diagnostic["random_score_drop"]:+.6f}. This descriptive check is not causal evidence.</p>')
                section.append('<details><summary>Signed token table</summary><table><thead><tr>'
                               '<th>Position</th><th>Token</th><th>Weight</th><th>Source span</th></tr></thead><tbody>')
                for token in explanation["tokens"]:
                    row = {"model": case["model"], "case_id": case["case_id"], "task": case["task"],
                           "target_index": target["index"], "target": target["name"], "method": method,
                           "units": target["units"], **{k: token.get(k) for k in ("token_index", "token", "start", "end", "weight")}}
                    all_rows.append(row)
                    section.append(f'<tr><td>{token["token_index"]}</td><td>{html.escape(token["token"])}</td>'
                                   f'<td>{token["weight"]:+.7f}</td><td>{token["start"]}:{token["end"]}</td></tr>')
                section.append('</tbody></table></details>')
                aggregates[(case["model"], target["name"], method, target["units"])].append(
                    {"case_id": case["case_id"], "tokens": explanation["tokens"]})
        section.append('</section>')
        html_sections.append("\n".join(section))
    csv_path = out / "token_influences.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    aggregate_rows = []
    aggregate_sections = []
    for index, (key, group) in enumerate(aggregates.items()):
        model, target, method, units = key
        total = defaultdict(float)
        for item in group:
            for token in item["tokens"]:
                total[token["token"].strip()] += abs(token["weight"])
        plot_items = []
        for token, value in sorted(total.items(), key=lambda item: -item[1]):
            aggregate_rows.append({"model": model, "target": target, "method": method,
                                   "units": units, "token": token, "mean_absolute_influence": value / len(group),
                                   "n_explained_cases": len(group),
                                   "case_ids": " | ".join(item["case_id"] for item in group)})
            plot_items.append({"token_index": len(plot_items), "token": token, "weight": value / len(group)})
        png = out / f"aggregate_{index}_{_slug(model)}_{method}.png"
        _plot_tokens(plot_items, f'{method.upper()} · {model} · {target}\nMean absolute influence over {len(group)} named cases', png, units, absolute=True)
        artifact_names.append(png.name)
        aggregate_sections.append(f'<h3>{html.escape(model)} · {html.escape(target)} · {method.upper()}</h3>'
                                  f'<p>Cases: {html.escape(", ".join(item["case_id"] for item in group))}</p>'
                                  + _image_tag(png, "Mean absolute influence in the explicitly selected cases"))
    aggregate_path = out / "aggregate_mean_absolute_influence.csv"
    with aggregate_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(aggregate_rows[0]))
        writer.writeheader()
        writer.writerows(aggregate_rows)
    page = '''<!doctype html><html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>AstroConcepts · LIME and SHAP</title><style>
body{font:16px/1.6 system-ui,sans-serif;color:#17283f;background:#f3f6fa;margin:0}
main{max-width:1100px;margin:auto;padding:32px}h1,h2,h3{line-height:1.25}
h1{font-size:34px}section,.intro{background:white;padding:26px;margin:22px 0;border-radius:12px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f7fa;padding:16px;font-size:14px}
img{max-width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:13px}
td,th{text-align:left;padding:6px;border-bottom:1px solid #dbe3ec;overflow-wrap:anywhere}
summary{cursor:pointer;color:#087f8c;font-weight:600}details{margin:15px 0}
.note{border-left:4px solid #087f8c;padding-left:18px}
</style></head><body><main><h1>AstroConcepts · Local model explanations</h1>
<div class="intro"><p>Actual LIME and SHAP explanations of frozen model outputs.
Teal contributions raise the selected output; red contributions lower it.</p>
<p class="note">Classifier explanations use probability units. SVD and autoencoder explanations describe
representation components or reconstruction error, not astronomy concept decisions. None of these
attributions establish causal relationships, scientific correctness, or token interactions.</p>
<p>LIME reports local surrogate fit. SHAP reports its baseline and additivity residual. These diagnostics
answer different questions. Masked texts can be outside the training distribution.</p></div>'''
    page += "\n".join(html_sections)
    page += '<section><h2>Selected-sample aggregate</h2><p>Mean absolute influences for the named cases only, grouped by model, target, method, and units. Repeated occurrences are summed within each case; absent tokens contribute zero. This is not a population importance estimate or an interaction analysis.</p>'
    page += "\n".join(aggregate_sections) + '</section></main></body></html>'
    html_path = out / "index.html"
    html_path.write_text(page, encoding="utf-8")
    manifest = {"schema_version": "1.0", "case_count": len(cases),
                "case_ids": [{"model": case["model"], "case_id": case["case_id"]} for case in cases],
                "files": artifact_names + [csv_path.name, aggregate_path.name, html_path.name]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"html": str(html_path.resolve()), "tokens_csv": str(csv_path.resolve()),
            "aggregate_csv": str(aggregate_path.resolve()), "manifest": str((out / "manifest.json").resolve())}
