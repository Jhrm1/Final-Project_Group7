"""Portable, batched prediction adapters used by inference and explanations.

Classification adapters return independent sigmoid/one-vs-rest probabilities.
Representation adapters return regression scores (SVD coordinates or reconstruction
MSE). Explanations always query a frozen predictor; they never train a classifier.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parents[2]
ALIASES = {
    "nb": "naive_bayes", "naive-bayes": "naive_bayes",
    "lr": "logistic_regression", "logistic-regression": "logistic_regression",
    "bilstm": "lstm", "bigru": "gru", "bert": "astrobert",
    "autoencoder": "autoencoder_32d", "ae": "autoencoder_32d",
}
MODEL_NAMES = ("naive_bayes", "logistic_regression", "lstm", "gru", "astrobert",
               "svd", "autoencoder_2d", "autoencoder_32d")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _texts(texts: Sequence[str]) -> list[str]:
    if isinstance(texts, str):
        raise TypeError("Pass a sequence of texts, for example [text], not one string.")
    values = list(texts)
    if not all(isinstance(value, str) for value in values):
        raise TypeError("Every input must be a string.")
    return values


def _device(name: str):
    import torch
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable. Use --device cpu.")
    return torch.device(name)


class Predictor:
    task = "classification"

    def __init__(self, model_name, label_names, threshold=0.5, metadata=None):
        self.model_name = model_name
        self.label_names = [str(name) for name in label_names]
        self.output_names = self.label_names
        self.threshold = float(threshold)
        self.metadata = dict(metadata or {})
        if not self.label_names or len(set(self.label_names)) != len(self.label_names):
            raise ValueError("Output names must be nonempty and unique.")

    def predict_scores(self, texts):
        raise NotImplementedError

    def predict_proba(self, texts):
        if self.task != "classification":
            raise TypeError("This adapter predicts regression scores, not probabilities.")
        return self.predict_scores(texts)

    def predict(self, texts):
        scores = self.predict_scores(texts)
        if self.task != "classification":
            return scores
        selected = scores >= self.threshold
        empty = ~selected.any(axis=1)
        if empty.any():
            selected[empty, scores[empty].argmax(axis=1)] = True
        return selected.astype(np.int8)

    def _validate(self, scores, count):
        scores = np.asarray(scores, dtype=np.float64)
        if scores.shape != (count, len(self.label_names)):
            raise ValueError(f"Unexpected output shape {scores.shape}; expected "
                             f"{(count, len(self.label_names))}.")
        if not np.isfinite(scores).all():
            raise ValueError("Predictor returned a non-finite score.")
        if self.task == "classification" and ((scores < 0).any() or (scores > 1).any()):
            raise ValueError("Classification scores must be probabilities in [0, 1].")
        return scores

    def describe_input(self, text):
        return {"input_tokens": len(text.split()), "max_tokens": None,
                "truncated": False, "tokenization": self.metadata.get("tokenization"),
                "truncation_note": "No sequence-length truncation; fitted vocabulary still limits features."}


class SklearnPredictor(Predictor):
    def __init__(self, path, model_name, batch_size=32):
        import joblib
        path = Path(path)
        bundle = joblib.load(path)
        required = {"pipeline", "label_names", "threshold"}
        if not isinstance(bundle, dict) or not required <= bundle.keys():
            raise ValueError("Unsupported baseline bundle. Regenerate it with scripts/02_baseline_nb_lr.py.")
        if bundle.get("model_name") != model_name:
            raise ValueError(f"Requested {model_name}, but this bundle identifies {bundle.get('model_name')!r}.")
        metadata = dict(bundle.get("metadata", {}))
        metadata.update({"artifact": str(path.resolve()), "artifact_sha256": file_sha256(path),
                         "max_length": None, "tokenization": "scikit-learn TF-IDF word unigrams and bigrams"})
        super().__init__(model_name, bundle["label_names"], bundle["threshold"], metadata)
        self.pipeline = bundle["pipeline"]
        self.batch_size = batch_size

    def predict_scores(self, texts):
        values = _texts(texts)
        if not values:
            return np.empty((0, len(self.label_names)))
        blocks = [self.pipeline.predict_proba(values[start:start + self.batch_size])
                  for start in range(0, len(values), self.batch_size)]
        return self._validate(np.vstack(blocks), len(values))


class RNNPredictor(Predictor):
    def __init__(self, path, model_name, batch_size=16, device="auto"):
        from astroconcepts.rnn import load_checkpoint
        self.device = _device(device)
        self.model, checkpoint = load_checkpoint(Path(path), device=str(self.device))
        settings = checkpoint["model_settings"]
        if settings["rnn_type"] != model_name:
            raise ValueError(f"Requested {model_name}, checkpoint is {settings['rnn_type']}.")
        self.vocab = checkpoint["vocab"]
        self.max_length = int(checkpoint.get("max_len", 256))
        self.batch_size = batch_size
        metadata = {"artifact": str(Path(path).resolve()), "artifact_sha256": file_sha256(path),
                    "max_length": self.max_length, "tokenization": "lowercase whitespace words",
                    "model_settings": settings, "device": str(self.device),
                    "split_sha256": checkpoint.get("split_sha256"),
                    "scope": checkpoint.get("provenance", {}).get("run_scope", checkpoint.get("provenance", {}).get("scope", "unspecified")),
                    "smoke_test": bool(checkpoint.get("is_smoke_run", False) or checkpoint.get("config", {}).get("smoke_batches"))}
        super().__init__(model_name, checkpoint["classes"], checkpoint["threshold"], metadata)
        self.model.eval()

    def predict_scores(self, texts):
        import torch
        values = _texts(texts)
        if not values:
            return np.empty((0, len(self.label_names)))
        result = []
        with torch.inference_mode():
            for start in range(0, len(values), self.batch_size):
                rows = []
                for text in values[start:start + self.batch_size]:
                    ids = [self.vocab.get(token, self.vocab["<unk>"])
                           for token in text.lower().split()[:self.max_length]]
                    rows.append(ids + [self.vocab["<pad>"]] * (self.max_length - len(ids)))
                tokens = torch.tensor(rows, dtype=torch.long, device=self.device)
                result.append(torch.sigmoid(self.model(tokens)).cpu().numpy())
        return self._validate(np.vstack(result), len(values))

    def describe_input(self, text):
        count = len(text.lower().split())
        return {"input_tokens": count, "max_tokens": self.max_length,
                "truncated": count > self.max_length, "tokenization": "lowercase whitespace words",
                "truncation_note": "Each perturbed input is independently truncated to the saved word limit; deletion may bring later words into view."}


class AstroBertPredictor(Predictor):
    def __init__(self, path, project_dir, batch_size=8, device="auto"):
        import torch
        from transformers import AutoModel, AutoTokenizer
        path = Path(path)
        self.device = _device(device)
        self.encoder = AutoModel.from_pretrained(path, local_files_only=True).to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        head = torch.load(path / "classifier_head.pt", map_location="cpu", weights_only=True)
        self.classifier = torch.nn.Linear(int(head["classifier_in_features"]),
                                          int(head["classifier_out_features"]))
        self.classifier.load_state_dict(head["classifier_state_dict"])
        self.classifier = self.classifier.to(self.device).eval()
        labels = json.loads((path / "label_list.json").read_text(encoding="utf-8"))
        if self.classifier.out_features != len(labels):
            raise ValueError("Saved AstroBERT head and label mapping disagree.")
        if self.classifier.in_features != self.encoder.config.hidden_size:
            raise ValueError("Saved AstroBERT head and encoder hidden dimensions disagree.")
        manifest = path / "inference_config.json"
        if manifest.exists():
            config = json.loads(manifest.read_text(encoding="utf-8"))
            threshold = config["threshold"]
        else:
            original_path = Path(project_dir) / "reports/models/best_astrobert"
            if path.resolve() != original_path.resolve():
                raise FileNotFoundError("Custom AstroBERT directories must include their own inference_config.json with threshold, max_length and scope; the original experiment's threshold cannot be inferred for them.")
            metrics = Path(project_dir) / "reports" / "metrics" / "bert_metrics.json"
            if not metrics.exists():
                raise FileNotFoundError("AstroBERT threshold metadata is missing. Supply inference_config.json or the original bert_metrics.json.")
            report = json.loads(metrics.read_text(encoding="utf-8"))
            config = {"max_length": report.get("settings", {}).get("max_len", 512),
                      "scope": "legacy checkpoint with original project metrics; verify its training provenance"}
            threshold = report["model"]["threshold"]
        self.max_length = int(config.get("max_length", 512))
        if self.max_length > self.encoder.config.max_position_embeddings:
            raise ValueError("Inference maximum length exceeds the saved encoder capacity.")
        self.batch_size = batch_size
        metadata = {"artifact": str(path.resolve()), "max_length": self.max_length,
                    "tokenization": "saved AstroBERT subword tokenizer (case preserved)",
                    "encoder_sha256": file_sha256(path / "model.safetensors"),
                    "head_sha256": file_sha256(path / "classifier_head.pt"),
                    "device": str(self.device), "scope": config.get("scope", "unspecified saved classifier"),
                    "score_units": "uncalibrated independent sigmoid probability"}
        super().__init__("astrobert", labels, threshold, metadata)

    def predict_scores(self, texts):
        import torch
        values = _texts(texts)
        if not values:
            return np.empty((0, len(self.label_names)))
        result = []
        with torch.inference_mode():
            for start in range(0, len(values), self.batch_size):
                batch = self.tokenizer(values[start:start + self.batch_size], padding=True,
                                       truncation=True, max_length=self.max_length,
                                       return_tensors="pt")
                hidden = self.encoder(input_ids=batch["input_ids"].to(self.device),
                                      attention_mask=batch["attention_mask"].to(self.device))
                logits = self.classifier(hidden.last_hidden_state[:, 0, :])
                result.append(torch.sigmoid(logits.float()).cpu().numpy())
        return self._validate(np.vstack(result), len(values))

    def describe_input(self, text):
        count = len(self.tokenizer(text, truncation=False, add_special_tokens=True)["input_ids"])
        return {"input_tokens": count, "max_tokens": self.max_length,
                "truncated": count > self.max_length, "tokenization": "saved AstroBERT subwords including special tokens",
                "truncation_note": "Each perturbed input is independently tokenized and truncated; text beyond the original limit can enter when earlier words are removed."}


class RepresentationPredictor(Predictor):
    task = "regression"

    def __init__(self, path, model_name, batch_size=32, device="auto"):
        from astroconcepts.autoencoder import AutoencoderBundle
        self.device = _device(device)
        self.bundle = AutoencoderBundle.load(Path(path), device=str(self.device))
        self.batch_size = batch_size
        self.target = model_name
        if model_name == "svd":
            dims = self.bundle.transform_svd(["astronomy"]).shape[1]
            names = [f"normalized_svd_component_{index}" for index in range(dims)]
        else:
            names = ["reconstruction_mse_2d" if model_name == "autoencoder_2d" else "reconstruction_mse_main"]
        metadata = {"artifact": str(Path(path).resolve()), "tokenization": "fitted TF-IDF vocabulary",
                    "max_length": None, "score_units": "normalized SVD coordinate" if model_name == "svd" else "mean squared reconstruction error in normalized SVD space",
                    "scope": self.bundle.config.get("run_scope", self.bundle.config.get("scope", "unspecified")),
                    "main_latent_dim": self.bundle.config.get("main_latent_dim"),
                    "device": str(self.device),
                    "interpretation": "Representation or reconstruction explanation; not a concept-classification explanation."}
        super().__init__(model_name, names, 0.0, metadata)

    def predict_scores(self, texts):
        values = _texts(texts)
        if not values:
            return np.empty((0, len(self.label_names)))
        blocks = []
        for start in range(0, len(values), self.batch_size):
            if self.target == "svd":
                blocks.append(self.bundle.transform_svd(values[start:start + self.batch_size]))
            else:
                latent_dim = 2 if self.target == "autoencoder_2d" else None
                values_out = self.bundle.score_samples(values[start:start + self.batch_size], latent_dim=latent_dim)
                blocks.append(np.asarray(values_out).reshape(-1, 1))
        return self._validate(np.vstack(blocks), len(values))


def validate_artifact(model_name, project_dir=None, model_dir=None, checkpoint=None):
    """Cheap file preflight for multi-model runs; does not load weights into RAM."""
    name = ALIASES.get(model_name.lower(), model_name.lower())
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown model {model_name!r}. Choose from {', '.join(MODEL_NAMES)}.")
    if model_dir is not None and checkpoint is not None:
        raise ValueError("Specify either model_dir or checkpoint for one artifact, not both.")
    root = Path(project_dir or PROJECT_DIR).resolve()
    if name in ("naive_bayes", "logistic_regression"):
        path = Path(checkpoint) if checkpoint else Path(model_dir or root / "reports/models/baselines") / f"{name}.joblib"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name} artifact: {path}. Train/export with scripts/02_baseline_nb_lr.py.")
    elif name in ("lstm", "gru"):
        path = Path(checkpoint) if checkpoint else Path(model_dir or root / "reports/models") / f"{name}_model.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name} checkpoint: {path}. Train with scripts/03_rnn_lstm_gru.py train --model {name} --output-dir RUN_DIR, then use --checkpoint RUN_DIR/{name}_model.pt.")
    else:
        default = root / ("reports/models/best_astrobert" if name == "astrobert" else "reports/models/autoencoder")
        path = Path(checkpoint or model_dir or default)
        required = ("config.json", "model.safetensors", "classifier_head.pt", "label_list.json") if name == "astrobert" else ("config.json", "preprocess.joblib")
        missing = [file for file in required if not (path / file).is_file()]
        if missing:
            raise FileNotFoundError(f"Incomplete {name} artifact directory {path}; missing {', '.join(missing)}. Train/export the bundle first.")
    return path


def load_predictor(model_name, project_dir=None, model_dir=None, checkpoint=None,
                   batch_size=8, device="auto"):
    """Load a local artifact; missing classifiers are never trained implicitly."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    validate_artifact(model_name, project_dir, model_dir, checkpoint)
    name = ALIASES.get(model_name.lower(), model_name.lower())
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown model {model_name!r}. Choose from {', '.join(MODEL_NAMES)}.")
    root = Path(project_dir or PROJECT_DIR).resolve()
    if name in ("naive_bayes", "logistic_regression"):
        path = Path(checkpoint) if checkpoint else Path(model_dir or root / "reports/models/baselines") / f"{name}.joblib"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name} artifact: {path}. Run python scripts/02_baseline_nb_lr.py to train and save it.")
        return SklearnPredictor(path, name, batch_size)
    if name in ("lstm", "gru"):
        path = Path(checkpoint) if checkpoint else Path(model_dir or root / "reports/models") / f"{name}_model.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name} checkpoint: {path}. Train it with scripts/03_rnn_lstm_gru.py train --model {name} --output-dir RUN_DIR, then use --checkpoint RUN_DIR/{name}_model.pt.")
        return RNNPredictor(path, name, batch_size, device)
    if name == "astrobert":
        path = Path(checkpoint or model_dir or root / "reports/models/best_astrobert")
        if not (path / "classifier_head.pt").is_file():
            raise FileNotFoundError(f"Missing complete AstroBERT classifier under {path}.")
        return AstroBertPredictor(path, root, batch_size, device)
    path = Path(checkpoint or model_dir or root / "reports/models/autoencoder")
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"Missing SVD/autoencoder bundle: {path}. Run python scripts/05_autoencoder_viz.py first.")
    return RepresentationPredictor(path, name, batch_size, device)
