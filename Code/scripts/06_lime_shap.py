#!/usr/bin/env python3
"""Generate real LIME/SHAP explanations without retraining the selected model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Explain frozen AstroConcepts predictions with actual LIME and SHAP.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--model", help="One checkpoint: naive_bayes, logistic_regression, lstm, gru, astrobert, svd, autoencoder_2d, autoencoder_32d")
    models.add_argument("--models", nargs="+", help="Several model names, or all; unavailable checkpoints cause an explicit error")
    parser.add_argument("--project-dir", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--model-dir", type=Path, help="Override the adapter's model artifact directory")
    parser.add_argument("--checkpoint", type=Path, help="Override one model's checkpoint; use with a single model")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", help="Explain this exact custom text instead of a cached split")
    source.add_argument("--text-file", type=Path, help="UTF-8 file containing one custom text")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--indices", type=int, nargs="+", help="Zero-based document indices in the cached split; defaults to 6")
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument("--labels", nargs="+", help="Exact concept/output names; quote names containing spaces")
    targets.add_argument("--label-indices", type=int, nargs="+", help="Explicit output indices")
    parser.add_argument("--top-labels", type=int, default=1,
                        help="Otherwise explain highest probabilities; largest absolute scores for regression")
    parser.add_argument("--methods", choices=["lime", "shap"], nargs="+", default=["lime", "shap"])
    parser.add_argument("--num-samples", type=int, default=256, help="LIME neighborhood samples per target")
    parser.add_argument("--max-evals", type=int, default=256,
                        help="SHAP budget per case; raised to 2*token_count+1 if the method requires it")
    parser.add_argument("--num-features", type=int, default=20, help="Maximum token features in each LIME surrogate")
    parser.add_argument("--deletion-k", type=int, default=3,
                        help="Positive-influence tokens removed for a descriptive score-drop check; 0 disables")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto", help="Inference adapter device: auto, cpu, cuda, or mps where supported")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports" / "explanations")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)  # --help works without torch, lime, or shap installed.
    try:
        from astroconcepts.explain import ExplanationConfig, explain_case, save_explanation_report
        from astroconcepts.inference import ALIASES, load_predictor, validate_artifact

        names = args.models or [args.model or "astrobert"]
        if "all" in names:
            if len(names) != 1:
                raise ValueError("Use --models all on its own, or list explicit model names.")
            names = ["naive_bayes", "logistic_regression", "lstm", "gru", "astrobert",
                     "svd", "autoencoder_2d", "autoencoder_32d"]
        names = list(dict.fromkeys(ALIASES.get(name.lower(), name.lower()) for name in names))
        if args.checkpoint and len(names) != 1:
            raise ValueError("--checkpoint must be used with exactly one model.")
        if args.indices is not None and (args.text is not None or args.text_file is not None):
            raise ValueError("--indices cannot be combined with --text or --text-file.")
        config = ExplanationConfig(seed=args.seed, num_samples=args.num_samples,
                                   max_evals=args.max_evals, num_features=args.num_features,
                                   batch_size=args.batch_size, deletion_k=args.deletion_k)
        config.validate()
        if args.top_labels < 1:
            raise ValueError("--top-labels must be positive.")
        if args.text is not None or args.text_file is not None:
            text = args.text if args.text is not None else args.text_file.read_text(encoding="utf-8")
            source = {"type": "custom_text"} if args.text is not None else {"type": "text_file", "path": str(args.text_file.resolve())}
            inputs = [{"text": text, "case_id": "custom", "source": source, "true_labels": None}]
        else:
            from astroconcepts.utils import load_data
            # Use the existing shared loader and explicit selected project cache.
            import os
            cache = os.environ.get("ASTROCONCEPTS_CACHE", str(args.project_dir / "data" / "data_cache"))
            texts, labels, _ = load_data(args.split, cache_dir=cache, return_mlb=False)
            indices = list(dict.fromkeys(args.indices if args.indices is not None else [6]))
            invalid = [i for i in indices if i < 0 or i >= len(texts)]
            if invalid:
                raise ValueError(f"Indices {invalid} outside {args.split} range 0..{len(texts) - 1}.")
            inputs = [{"text": texts[i], "case_id": f"{args.split}_{i:06d}",
                       "source": {"type": "cached_split", "split": args.split, "index": i,
                                  "cache_dir": str(Path(cache).resolve())},
                       "true_labels": labels[i]} for i in indices]
        print(f"Explaining {len(inputs)} case(s) × {len(names)} model(s), methods {', '.join(args.methods)}.", flush=True)
        print("Perturbation explanations can require hundreds of model evaluations per case; "
              "long-text transformer explanations are expensive on CPU. No model is retrained.", flush=True)
        cases = []
        # Check file availability without loading weights. Then keep only one
        # model resident at a time; all five classifiers can otherwise exceed RAM.
        for name in names:
            try:
                validate_artifact(name, project_dir=args.project_dir,
                                  model_dir=args.model_dir, checkpoint=args.checkpoint)
            except (FileNotFoundError, RuntimeError, ValueError, ImportError) as exc:
                raise RuntimeError(f"Could not load {name}: {exc}. Train/export that artifact first, "
                                   "or request only available models.") from exc
        for name in names:
            print(f"Loading {name}...", flush=True)
            predictor = load_predictor(name, project_dir=args.project_dir,
                                       model_dir=args.model_dir, checkpoint=args.checkpoint,
                                       batch_size=args.batch_size, device=args.device)
            for item in inputs:
                print(f"{predictor.model_name}: {item['case_id']} ({len(item['text'].split())} whitespace tokens)", flush=True)
                case = explain_case(predictor, **item, methods=args.methods, config=config,
                                    labels=args.labels, label_indices=args.label_indices,
                                    top_labels=args.top_labels)
                cases.append(case)
                # Save a complete reviewable checkpoint after each finished case.
                paths = save_explanation_report(cases, args.output_dir)
                print(f"Saved {paths['html']}", flush=True)
            del predictor
            import gc
            gc.collect()
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
        print(json.dumps(paths, indent=2))
        return 0
    except (ValueError, RuntimeError, ImportError, OSError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
