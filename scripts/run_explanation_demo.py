"""Recreate all eight bundled integration explanations without training models.

Only AstroBERT is the archived full-data model. Other packaged artifacts are
small, explicitly labelled software-validation models, not scientific benchmarks.
"""
import argparse
import gc
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/validation/all_model_explanations")
    parser.add_argument("--num-samples", type=int, default=48)
    parser.add_argument("--max-evals", type=int, default=65)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    import torch
    from astroconcepts.explain import ExplanationConfig, explain_case, save_explanation_report
    from astroconcepts.inference import load_predictor, validate_artifact
    if args.threads < 1:
        parser.error("threads must be positive")
    torch.set_num_threads(args.threads)
    config = ExplanationConfig(num_samples=args.num_samples, max_evals=args.max_evals,
                               batch_size=8, num_features=12, seed=42)
    config.validate()
    jobs = [
        ("naive_bayes", {"model_dir": ROOT / "reports/smoke_baselines"}),
        ("logistic_regression", {"model_dir": ROOT / "reports/smoke_baselines"}),
        ("lstm", {"checkpoint": ROOT / "examples/smoke_models/lstm/lstm_model.pt"}),
        ("gru", {"checkpoint": ROOT / "examples/smoke_models/gru/gru_model.pt"}),
        ("astrobert", {}),
        ("svd", {"model_dir": ROOT / "reports/smoke_autoencoder/models/autoencoder"}),
        ("autoencoder_2d", {"model_dir": ROOT / "reports/smoke_autoencoder/models/autoencoder"}),
        ("autoencoder_32d", {"model_dir": ROOT / "reports/smoke_autoencoder/models/autoencoder"}),
    ]
    for name, settings in jobs:
        validate_artifact(name, project_dir=ROOT, **settings)
    cases = []
    for name, settings in jobs:
        print(f"Explaining {name} with genuine LIME and SHAP...", flush=True)
        predictor = load_predictor(name, project_dir=ROOT, batch_size=8, device=args.device, **settings)
        text = "galaxy stars planet orbit" if name in ("lstm", "gru") else "Galaxy evolution and star formation in molecular clouds."
        labels = ["star formation"] if name == "astrobert" else None
        case = explain_case(predictor, text=text, case_id=f"integration_{name}",
                            source={"type": "packaged_integration_example",
                                    "purpose": "Verify explanation behavior; not a performance evaluation."},
                            true_labels=None, methods=["lime", "shap"], config=config,
                            labels=labels, top_labels=2 if name == "svd" else 1)
        cases.append(case)
        paths = save_explanation_report(cases, args.output_dir)
        del predictor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"Eight adapters completed. Open {paths['html']}", flush=True)


if __name__ == "__main__":
    main()
