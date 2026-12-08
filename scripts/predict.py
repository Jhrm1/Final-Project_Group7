"""Predict concepts or representation scores from a saved local model."""
import argparse
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))
from astroconcepts.inference import load_predictor, MODEL_NAMES


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, default="astrobert")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--text-file", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.top_k < 1:
        parser.error("top-k must be positive")
    text = args.text if args.text is not None else args.text_file.read_text(encoding="utf-8")
    predictor = load_predictor(args.model, project_dir=PROJECT_DIR, model_dir=args.model_dir,
                               checkpoint=args.checkpoint, batch_size=args.batch_size, device=args.device)
    scores = predictor.predict_scores([text])[0]
    order = sorted(range(len(scores)), key=lambda index: -float(scores[index]) if predictor.task == "classification" else -abs(float(scores[index])))
    result = {"model": predictor.model_name, "task": predictor.task,
              "input": text, "input_description": predictor.describe_input(text),
              "metadata": predictor.metadata,
              "ranked_outputs": [{"name": predictor.label_names[index], "index": index,
                                  "score": float(scores[index])} for index in order[:args.top_k]]}
    if predictor.task == "classification":
        selected = [i for i, score in enumerate(scores) if score >= predictor.threshold]
        fallback = not selected
        if fallback:
            selected = [order[0]]
        result.update({"threshold": predictor.threshold, "top1_fallback_used": fallback,
                       "predicted_labels": [predictor.label_names[i] for i in selected],
                       "score_note": "Independent model probabilities, not calibrated certainty."})
    encoded = json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
