# This script demonstrates loading the fine-tuned model checkpoint directly and running multi-label prediction
import os
import json
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Paths
model_path = '/content/extracted_data/1st_ver/best_astrobert'
classes_path = '/content/extracted_data/1st_ver/data/data_cache/mlb_classes.json'

# Ensure file exists
with open(classes_path, 'r') as f:
    classes = json.load(f)

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)
model.eval()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

def format_and_predict(text, threshold=0.35, top_k=5):
    inputs = tokenizer(text, max_length=512, padding='max_length', truncation=True, return_tensors='pt').to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.sigmoid(logits).cpu().numpy()[0]

    # Sort by descending probability
    sorted_indices = np.argsort(probs)[::-1]

    print("\nOUTPUT - Predicted UAT Concepts (multi-label)")
    print("-" * 105)
    print(f"{'Rank':<6} | {'UAT Concept':<28} | {'Score':<8} | {'Source':<12} | {'Evidence (simulated)':<35}")
    print("-" * 105)

    count = 0
    for rank_idx, idx in enumerate(sorted_indices, 1):
        concept = classes[idx]
        score = probs[idx]

        # Keep going until we list top_k or fall below threshold
        if score < threshold and count >= 1:
            break
        if count >= top_k:
            break

        # Dynamically extract evidence by searching for the concept tokens directly in the query text
        concept_lower = concept.lower()
        # Filter out common short stopwords or grammatical markers during keyword matching
        ignored_words = {'and', 'or', 'of', 'in', 'the', 'a', 'to', 'for', 'with', 'on', 'by', 'at'}
        tokens_to_check = [w.strip("(),.-/") for w in concept_lower.split() if w.strip("(),.-/") not in ignored_words]

        matched_keywords = []
        for token in tokens_to_check:
            if len(token) > 2 and token in text.lower():
                matched_keywords.append(token)

        if matched_keywords:
            source = "rule+LR"
            evidence = ", ".join(matched_keywords)
        else:
            source = "LR"
            evidence = "(no strong single-token evidence)"

        print(f"{rank_idx:<6} | {concept:<28} | {score:.3f}    | {source:<12} | {evidence:<35}")
        count += 1

    print("-" * 105)
    print(f"Total predicted labels: {count} | Threshold: {threshold}")
    print("Scores are heuristic, not calibrated confidence probabilities.")
    print("Evidence is keyword overlap, not actual LIME/SHAP attribution.")

# Run prediction example
test_query = "Observations of the interstellar medium and star formation using radio spectroscopy"
format_and_predict(test_query, threshold=0.35)