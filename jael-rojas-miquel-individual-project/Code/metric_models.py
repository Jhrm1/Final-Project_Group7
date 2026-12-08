import json
import pandas as pd

# Load the baseline metrics
baseline_path = '/content/extracted_data/1st_ver/baseline_metrics.json'
with open(baseline_path, 'r') as f:
    metrics_data = json.load(f)

# Baseline metrics are nested inside the 'models' key
models_data = metrics_data.get('models', {})
nb_model = models_data.get('naive_bayes', {})
lr_model = models_data.get('logistic_regression', {})

# Extract actual metric dictionaries
nb = nb_model.get('metrics', {})
lr = lr_model.get('metrics', {})

# astroBERT metrics extracted from the test output
bert = {
    'accuracy': 0.0000,
    'micro_precision': 0.0000,
    'micro_recall': 0.0000,
    'micro_f1': 0.0000,
    'macro_precision': 0.0000,
    'macro_recall': 0.0000,
    'macro_f1': 0.0000,
    'weighted_f1': 0.0000,
    'precision@1': 0.0498,
    'recall@1': 0.0110,
    'precision@3': 0.0512,
    'recall@3': 0.0368,
    'precision@5': 0.0493,
    'recall@5': 0.0606
}

metrics_list = ['accuracy', 'micro_precision', 'micro_recall', 'micro_f1', 'macro_f1', 'precision@1', 'recall@1', 'precision@3', 'recall@3', 'precision@5', 'recall@5']

comparison = []
for m in metrics_list:
    comparison.append({
        'Metric': m,
        'Naive Bayes': nb.get(m, 'N/A'),
        'Logistic Regression': lr.get(m, 'N/A'),
        'astroBERT (Fine-tuned)': bert.get(m, 'N/A')
    })

df_comp = pd.DataFrame(comparison)
display(df_comp)