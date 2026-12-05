# Where the code in 04_bert_finetune.py comes from

Total: 361 lines (with comments), about 244 of them non-blank, non-comment lines.

## From Prof. Jafari's course repo (github.com/amir-jafari/NLP)

| Part of 04_bert_finetune.py | Source file | Lines (approx.) | Changed? |
|---|---|---|---|
| `class CustomClassifier` (BERT + linear head on the [CLS] token) | 11-Hugging Face/Lecture Code/12-Customed_classifier.py | 8 | Modified: AutoModel/astroBERT instead of bert-base, added dropout, num_labels instead of 2 |
| `device = ...` and the `print("Using device:" ...)` line | 13-Transformers/Basic_Transformer/02-Transformer_Finetuning/BERT_FineTuning.py | 2 | Unchanged |
| TensorDataset + RandomSampler / SequentialSampler + DataLoader (`make_loader`) | BERT_FineTuning.py | 4 | Modified: tokenizer(...) call instead of manual padding, float multi-hot labels |
| AdamW + `get_linear_schedule_with_warmup` setup | BERT_FineTuning.py | 4 | Modified: warmup 10% instead of 0 |
| Training loop skeleton (zero_grad, forward, loss, backward, optimizer.step, scheduler.step, running loss) | BERT_FineTuning.py and 11-Hugging Face/Lecture Code/10-BertPyTorch.py | 8 | Modified: BCEWithLogitsLoss with pos_weight, fp16 autocast and GradScaler, gradient clipping |
| Eval loop with `torch.no_grad()` (`predict`) | BERT_FineTuning.py | 5 | Modified: sigmoid probabilities instead of argmax accuracy |
| Loss-curve plot with matplotlib, saved to PNG | BERT_FineTuning.py | 5 | Modified: per-epoch loss plus val macro-F1 on a second axis |
| `# ----` section separators | course style | n/a | Not counted |

Professor-derived code: about 36 lines, about 2 of them unchanged and about 34 modified.

## From the group's own scripts (Jael's code, not counted as internet code)

- `tune_threshold`, `top1_fallback`, the threshold grid: same as 02_baseline_nb_lr.py and 03_rnn_lstm_gru.py.
- pos_weight = n_neg / n_pos clipped to [1, 100]: same as 03_rnn_lstm_gru.py.
- `macro_f1_present_labels`: same as 02_baseline_nb_lr.py.
- `save_best_model` output layout (encoder + tokenizer + classifier_head.pt + label_list.json): from the earlier repo version of 04_bert_finetune.py.
- `load_data`, `evaluate_model`, `get_label_frequency_vector`, `print_metrics`: imported from src/astroconcepts/utils.py, not copied.

## Written new for this script

The learning-rate sweep with resume after a stop, best-run selection, early stopping on val macro-F1, keeping the best epoch's weights, the multi-label metrics and JSON report, saving predictions for LIME/SHAP.

## Course formula

If the course uses (copied lines - modified lines) / (copied lines + added lines):
(36 - 34) / (36 + about 208) = about 1%. Counting all 36 professor-derived lines as copied gives about 14%.
Recount before submitting if the file changes.
