"""
04_bert_finetune.py
Owner: Group C
Purpose: Fine-tune astroBERT / BERT for multi-label classification.
Run: python 04_bert_finetune.py
Note: Requires GPU. Adjust batch_size if OOM.
"""
import math
import os
import numpy as np
import torch
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    DataCollatorWithPadding, TrainingArguments, Trainer, EarlyStoppingCallback,
)
from sklearn.metrics import f1_score
from utils import load_data, evaluate_model, get_label_frequency_vector, print_metrics

MODEL_NAME = "adsabs/astroBERT"  # fallback: "bert-base-uncased"
MAX_LEN = 512
BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 8
LR = 2e-5
EPOCHS = 8
SEED = 42

os.environ["WANDB_DISABLED"] = "true"

class AstroDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=MAX_LEN):
        self.texts = texts
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_len,
        )
        item = {k: torch.tensor(v, dtype=torch.long) for k, v in encoding.items()}
        item["labels"] = self.labels[idx]
        return item

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = 1 / (1 + np.exp(-logits))
    preds = (probs >= 0.35).astype(int)
    return {
        "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
        "f1_micro": f1_score(labels, preds, average="micro", zero_division=0),
    }

def main():
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_cache")
    train_texts, train_labels, mlb = load_data("train", cache_dir=cache_dir)
    val_texts, val_labels, _ = load_data("val", cache_dir=cache_dir)
    test_texts, test_labels, _ = load_data("test", cache_dir=cache_dir)
    for split, texts in (
        ("train", train_texts),
        ("validation", val_texts),
        ("test", test_texts),
    ):
        if not texts:
            raise ValueError(
                f"The {split} split is empty in {cache_dir}. "
                "Run 01_split_data.py to regenerate the data splits."
            )
    freq = get_label_frequency_vector(train_labels)
    num_labels = len(mlb.classes_)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=num_labels, problem_type="multi_label_classification"
    )
    model.to("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = AstroDataset(train_texts, train_labels, tokenizer)
    val_ds = AstroDataset(val_texts, val_labels, tokenizer)
    test_ds = AstroDataset(test_texts, test_labels, tokenizer)

    warmup_steps = math.ceil(
        len(train_ds) / BATCH_SIZE / GRADIENT_ACCUMULATION_STEPS * EPOCHS * 0.1
    )
    args = TrainingArguments(
        output_dir="./bert_ckpt",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        num_train_epochs=EPOCHS,
        learning_rate=LR,
        warmup_steps=warmup_steps,
        logging_steps=50,
        save_total_limit=2,
        seed=SEED,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print("Fine-tuning ...")
    trainer.train()

    # Final evaluation on test set
    print("\n=== Test Set Evaluation ===")
    preds = trainer.predict(test_ds)
    probs = 1 / (1 + np.exp(-preds.predictions))
    metrics = evaluate_model(test_labels, probs, threshold=0.35, label_freq=freq)
    print_metrics(metrics)

    # Save the model for SHAP/LIME use
    trainer.save_model("./best_astrobert")
    print("Model saved to ./best_astrobert")

if __name__ == "__main__":
    main()