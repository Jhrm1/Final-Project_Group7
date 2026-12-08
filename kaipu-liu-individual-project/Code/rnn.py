"""Portable recurrent models and checkpoints for AstroConcepts.

The architecture deliberately preserves the original Group B implementation:
trainable embeddings, a bidirectional recurrent layer, masked mean pooling,
dropout, then independent label logits. Padding is excluded from pooling but is
still processed by the recurrent network; changing that requires a new run.
"""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset


class RNNClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_labels,
                 rnn_type="lstm", pad_idx=0, dropout=0.3, num_layers=1):
        super().__init__()
        if rnn_type not in {"lstm", "gru"}:
            raise ValueError("rnn_type must be 'lstm' or 'gru'")
        if min(vocab_size, embed_dim, hidden_dim, num_labels, num_layers) < 1:
            raise ValueError("Model dimensions and num_layers must be positive")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        recurrent = nn.LSTM if rnn_type == "lstm" else nn.GRU
        # Keep dropout solely before the classifier, as in the original model.
        # num_layers changes depth only; it does not add recurrent dropout.
        self.rnn = recurrent(embed_dim, hidden_dim, batch_first=True,
                             bidirectional=True, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_labels)

    def forward(self, x):
        out, _ = self.rnn(self.embedding(x))
        mask = (x != self.pad_idx).unsqueeze(-1).to(out.dtype)
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.fc(self.dropout(pooled))


def build_vocab(texts, max_vocab=50_000):
    counter = Counter()
    for text in texts:
        counter.update(text.lower().split())
    vocab = {"<pad>": 0, "<unk>": 1}
    for word, _ in counter.most_common():
        if word not in vocab:
            vocab[word] = len(vocab)
            if len(vocab) >= max_vocab + 2:
                break
    return vocab


def encode_text(text, vocab, max_len=256):
    ids = [vocab.get(word, vocab["<unk>"])
           for word in text.lower().split()[:max_len]]
    return ids + [vocab["<pad>"]] * (max_len - len(ids))


class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=256):
        if len(texts) != len(labels):
            raise ValueError("Text and label counts differ")
        if max_len < 1:
            raise ValueError("max_len must be positive")
        self.texts, self.labels, self.vocab = texts, labels, vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        return (
            torch.tensor(encode_text(self.texts[index], self.vocab, self.max_len),
                         dtype=torch.long),
            torch.as_tensor(self.labels[index], dtype=torch.float32),
        )


def load_checkpoint(path, device="cpu"):
    """Load a complete portable checkpoint without allowing arbitrary pickle code.

    Historical bare state dictionaries cannot reconstruct vocabulary or label
    order and are intentionally rejected. Return ``(model, checkpoint)``.
    """
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "model_state_dict" not in checkpoint and "state_dict" in checkpoint:
        checkpoint = dict(checkpoint, model_state_dict=checkpoint["state_dict"])
    required = {"model_state_dict", "vocab", "classes", "model_settings",
                "threshold", "label_freq", "split_sha256", "max_len"}
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        missing = required.difference(checkpoint if isinstance(checkpoint, dict) else {})
        raise ValueError("Incomplete RNN checkpoint; missing " + ", ".join(sorted(missing))
                         + ". Retrain with the updated Group B trainer.")
    settings, vocab, classes = (checkpoint[key]
                               for key in ("model_settings", "vocab", "classes"))
    if settings["num_labels"] != len(classes) or len(set(classes)) != len(classes):
        raise ValueError("Checkpoint class order/dimensions are inconsistent")
    if (settings["vocab_size"] != len(vocab)
            or set(vocab.values()) != set(range(len(vocab)))
            or vocab.get("<pad>") != settings["pad_idx"]
            or "<unk>" not in vocab):
        raise ValueError("Checkpoint vocabulary/dimensions are inconsistent")
    freq = checkpoint["label_freq"]
    if len(freq) != len(classes) or any(not math.isfinite(v) or v < 0 for v in freq):
        raise ValueError("Checkpoint label frequencies are inconsistent")
    if not math.isfinite(checkpoint["threshold"]) or not 0 <= checkpoint["threshold"] <= 1:
        raise ValueError("Checkpoint threshold must be a finite value in [0, 1]")
    if checkpoint["max_len"] < 1:
        raise ValueError("Checkpoint max_len must be positive")
    if set(checkpoint["split_sha256"]) != {"train", "val", "test"}:
        raise ValueError("Checkpoint must identify all three fixed data splits")
    model = RNNClassifier(**settings)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, checkpoint
