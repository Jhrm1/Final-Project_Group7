"""
01_split_data.py
Owner: Group A
Purpose: Download SciX_UAT_keywords, create a fixed label-aware (iterative
         stratified) split from its train and validation splits, save to
         data_cache/.
Run: pip install iterative-stratification
     python 01_split_data.py
"""
import os
import json
import sys
from pathlib import Path
import numpy as np
from datasets import load_dataset
from sklearn.preprocessing import MultiLabelBinarizer
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from astroconcepts.utils import _write_jsonl, _normalize_record, LOCAL_CACHE_DIR

HF_DATASET_NAME = "adsabs/SciX_UAT_keywords"
SEED = 42
TEST_FRAC = 0.15          # of all records
VAL_FRAC_OF_TRAINVAL = 0.10  # validation share of the 85% development pool


def main():
    os.makedirs(LOCAL_CACHE_DIR, exist_ok=True)

    print(f"Loading {HF_DATASET_NAME} train and val splits ...")
    dataset = load_dataset(HF_DATASET_NAME)
    required_splits = {"train", "val"}
    missing_splits = required_splits - set(dataset.keys())
    if missing_splits:
        raise ValueError(
            f"{HF_DATASET_NAME} is missing required splits: "
            f"{sorted(missing_splits)}"
        )

    print(f"Hugging Face train records: {len(dataset['train'])}")
    print(f"Hugging Face val records: {len(dataset['val'])}")
    records = [
        dict(row)
        for split in ("train", "val")
        for row in dataset[split]
    ]
    print(f"Total records across HF splits: {len(records)}")

    # Filter: keep records that have text and labels
    valid = []
    for rec in records:
        text, labels = _normalize_record(rec)
        if text and labels:
            valid.append({
                "text": text,
                "labels": labels,
                "bibcode": rec.get("bibcode", ""),
            })
    print(f"Valid records after filtering: {len(valid)}")

    labels_per_record = [r["labels"] for r in valid]
    all_labels = sorted({label for labels in labels_per_record for label in labels})
    print(f"Unique concepts appearing in full corpus: {len(all_labels)}")
    print(f"Mean labels per record: {np.mean([len(labels) for labels in labels_per_record]):.2f}")

    # Multi-hot label matrix used only to drive the stratification
    mlb = MultiLabelBinarizer()
    Y = mlb.fit_transform(labels_per_record)
    label_counts = Y.sum(axis=0)
    label_bins = {
        "Head (>500)": label_counts > 500,
        "Torso (50-500)": (label_counts >= 50) & (label_counts <= 500),
        "Tail (<50)": label_counts < 50,
    }
    for name, mask in label_bins.items():
        count = int(mask.sum())
        percent = 100.0 * count / len(mlb.classes_)
        print(f"{name}: {count} labels ({percent:.1f}%)")

    X = np.arange(len(valid)).reshape(-1, 1)

    # Step 1: carve off the test set
    s1 = MultilabelStratifiedShuffleSplit(
        n_splits=1, test_size=TEST_FRAC, random_state=SEED
    )
    trainval_idx, test_idx = next(s1.split(X, Y))

    # Step 2: carve val out of the remaining data
    s2 = MultilabelStratifiedShuffleSplit(
        n_splits=1, test_size=VAL_FRAC_OF_TRAINVAL, random_state=SEED
    )
    tr, va = next(s2.split(X[trainval_idx], Y[trainval_idx]))
    train_idx = trainval_idx[tr]
    val_idx = trainval_idx[va]

    # Sanity: no overlap
    assert not (set(train_idx) & set(val_idx))
    assert not (set(train_idx) & set(test_idx))
    assert not (set(val_idx) & set(test_idx))

    train = [valid[i] for i in train_idx]
    val = [valid[i] for i in val_idx]
    test = [valid[i] for i in test_idx]
    print(
        f"Development pool (train + val): {len(train) + len(val)} records "
        f"({100 * (len(train) + len(val)) / len(valid):.1f}%); "
        f"test: {len(test)} records ({100 * len(test) / len(valid):.1f}%)"
    )

    for name, recs in [("train", train), ("val", val), ("test", test)]:
        path = os.path.join(LOCAL_CACHE_DIR, f"{name}.jsonl")
        _write_jsonl(path, recs)
        print(f"Saved {len(recs)} records to {path}")

    # Label list from train (this defines the label space)
    train_labels = sorted({l for rec in train for l in rec["labels"]})
    with open(os.path.join(LOCAL_CACHE_DIR, "label_list.json"), "w") as f:
        json.dump(train_labels, f, indent=2)
    print(f"Unique labels in train: {len(train_labels)}")

    # Remove stale label binarizer so utils.py refits it on the new train
    stale = os.path.join(LOCAL_CACHE_DIR, "mlb_classes.json")
    if os.path.exists(stale):
        os.remove(stale)
        print("Removed stale mlb_classes.json")

    # Coverage report: labels in val/test that never appear in train
    train_set = set(train_labels)
    for name, recs in [("val", val), ("test", test)]:
        split_labels = {l for rec in recs for l in rec["labels"]}
        missing = split_labels - train_set
        print(f"{name}: {len(split_labels)} unique labels, "
              f"{len(missing)} not present in train")


if __name__ == "__main__":
    main()