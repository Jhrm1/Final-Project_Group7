"""Small CPU checks for the Group B architecture and frozen-evaluation contract."""
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))
from astroconcepts.rnn import RNNClassifier, build_vocab, load_checkpoint


class RecurrentArchitectureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_original_masked_mean_architecture_and_layer_variants(self):
        for kind in ("lstm", "gru"):
            torch.manual_seed(7)
            model = RNNClassifier(8, 6, 4, 3, rnn_type=kind).eval()
            x = torch.tensor([[2, 3, 0, 0], [4, 5, 6, 0]])
            out, _ = model.rnn(model.embedding(x))
            mask = (x != 0).unsqueeze(-1).float()
            expected = model.fc((out * mask).sum(1) / mask.sum(1).clamp(min=1))
            torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
            self.assertEqual(model.rnn.num_layers, 1)
            deeper = RNNClassifier(8, 6, 4, 3, rnn_type=kind, num_layers=2)
            self.assertEqual(tuple(deeper(x).shape), (2, 3))
            self.assertEqual(deeper.rnn.num_layers, 2)

    def test_vocabulary_keeps_reserved_ids_and_rejects_bare_state_dict(self):
        vocab = build_vocab(["<pad> star star <unk> galaxy"])
        self.assertEqual((vocab["<pad>"], vocab["<unk>"]), (0, 1))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "old.pt"
            torch.save(RNNClassifier(4, 3, 2, 2).state_dict(), path)
            with self.assertRaisesRegex(ValueError, "Incomplete RNN checkpoint"):
                load_checkpoint(path)

    def test_load_checkpoint_accepts_legacy_state_dict_key_with_full_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "legacy_full.pt"
            model = RNNClassifier(4, 3, 2, 2, rnn_type="gru").eval()
            torch.save({
                "state_dict": model.state_dict(),
                "vocab": {"<pad>": 0, "<unk>": 1, "star": 2, "galaxy": 3},
                "classes": ["A", "B"],
                "model_settings": {
                    "vocab_size": 4, "embed_dim": 3, "hidden_dim": 2,
                    "num_labels": 2, "rnn_type": "gru", "pad_idx": 0,
                    "dropout": 0.3, "num_layers": 1,
                },
                "threshold": 0.6,
                "label_freq": [10, 5],
                "split_sha256": {"train": "t", "val": "v", "test": "s"},
                "max_len": 8,
            }, path)
            reloaded, ckpt = load_checkpoint(path, device="cpu")
            x = torch.tensor([[2, 3, 0, 0]])
            torch.testing.assert_close(model(x), reloaded(x), rtol=0, atol=0)
            self.assertEqual(ckpt["threshold"], 0.6)


class FrozenEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.trainer = runpy.run_path(str(PROJECT_DIR / "scripts/03_rnn_lstm_gru.py"))

    def test_validation_uses_the_deployed_top_one_fallback(self):
        truth = np.array([[0, 1], [1, 0]])
        scores = np.array([[0.1, 0.2], [0.3, 0.1]])
        threshold, score = self.trainer["tune_threshold"](truth, scores, grid=[0.5])
        self.assertEqual((threshold, score), (0.5, 1.0))

    def test_required_cuda_cannot_silently_fall_back_to_cpu(self):
        args = self.trainer["make_parser"]().parse_args([
            "train", "--model", "gru", "--output-dir", "unused", "--require-cuda",
        ])
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "No CPU fallback"):
                self.trainer["_validate_args"](args)

    def test_training_freezes_portable_checkpoint_without_reading_test_labels(self):
        trainer = self.trainer
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = root / "cache"
            cache.mkdir()
            rows = [
                {"text": "star stellar spectrum", "labels": ["A"]},
                {"text": "galaxy dark matter", "labels": ["B"]},
                {"text": "star in a galaxy", "labels": ["A", "B"]},
                {"text": "stellar star", "labels": ["A"]},
            ]
            for split, examples in (("train", rows), ("val", rows[:2]), ("test", rows[2:])):
                (cache / f"{split}.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in examples), encoding="utf-8")
            for filename in ("mlb_classes.json", "label_list.json"):
                (cache / filename).write_text(json.dumps(["A", "B"]), encoding="utf-8")
            args = trainer["make_parser"]().parse_args([
                "train", "--model", "gru", "--output-dir", str(root / "run"),
                "--cache-dir", str(cache), "--epochs", "1", "--batch-size", "2",
                "--max-len", "8", "--embed-dim", "6", "--hidden-dim", "4",
                "--grad-accum-steps", "3",
            ])
            observed = []
            original_load = trainer["load_data"]

            def training_load(split, **kwargs):
                observed.append(split)
                if split == "test":
                    raise AssertionError("Training must not read test labels")
                return original_load(split, **kwargs)

            namespace = trainer["train_one_model"].__globals__
            with patch.dict(namespace, {"load_data": training_load, "DEVICE": torch.device("cpu")}):
                report, checkpoint_path = trainer["train_one_model"](args, root / "run")
            self.assertEqual(observed, ["train", "val"])
            result = report["models"]["gru"]
            self.assertFalse(result["test_evaluated"])
            self.assertNotIn("metrics", result)
            model, checkpoint = load_checkpoint(checkpoint_path, device="cpu")
            self.assertEqual(checkpoint["classes"], ["A", "B"])
            self.assertEqual(checkpoint["threshold"], result["threshold"])
            self.assertEqual(checkpoint["model_settings"]["num_layers"], 1)
            self.assertEqual(checkpoint["max_len"], 8)
            self.assertEqual(checkpoint["provenance"]["grad_accum_steps"], 3)
            # A second safe load produces identical scores, without rebuilding a vocabulary.
            second, _ = load_checkpoint(checkpoint_path)
            x = torch.tensor([[checkpoint["vocab"]["star"], 0, 0, 0, 0, 0, 0, 0]])
            torch.testing.assert_close(model(x), second(x), rtol=0, atol=0)
            metrics, count = trainer["evaluate_test"](model, checkpoint, root / "evaluation", cache_dir=cache)
            self.assertEqual(count, 2)
            self.assertFalse(metrics["is_smoke_evaluation"])
            self.assertTrue((root / "evaluation/gru_predictions_test.npz").is_file())
            smoke_checkpoint = dict(checkpoint, is_smoke_run=True)
            with self.assertRaisesRegex(ValueError, "Smoke checkpoints are not final"):
                trainer["evaluate_test"](model, smoke_checkpoint, root / "blocked", cache_dir=cache)
            smoke_metrics, _ = trainer["evaluate_test"](model, smoke_checkpoint,
                root / "smoke", cache_dir=cache, max_batches=1, allow_smoke=True)
            self.assertTrue(smoke_metrics["is_smoke_evaluation"])
            # Frozen evaluation must refuse changed data, even when row count is unchanged.
            test_path = cache / "test.jsonl"
            test_path.write_text(test_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                trainer["evaluate_test"](model, checkpoint, root / "wrong", cache_dir=cache)


if __name__ == "__main__":
    unittest.main()
