"""Behavioral checks for saved baseline pipelines and inference contracts."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from astroconcepts.inference import Predictor, load_predictor

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("baseline_training", ROOT / "scripts/02_baseline_nb_lr.py")
training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)


class BaselineInferenceTests(unittest.TestCase):
    def test_both_bundles_round_trip_in_fresh_process(self):
        texts = ["galaxy stars formation", "galaxy evolution stars", "planet orbit atmosphere",
                 "planet atmosphere transit", "galaxy planet survey", "stars telescope galaxy"]
        y = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [1, 1], [1, 0]])
        with tempfile.TemporaryDirectory() as directory:
            for name in ("naive_bayes", "logistic_regression"):
                fitted, record = training.train_baseline(name, texts, y, texts, y,
                    ["galaxy", "planet"], directory, max_features=50,
                    metadata={"scope": "unit_test_fixture"})
                adapter = load_predictor(name, model_dir=directory, batch_size=2)
                queries = ["planet atmosphere", "galaxy stars", ""]
                expected = fitted.predict_proba(queries)
                np.testing.assert_allclose(adapter.predict_proba(queries), expected)
                self.assertEqual(adapter.label_names, ["galaxy", "planet"])
                self.assertEqual(adapter.predict_proba([]).shape, (0, 2))
                other_name = "logistic_regression" if name == "naive_bayes" else "naive_bayes"
                with self.assertRaisesRegex(ValueError, "bundle identifies"):
                    load_predictor(other_name, checkpoint=Path(directory) / f"{name}.joblib")
                code = "import json; from astroconcepts.inference import load_predictor; import sys; p=load_predictor(sys.argv[1],model_dir=sys.argv[2]); print(json.dumps(p.predict_proba(['planet atmosphere']).tolist()))"
                env = os.environ.copy()
                env["PYTHONPATH"] = os.pathsep.join(
                    filter(None, (str(ROOT / "src"), env.get("PYTHONPATH")))
                )
                completed = subprocess.run([sys.executable, "-c", code, name, directory],
                                            capture_output=True, text=True, check=True, env=env)
                np.testing.assert_allclose(json.loads(completed.stdout), expected[:1])

    def test_missing_model_fails_with_training_instruction(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "02_baseline_nb_lr"):
                load_predictor("lr", model_dir=directory)

    def test_probability_contract_and_fallback(self):
        class Fixed(Predictor):
            def predict_scores(self, texts):
                return np.asarray([[0.1, 0.2] for _ in texts])
        predictor = Fixed("test", ["a", "b"], threshold=0.5)
        np.testing.assert_array_equal(predictor.predict(["anything"]), [[0, 1]])
        with self.assertRaisesRegex(ValueError, "non-finite"):
            predictor._validate([[np.nan, 0]], 1)
        with self.assertRaisesRegex(ValueError, "probabilities"):
            predictor._validate([[2, 0]], 1)


if __name__ == "__main__":
    unittest.main()
