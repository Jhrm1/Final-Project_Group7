"""Regression checks for omitted plot points, held-out fitting, and saved inference."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))
from astroconcepts.autoencoder import (
    AEConfig, AutoencoderBundle, dominant_display_labels, dominant_label_mapping,
    fit_preprocessor, fit_projection, reconstruct_arrays, scatter_latent,
    set_seed, train_autoencoder, train_validation_indices,
)


class AutoencoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.texts = [
            "galaxy evolution star formation observations",
            "stellar formation nebula dust gas",
            "solar wind magnetic plasma observations",
            "exoplanet atmosphere transit spectra",
            "galaxy dust molecular gas spectra",
            "stellar magnetic field solar observations",
            "exoplanet transit orbital planet atmosphere",
            "nebula observations formation molecular clouds",
            "galaxy emission evolution optical spectra",
            "plasma solar wind magnetic field",
        ]
        cls.config = AEConfig(tfidf_features=50, svd_components=4,
                              main_latent_dim=3, hidden_dims=(8, 4),
                              batch_size=4, epochs=2, patience=2,
                              validation_fraction=0.2, seed=3)

    def test_plot_includes_named_and_other_points(self):
        labels = np.asarray([[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1]])
        mapping = dominant_label_mapping(labels, ["galaxies", "stars", "dust"], top_k=2)
        test = np.asarray([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0], [1, 1, 0]])
        display = dominant_display_labels(test, mapping)
        self.assertEqual(display.tolist(), ["galaxies", "stars", "other", "other", "galaxies"])
        coordinates = np.arange(10, dtype=float).reshape(5, 2)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "all_points.png"
            counts = scatter_latent(coordinates, display, mapping["top_names"], "Regression test", output)
            self.assertEqual(counts, {"other": 2, "galaxies": 2, "stars": 1})
            self.assertEqual(sum(counts.values()), len(test))
            self.assertGreater(output.stat().st_size, 0)
            with self.assertRaises(TypeError):
                scatter_latent(coordinates, display, mapping["top_indices"], "Bad category types", output)
            with self.assertRaises(ValueError):
                scatter_latent(coordinates, display, ["galaxies"], "Missing category", output)

    def test_validation_is_disjoint_and_features_exclude_holdout_terms(self):
        fit_indices, val_indices = train_validation_indices(len(self.texts), 0.2, 3)
        self.assertEqual(np.intersect1d(fit_indices, val_indices).size, 0)
        np.testing.assert_array_equal(np.sort(np.r_[fit_indices, val_indices]), np.arange(len(self.texts)))
        changed = list(self.texts)
        for i in val_indices:
            changed[i] += " validationonlytoken"
        preprocessor, metadata = fit_preprocessor([changed[i] for i in fit_indices], self.config)
        vocabulary = preprocessor.named_steps["tfidf"].vocabulary_
        self.assertNotIn("validationonlytoken", vocabulary)
        preprocessor.transform(["testonlytoken galaxy"])
        self.assertNotIn("testonlytoken", vocabulary)
        self.assertEqual(metadata["fit_documents"], len(fit_indices))
        np.testing.assert_allclose(np.linalg.norm(preprocessor.transform(self.texts), axis=1), 1, atol=1e-6)

    def test_projection_fit_is_independent_of_test_vectors(self):
        rng = np.random.default_rng(8)
        train = rng.normal(size=(12, 5)).astype(np.float32)
        test = rng.normal(size=(4, 5)).astype(np.float32)
        reducer, train_map, test_map, metadata = fit_projection(train, test, "pca", seed=42)
        changed, changed_train, _, _ = fit_projection(train, test + 1000, "pca", seed=42)
        np.testing.assert_allclose(reducer.mean_, train.mean(axis=0), atol=1e-6)
        np.testing.assert_allclose(reducer.components_, changed.components_, atol=1e-7)
        np.testing.assert_allclose(train_map, changed_train, atol=1e-7)
        np.testing.assert_allclose(test_map, reducer.transform(test), atol=1e-7)
        self.assertTrue(metadata["heldout_transform"])
        self.assertEqual(metadata["fit_scope"], "official_training_split_only")

    def test_umap_layout_compatibility_is_set_only_when_supported(self):
        class FakeUMAP:
            def __init__(self, n_components, n_neighbors, min_dist, random_state,
                         transform_seed, init, n_jobs):
                self.embedding_ = None

            def fit(self, vectors):
                self.embedding_ = np.zeros((len(vectors), 2))
                return self

            def transform(self, vectors):
                return np.zeros((len(vectors), 2))

        class CompatibleFakeUMAP(FakeUMAP):
            def __init__(self, n_components, n_neighbors, min_dist, random_state,
                         transform_seed, init, n_jobs, compatibility_layout=False):
                super().__init__(n_components, n_neighbors, min_dist, random_state,
                                 transform_seed, init, n_jobs)
                self.compatibility_layout = compatibility_layout

        vectors = np.ones((5, 3))
        for fake_umap, expected_layout in (
            (CompatibleFakeUMAP, True),
            (FakeUMAP, None),
        ):
            with self.subTest(umap_class=fake_umap.__name__), mock.patch.dict(
                sys.modules, {"umap": mock.Mock(UMAP=fake_umap)}
            ):
                projector, _, _, _ = fit_projection(vectors, vectors[:2], "umap")
            self.assertEqual(getattr(projector, "compatibility_layout", None), expected_layout)

    def test_missing_umap_uses_reusable_train_fitted_pca(self):
        rng = np.random.default_rng(10)
        train, test = rng.normal(size=(12, 4)), rng.normal(size=(3, 4))
        with mock.patch.dict(sys.modules, {"umap": None}):
            reducer, _, result, metadata = fit_projection(train, test, "auto", seed=42)
        self.assertEqual(metadata["method"], "PCA")
        self.assertIn("ModuleNotFoundError", metadata["fallback_reason"])
        np.testing.assert_allclose(result, reducer.transform(test), atol=1e-7)
        np.testing.assert_allclose(reducer.mean_, train.mean(axis=0), atol=1e-7)

    def test_saved_bundle_reproduces_new_text_and_reconstruction_scores(self):
        set_seed(self.config.seed)
        fit_indices, val_indices = train_validation_indices(len(self.texts), 0.2, self.config.seed)
        features, feature_metadata = fit_preprocessor([self.texts[i] for i in fit_indices], self.config)
        X = np.asarray(features.transform(self.texts), dtype=np.float32)
        direct, _, _, _ = train_autoencoder(X, 2, self.config, fit_indices, val_indices, torch.device("cpu"))
        main, _, _, _ = train_autoencoder(X, 3, self.config, fit_indices, val_indices, torch.device("cpu"))
        _, latent = reconstruct_arrays(main, X)
        projector, _, _, projection_metadata = fit_projection(latent, latent[:2], "pca", seed=3)
        bundle = AutoencoderBundle(features, direct, main, projector,
                                   {"run_scope": "unit_test_not_benchmark", "preprocessing": feature_metadata,
                                    "projection": projection_metadata, "label_mapping": {"class_names": []}})
        new_texts = ["galaxy observations dust", "planet atmosphere", ""]
        expected = bundle.transform_texts(new_texts)
        with tempfile.TemporaryDirectory() as tmp:
            bundle.save(tmp)
            reloaded = AutoencoderBundle.load(tmp)
            actual = reloaded.transform_texts(new_texts)
            for key in expected:
                np.testing.assert_allclose(actual[key], expected[key], rtol=1e-6, atol=1e-7, err_msg=key)
            np.testing.assert_allclose(reloaded.score_samples(new_texts), actual["reconstruction_mse_main"], atol=1e-7)
            np.testing.assert_allclose(reloaded.score_samples(new_texts, 2), actual["reconstruction_mse_2d"], atol=1e-7)
            self.assertEqual(reloaded.config["main_latent_dim"], 3)
            self.assertEqual(reloaded.config["run_scope"], "unit_test_not_benchmark")
            self.assertEqual(reloaded.transform_svd([]).shape, (0, X.shape[1]))
            self.assertEqual(reloaded.score_samples([]).shape, (0,))
            # Scalar XAI calls must not invoke a costly 2D projector at all.
            with mock.patch.object(reloaded.projector, "transform", side_effect=AssertionError("projector invoked")):
                np.testing.assert_allclose(reloaded.score_samples(new_texts), expected["reconstruction_mse_main"], atol=1e-7)
                np.testing.assert_allclose(reloaded.transform_svd(new_texts), expected["normalized_svd"], atol=1e-7)


if __name__ == "__main__":
    unittest.main()
