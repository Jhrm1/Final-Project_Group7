# Reusable SVD and autoencoder experiment

## What this experiment answers

The autoencoder asks how well a compressed representation reconstructs a
paper's numerical text representation. The input is TF-IDF, reduced using
Truncated SVD and normalized to unit L2 length per document. A neural encoder
compresses that vector, and a decoder reconstructs it. The loss is mean squared
error (MSE) over the normalized SVD components.

There are two models: a direct two-dimensional bottleneck and a larger
bottleneck (32 dimensions in the full configuration). The latter is projected
to two dimensions for plotting. These objectives are distinct from predicting
UAT concepts: reconstruction quality is not classification F1 and does not
explain a classifier's predictions. A paper with high reconstruction error is
not thereby scientifically wrong, low quality, anomalous, or incorrectly
classified.

## Run the pipeline

Use the project environment from the repository root. Existing cached train
and test JSONL files are sufficient; this script does not need to download
models or reconstruct the dataset split.

```bash
python scripts/05_autoencoder_viz.py --smoke
```

The smoke run genuinely trains both small autoencoders for two epochs on a
deterministic sample of 64 training and 24 test documents. It uses up to 512
TF-IDF terms, 24 SVD components, hidden widths 32 and 16, a main latent width of
8, and PCA. Its files go under `reports/smoke_autoencoder/`. Every metrics file,
model config, and figure identifies this as a smoke check, not a benchmark.
The purpose is to verify execution, plotting, artifact saving, reloading, and
integration with explainers. The reported reconstruction values are measured
values from that tiny run; they are not evidence about full-corpus quality.

The complete experiment uses the original full-scale hyperparameters:

```bash
python scripts/05_autoencoder_viz.py
```

| Setting | Full default |
|---|---:|
| TF-IDF maximum terms | 10,000 |
| SVD dimensions | 300 |
| Encoder hidden dimensions | 1,024 and 256 |
| Direct / main bottleneck | 2 / 32 |
| Decoder hidden dimensions | 256 and 1,024 |
| Batch size | 64 |
| Maximum epochs | 60 |
| Early-stopping patience | 6 |
| Learning rate | 0.001 |
| Reconstruction validation fraction | 10% of selected training documents |
| Seed | 42 |

Full runs write to `reports/`; use `--output-dir` to preserve separate runs.
The SVD width is automatically bounded by available fitting rows and terms
when a deliberately small dataset is selected. The actual width is recorded.

```bash
python scripts/05_autoencoder_viz.py \
  --max-train 1000 --max-test 200 --epochs 10 \
  --projection pca --output-dir reports/autoencoder_trial
```

This is explicitly marked `limited_data_experiment`. For all configuration
options, run `python scripts/05_autoencoder_viz.py --help`. CUDA is used when
available; `--device cpu` forces CPU execution. The default CPU thread count is
two and can be changed with `--threads`.

## What is fitted on which documents

1. Select training and test rows deterministically, recording source indices.
2. Reserve reconstruction-validation rows within the selected training set.
3. Fit TF-IDF and SVD **only on the autoencoder optimization partition**.
4. Transform validation and test using those fitted objects and the same row
   normalization. Validation-only and test-only words cannot enter vocabulary.
5. Optimize each autoencoder on the optimization partition and select its best
   epoch by reconstruction-validation MSE.
6. Fit the main latent-space projector on selected official training documents
   only, then transform held-out test documents.

The projector is used solely for visualization after model training. Its
training population includes the internal reconstruction-validation rows;
those rows do not enter TF-IDF/SVD fitting or gradient optimization. UMAP is
used when available in `--projection auto` mode. If UMAP cannot run, the fallback
is PCA fitted on training vectors, with the actual method and fallback reason
recorded. `--projection umap` requires UMAP to succeed and raises an explicit
error otherwise. There is no joint train/test t-SNE projection.

Row L2 normalization rescales document vectors; it does not whiten individual
SVD components. MSE is consequently an error in this specific normalized
feature space, not an error in original word counts.

## Plot interpretation and the corrected coloring bug

Every paper can have several true UAT concepts. For visualization, its
"dominant" concept is the highest-frequency training concept among its true
labels. The 15 most common dominant concepts receive individual colors; other
papers receive `other`. This is a descriptive color rule, not a predicted class.

The original script mixed integer label-column indices with concept-name
strings. That caused top-category comparisons to fail and their points to be
omitted. The updated code converts labels to consistent concept-name strings,
rejects integer display categories, checks that all points are assigned, and
records plotted category counts. All selected test documents must appear in
each plot. Reducing several true labels to one color still discards part of the
multi-label structure; visual overlap is therefore not a classification error.

The historical figure names remain:

- `figures/14a_ae_latent_2d.png`: direct 2D bottleneck on test documents.
- `figures/14b_ae_latent_32d_umap.png`: main bottleneck followed by the actual
  saved projection. The title and metadata state the true width and method;
  the legacy filename can also contain an 8D/PCA smoke result.
- `figures/14c_ae_recon_curve.png`: train and validation reconstruction loss.

## Saved artifacts

The reusable bundle is at `<output-dir>/models/autoencoder/`:

| File | Purpose |
|---|---|
| `preprocess.joblib` | Fitted TF-IDF, SVD, and L2-normalization pipeline |
| `projection.joblib` | Train-fitted UMAP or PCA, supporting new-text transforms |
| `model_direct.pt`, `model_main.pt` | Autoencoder state dictionaries |
| `config.json` | Actual dimensions, hyperparameters, provenance, scope and targets |
| `label_mapping.json` | Label names, training frequencies, top names, coloring rule |
| `partition_indices.npz` | Exact optimization/validation and selected source rows |
| `projection_train_2d.npy`, `projection_test_2d.npy` | Generated 2D coordinates |
| `manifest.json` | SHA-256 and size of each bundle artifact, plus run scope |

The model config also records input/source hashes, script/module hashes,
versions, seed, device, preprocessing-fit scope and projection method. Legacy
model weights and latent arrays are also saved under `models/` using the actual
latent width in their names; a default full run retains the original `32d`
names. The metadata carries the actual configuration even where a historical
JSON model key is retained.

Artifact loading assumes trusted local artifacts. A saved joblib pipeline is
Python serialization, not an interchange format for arbitrary untrusted files.

## Inspect measured reconstruction errors

- `metrics/autoencoder_metrics.json` reports best validation epochs, histories,
  and held-out test reconstruction mean, median, and 95th-percentile MSE.
- `metrics/autoencoder_reconstruction_scores.csv` gives one row per selected
  training/test document, its source row, its optimization/validation/test
  role, and both models' reconstruction scores.
- `metrics/autoencoder_reconstruction_feature_error.csv` gives mean squared
  reconstruction error **per normalized SVD component**, separately for train
  and test. The components are mathematical dimensions, not words or concepts.
- `models/ae_reconstruction_train.npz` and `ae_reconstruction_test.npz` store
  original normalized SVD vectors, both reconstructions, and per-document,
  per-component squared errors for further inspection.

These diagnostics describe compression. They are not LIME or SHAP attributions.
The companion explainer can call the real saved SVD or reconstruction-score
function to explain those explicitly chosen numerical targets.

## Reuse on new text without retraining

```bash
python scripts/05_autoencoder_viz.py \
  --load-bundle reports/smoke_autoencoder/models/autoencoder \
  --text "We investigate star formation and galaxy evolution." \
  --output-dir reports/new_text_demo
```

The output `new_text_projection.jsonl` contains actual latent vectors, projected
coordinates, reconstruction scores and the originating run scope. Add repeated
`--text` arguments, or use `--text-file` with one document per nonempty line.

Python API:

```python
from astroconcepts.autoencoder import AutoencoderBundle

bundle = AutoencoderBundle.load("reports/models/autoencoder")
texts = ["We study exoplanet atmospheres using transit spectra."]

svd = bundle.transform_svd(texts)  # No autoencoder or projector call.
scores = bundle.score_samples(texts)  # Main AE reconstruction MSE, one scalar/document.
direct_scores = bundle.score_samples(texts, latent_dim=2)
outputs = bundle.transform_texts(texts)
print(bundle.config["main_latent_dim"])
print(outputs["projection_2d"], outputs["reconstruction_mse_main"])
```

`transform_texts` returns normalized SVD features, both latent representations,
the main 2D projection, both reconstructed vectors, per-feature squared errors,
and both per-document reconstruction errors. The default main width is 32;
smoke uses 8, so integrations should read `bundle.config["main_latent_dim"]` or
call `score_samples` without a latent argument. Empty strings are supported for
text masking by regression explainers. Empty batches return correctly shaped
empty arrays. Perturbation-based explanations of normalized SVD can be
sensitive to masking and normalization; they describe the chosen numerical
function rather than causal effects of words in the scientific domain.

## Verification

```bash
python -m unittest discover -s tests -p 'test_autoencoder*.py' -v
```

Tests cover the original category-type regression, all-point plot counts,
omitted-category rejection, exclusion of held-out words from fitted features,
train-only projection, exact artifact round-trip inference, scalar-score
agreement with saved reconstructions, empty-text behavior, and ensuring scalar
explanation calls do not invoke the projector. The smoke run exercises the
complete CLI against actual cached astronomy text. Neither replaces a full
training run or substantive evaluation of representation quality.
