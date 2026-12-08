# LIME and SHAP: local explanations for AstroConcepts

## What this extension adds

`scripts/06_lime_shap.py` explains a **frozen, saved predictor**. It loads the same
fitted preprocessing, label order, model weights, and decision threshold through
`astroconcepts.inference.load_predictor`. It does not train a new classifier or
adjust a threshold on the documents being explained.

Two actual explanation libraries are used: **LIME** and **SHAP**. No coefficient
lookup, gradient score, SVD loading, or hand-built linear approximation is
presented as a LIME or SHAP result. Each result records the implementation and
installed library version. An unavailable library or checkpoint produces a
readable error; the script never substitutes a different model or explainer.

The extension supports these targets:

| Adapter name | Output being explained | Meaning of a positive token contribution |
|---|---|---|
| `naive_bayes` | Independent probability of one astronomy concept | Raises that concept's probability |
| `logistic_regression` | Independent probability of one astronomy concept | Raises that concept's probability |
| `lstm` | Independent sigmoid probability from the saved BiLSTM | Raises that concept's probability |
| `gru` | Independent sigmoid probability from the saved BiGRU | Raises that concept's probability |
| `astrobert` | Independent sigmoid probability from fine-tuned AstroBERT | Raises that concept's probability |
| `svd` | One normalized SVD coordinate | Raises the selected coordinate |
| `autoencoder_2d` | Reconstruction mean squared error using the 2D bottleneck | Raises reconstruction error |
| `autoencoder_32d` | Reconstruction mean squared error using the main bottleneck | Raises reconstruction error |

The main autoencoder bottleneck is normally 32D; the adapter reads the dimension
from the saved bundle. An SVD or autoencoder explanation is an explanation of
**representation or reconstruction**, not a predicted astronomy concept. SVD
component signs have no inherent scientific meaning, and higher reconstruction
error does not automatically mean a paper is scientifically unusual or wrong.

## How LIME is implemented

For a classifier, the program calls
`lime.lime_text.LimeTextExplainer` with `bow=False` and whitespace tokenization.
Every token occurrence is a separate feature, so repeated terms retain their
positions. For a selected concept with probability `p`, the prediction wrapper
returns `[1 - p, p]`. This is an independent binary explanation of that concept;
it does not apply a softmax across the 1,864 concepts.

LIME samples local text perturbations and fits its weighted local surrogate. The
underlying classifier stays unchanged. The JSON exports the signed surrogate
weights, intercept, surrogate prediction at the original text, weighted local
R², and absolute prediction error at that text. The R² describes fit **within
the sampled, distance-weighted neighborhood**; it is not held-out classifier
accuracy or a guarantee that the explanation remains valid for other papers.

Upstream `LimeTextExplainer` is classification-only; it does not accept a
`mode="regression"` argument. For the SVD and autoencoder targets, this project
uses the actual `lime.lime_tabular.LimeTabularExplainer(mode="regression")` on
binary token-presence features. A wrapper reconstructs each perturbed text and
calls the same saved scalar predictor. The two-row binary background establishes
masked/present categories, not additional astronomy training records. These
weights remain in the coordinate or reconstruction-error units of the selected
target. The implementation name in each output makes this distinction explicit.

The requested number of LIME features is a cap on features in the local
surrogate, not an input truncation setting. Unselected token positions receive
zero in the exported surrogate table and have
`selected_in_surrogate: false`.

## How SHAP is implemented

The program calls `shap.Explainer` with `algorithm="permutation"` and an actual
`shap.maskers.Text` masker. It explains the selected probability or scalar
output in its original units. Multiple selected targets share the same
perturbations and prediction cache. Only the chosen output columns are passed
to SHAP, which reduces output size for the 1,864-label classifiers.

The report includes:

- The baseline score for the masked text.
- A signed attribution for each text segment.
- The sum of those attributions.
- The reconstructed output, `base_value + sum_attributions`.
- The additivity residual, `original_score - base_value - sum_attributions`.

A small additivity residual checks the allocation arithmetic. **It does not
measure the predictive fidelity of a local surrogate**, and must not be compared
with LIME R² as if they were the same metric. Permutation SHAP estimates can
change with the evaluation budget and random seed. The program does not compute
SHAP interaction values, so neither its token plots nor their aggregates support
claims about token interactions.

One permutation cycle requires at least `2 * token_count + 1` evaluations. If
`--max-evals` is smaller, the program prints a warning and raises the effective
budget to this minimum. Both requested and effective values are recorded.
The cache can make the actual number of distinct model evaluations lower than
the budget, especially for short texts or repeated perturbations.

## Tokenization, masking, and model input limits

Explanation features are whitespace-separated token occurrences. Astronomy
punctuation, formula fragments, hyphenated expressions, and embedded markup
remain intact: for example `C/N`, `He<SUP>2+</SUP>`, and `[O-III]` are not split
by punctuation. These explanation features are intentionally separate from a
classifier's internal subword tokenizer or its fitted TF-IDF tokenization.

Perturbation masking replaces a selected token with `[MASK]`. LIME and SHAP use
this same visible mask string, though their sampling and fitting procedures
differ. SHAP's mask string includes surrounding spaces to prevent a masked
segment from merging with its neighboring word. The mask is processed by the
saved model's normal preprocessing. It can
be an unknown token for word models or an out-of-distribution pattern; it is not
automatically neutral. SHAP's baseline is the masked version of this particular
text, not the corpus mean score.

The full user-provided text is preserved in JSON and HTML. The explanation
layer does not silently shorten it. `input_info` reports the predictor's actual
input-token count, maximum length, and whether its inference pipeline truncates
the original text. If an adapter supplies no input inspection method, the report
explicitly says truncation status is unknown. Perturbation and deletion may
change the model's internal tokenization and which words fall within its length
limit; interpret attributions with this limitation in mind.

Source positions are zero-based character offsets with an exclusive end.
LIME uses the exact whitespace token spans. SHAP text segments can include
adjacent whitespace, so its spans may differ slightly. If an exact source span
cannot be located, it is recorded as null rather than invented. All supplied
text is HTML-escaped in the standalone report.

## Running the explanations

Run commands from the project root after installing the project dependencies.
The `--help` command works without PyTorch, LIME, or SHAP installed:

```bash
python scripts/06_lime_shap.py --help
```

Explain an included test document using the saved AstroBERT checkpoint:

```bash
python scripts/06_lime_shap.py \
  --model astrobert --split test --indices 6 \
  --methods lime shap --top-labels 1 \
  --num-samples 256 --max-evals 512 \
  --output-dir reports/explanations/astrobert_test6
```

Explain a short custom text, which is useful for an inexpensive first check:

```bash
python scripts/06_lime_shap.py \
  --model astrobert \
  --text "Solar wind interacts with the lunar surface." \
  --labels "solar wind" \
  --methods lime shap --num-samples 64 --max-evals 64 \
  --device cpu --batch-size 4 \
  --output-dir reports/explanations/solar_wind
```

For multiple available classifiers and identical examples:

```bash
python scripts/06_lime_shap.py \
  --models naive_bayes logistic_regression lstm gru astrobert \
  --split test --indices 6 12 \
  --labels "galaxy evolution" \
  --methods lime shap --seed 42 \
  --output-dir reports/explanations/model_comparison
```

The baseline and RNN training scripts must export their fitted checkpoints
before those adapters can load them. Metrics files alone are not sufficient to
explain a model. `--models all` explicitly requests all eight adapters, including
the representations. It fails with the name of any missing artifact instead of
quietly omitting it. The autoencoder bundle must first be produced by
`scripts/05_autoencoder_viz.py`.

The CLI checks required artifact files before loading weights, then loads,
explains, and releases one model at a time. This avoids keeping all classifier
weights in memory together. Each completed case is saved incrementally. The
HTML visibly reports each model's artifact scope and actual main autoencoder
dimension, including a prominent notice for a smoke-test model.

Explain the first SVD component and autoencoder reconstruction separately:

```bash
python scripts/06_lime_shap.py \
  --model svd --split test --indices 6 --label-indices 0 \
  --methods lime shap --output-dir reports/explanations/svd

python scripts/06_lime_shap.py \
  --model autoencoder_32d --split test --indices 6 \
  --methods lime shap --output-dir reports/explanations/autoencoder
```

Other useful arguments:

| Argument | Behavior |
|---|---|
| `--text-file paper.txt` | Treats the complete UTF-8 file as one input text |
| `--indices 0 6 12` | Selects zero-based rows from the fixed cached split |
| `--labels "star formation"` | Explains an explicit concept/output name |
| `--label-indices 0 7` | Explains explicit output columns |
| `--top-labels 2` | Selects the two highest probabilities, or largest absolute regression scores |
| `--num-features 20` | Caps the LIME surrogate's selected token features |
| `--deletion-k 3` | Removes up to three positively weighted tokens for the diagnostic below |
| `--deletion-k 0` | Disables deletion diagnostics |
| `--model-dir PATH` | Overrides the model adapter's artifact directory |
| `--checkpoint PATH` | Supplies a single-model checkpoint override |
| `--project-dir PATH` | Uses that project's cache and model artifacts |

Named targets can differ between classifier and representation adapters, so use
separate commands when their output names differ. Without explicit targets, the
script selects outputs from the model scores, never from ground-truth labels.
Cached labels are shown only for context. No threshold, model, or explanation
setting is optimized against test labels by this script.

## What the output contains

Each output directory includes:

- `index.html`: a self-contained report with embedded PNG plots, escaped source
  text, model input limits, target scores, signed token tables, and diagnostics.
- One JSON file per model/case, containing provenance, settings, target scores,
  signed influences, exact source spans, and prediction work counts.
- `token_influences.csv`: a long-form table across all cases, methods, and targets.
- Separate PNG plots of positive and negative influences.
- `aggregate_mean_absolute_influence.csv` and aggregate PNGs.
- `manifest.json`: the generated artifact inventory and named cases.

Positive plot bars raise the selected output; negative bars lower it. For a
classifier this is the target concept's probability. For an autoencoder target,
a positive bar increases reconstruction error, so positive does not mean good.
Probability scores from imbalance-weighted neural training are not guaranteed
to be calibrated confidence estimates.

Aggregates are grouped by model, target, explanation method, and score units.
For each exact token string, absolute contributions from repeated occurrences
are summed within a case and then averaged over the explicitly named cases in
that group; absent tokens contribute zero. A single-case aggregate is still
only a single-case result. It is neither corpus-wide importance nor interaction
analysis, and values from different models or methods should not be assumed
directly comparable.

## Descriptive deletion diagnostic

For each method and target, the script removes up to `--deletion-k` tokens with
the largest positive weights and measures the change in the same frozen
output. It also removes the same number of tokens selected by one seeded random
draw as a comparator. Both sets of positions, scores, and score drops are
recorded. If there are no positive weights, the diagnostic is explicitly marked
not applicable.

This is a limited perturbation check. It can show that the chosen tokens affect
the model's score under this deletion, but it is not causal evidence or a
statistically validated faithfulness benchmark. Deletion can change grammar,
move later tokens within a truncation window, or create unrealistic scientific
text. A random comparator based on one draw has substantial variability.

## Reproducibility and resource use

The seed controls LIME neighborhoods, SHAP permutation sampling, and the random
deletion comparator. Model inference is controlled by the common adapter.
Repeated perturbed strings are cached and predictions are sent to the model in
batches capped by `--batch-size`. `prediction_work` records requested rows,
distinct evaluated strings, and actual model batch calls.

A full abstract can contain hundreds of explanation tokens. The minimum SHAP
budget can therefore exceed 500 evaluations. Applying both methods to several
labels and several neural models can be slow, particularly on CPU. Start with
one short text and one target, then choose a larger budget for a documented
analysis. Larger samples and repeated seeds allow sensitivity checks; the
default budget is an engineering starting point, not a convergence claim.

Library versions must be compatible with NumPy. In particular, older SHAP
releases can fail during import on recent NumPy versions. Use the release's
tested requirements. The program reports an import error instead of silently
switching to a different interpretation method.

## Verification

`tests/test_explain.py` uses a transparent frozen classifier and signed regression
model with the actual LIME/SHAP libraries. It checks independent multilabel
probabilities, positive/negative attribution signs, SHAP additivity on additive
outputs, genuine regression explanations, source-span preservation, seeded
repeatability, model-evaluation caching, budget reporting, and safe standalone
HTML exports. It does not assert that an explanation method is universally
faithful merely because its arithmetic passes.

```bash
python -m pytest tests/test_explain.py -q
```

These mathematical tests complement checks using actual saved AstroConcepts
models. Retraining is not required to explain an already available checkpoint.

## Relationship to the existing autoencoder script

An autoencoder learns to reconstruct its numerical input through a constrained
latent representation. Its 2D plot describes the learned geometry, and a fitted
linear proxy describes that proxy's mapping. Neither is automatically a LIME
or SHAP explanation of the original classifier. This extension supplies the
explicit perturbation calls and provenance needed for actual LIME/SHAP results.
The representation targets above describe the fitted TF-IDF/SVD/autoencoder
pipeline itself; classifier targets explain their own saved model pipelines.

## Primary references

- LIME package API, including text and tabular explainers:
  https://lime-ml.readthedocs.io/en/latest/lime.html
- Official LIME source (`LimeTextExplainer`):
  https://github.com/marcotcr/lime/blob/master/lime/lime_text.py
- SHAP text masker API:
  https://shap.readthedocs.io/en/latest/generated/shap.maskers.Text.html
- SHAP permutation explainer API:
  https://shap.readthedocs.io/en/latest/generated/shap.PermutationExplainer.html
- SHAP permutation explanation and efficiency discussion:
  https://shap.readthedocs.io/en/latest/example_notebooks/api_examples/explainers/Permutation.html
