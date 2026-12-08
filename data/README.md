# Cached astronomy data

Experiment scripts expect three JSONL files in `data/data_cache/` relative to the
project root: `train.jsonl`, `val.jsonl`, and `test.jsonl`. The cache is local
runtime data and may be absent from a clean checkout. Normal training, prediction,
and explanation do not download data or regenerate missing files.

To create the cache, run this from the project root:

```bash
python scripts/01_split_data.py
```

The script downloads `adsabs/SciX_UAT_keywords` from Hugging Face and creates
label-aware splits. The previously used corpus contained 16,475 training papers,
1,899 validation papers, and 3,328 test papers, with 1,864 observed labels.
Set `ASTROCONCEPTS_CACHE` to use a cache in another location.

The synthetic software fixtures in `examples/smoke_data/` are separate from the
astronomy corpus and must not be used to claim model performance. Rebuilding the
cache can invalidate saved models, split fingerprints, and evaluation results.
Keep the original splits for comparable runs, or use a separate project copy for
a new experiment.
