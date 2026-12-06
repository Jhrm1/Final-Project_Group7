# Cached astronomy data

The experiment scripts read the included JSONL splits from `data/data_cache/`
relative to the project root. The original cache contains 16,475 training papers,
1,899 validation papers and 3,328 test papers, with 1,864 observed label outputs.
These original split files are included unchanged in this release.

Set `ASTROCONCEPTS_CACHE` to override the default cache location. The explicitly
synthetic software fixture in `examples/smoke_data/` is separate from this corpus
and must not be used to claim model performance.

To deliberately regenerate the cache, run `python scripts/01_split_data.py` from
the project root. Its source is `adsabs/SciX_UAT_keywords` on Hugging Face and
regeneration requires internet access. Rebuilding the cache can invalidate saved
models, split fingerprints and evaluation results; use a separate project copy
for a new experiment. Normal prediction and explanation use the included files
and do not regenerate data.
