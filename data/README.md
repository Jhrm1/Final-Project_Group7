# Local data

The experiment scripts read cached JSONL splits from `processed/`. Generate
them with `python scripts/01_split_data.py`; the source is
`adsabs/SciX_UAT_keywords` on Hugging Face. Dataset files and generated
metadata are intentionally excluded from version control.

Set `ASTROCONCEPTS_CACHE` to override the default cache location.
