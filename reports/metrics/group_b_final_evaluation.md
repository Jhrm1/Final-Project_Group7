## Issue #9 · Frozen Group B test evaluation

Evaluated the matched BiLSTM and BiGRU baselines from Issue #7 and the validation-selected BiGRU from Issue #8 on the fixed shared test split with 3,328 documents and 1,864 labels. All three runs used seed 42, one recurrent layer, and dropout 0.30. Checkpoint epoch and global threshold were frozen using validation Macro-F1. Predictions use the frozen threshold and fall back to the top-ranked label when the threshold yields an empty set.

| Model | Hidden size | Checkpoint epoch | Threshold | Validation Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| BiLSTM baseline | 128 | 23 | 0.70 | 0.1018 |
| BiGRU baseline | 128 | 22 | 0.70 | 0.1264 |
| BiGRU selected on validation | 256 | 23 | 0.60 | 0.1361 |

### Test results

| Model | Macro-F1 | Micro-F1 | P@1 | P@3 | P@5 | R@1 | R@3 | R@5 | Head F1 | Torso F1 | Tail F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + Naive Bayes | 0.1860 | 0.3439 | 0.6328 | 0.4757 | 0.3868 | 0.1831 | 0.3836 | 0.5014 | 0.4803 | 0.3406 | 0.1486 |
| TF-IDF + Logistic Regression | 0.2073 | 0.3880 | 0.6761 | 0.5112 | 0.4140 | 0.1960 | 0.4106 | 0.5370 | 0.5742 | 0.3943 | 0.1620 |
| BiLSTM baseline | 0.1036 | 0.2523 | 0.4663 | 0.3458 | 0.2850 | 0.1329 | 0.2761 | 0.3693 | 0.4943 | 0.2566 | 0.0661 |
| BiGRU baseline | 0.1249 | 0.2938 | 0.5340 | 0.3887 | 0.3169 | 0.1520 | 0.3154 | 0.4155 | 0.5319 | 0.2958 | 0.0832 |
| BiGRU selected on validation | 0.1416 | 0.3272 | 0.5772 | 0.4135 | 0.3383 | 0.1638 | 0.3327 | 0.4412 | 0.5493 | 0.3264 | 0.0967 |

- Matched architecture comparison (BiGRU minus BiLSTM): +2.13 percentage points Macro-F1.
- Validation-selected BiGRU minus matched BiGRU: +1.67 percentage points Macro-F1.
- Architecture search budget: one BiLSTM configuration and four BiGRU configurations (one matched baseline and three single-setting variants).
- Group A rows are the existing reported references for the shared test split.

### Analysis

- With matched settings, BiGRU improved Macro-F1 from 0.1036 to 0.1249 and Micro-F1 from 0.2523 to 0.2938. Its mean F1 increased in all three label-frequency bins.
- The validation-selected BiGRU improved over the matched BiGRU on both F1 scores and all six ranking metrics. Its strongest ranking result was P@1 of 0.5772, meaning the highest-ranked label was correct for about 58% of test documents.
- The tail contains 1,506 of 1,864 labels (80.8%), each with fewer than 50 training examples. The selected BiGRU reached 0.5493 head F1 and 0.0967 tail F1. Since Macro-F1 gives every label equal weight, the tail accounts for about 5.27 of the 6.57 percentage points separating this BiGRU from Group A's Logistic Regression in test Macro-F1.
- The Group A scores come from the repository's existing baseline metrics. The Group B checkpoints and cached splits were checked by fingerprint and label order before test inference.

Test split SHA-256: `acbcf833847f926c3681febac95a4616fe492f85daf97023e3ced675869d3453`.
