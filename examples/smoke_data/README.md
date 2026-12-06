# Synthetic Group B integration fixture

These four training, two validation, and two test records reproduce the small
fixture used to check the Group B runner interfaces. A and B are artificial
labels; they are not UAT concepts. Validation and test records intentionally
overlap with training to keep this a minimal software integration fixture.

This data is unsuitable for measuring prediction quality, comparing scientific
models, selecting production settings, or reporting project performance.
Any model trained on it must be labelled a smoke/demo model. The original
end-to-end runner check created temporary checkpoints and removed them when
the check completed; no trained checkpoint from that run was retained.

Two separately trained, one-batch smoke checkpoints are retained under
`examples/smoke_models/lstm/` and `examples/smoke_models/gru/` to exercise the
inference and explanation adapters. Both explicitly record
`is_smoke_run=true` and the scope `smoke_nonbenchmark`.

The actual integration commands and validation outcomes are recorded in
`reports/validation/group_b_integration.json`. The file fingerprints there
identify the exact train, validation, and test JSONL content.

Set `ASTROCONCEPTS_CACHE` explicitly to this directory only for a deliberate
software check. Do not replace the full project cache with these files.
