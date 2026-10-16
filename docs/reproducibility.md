# Reproducibility and audit evidence

## Artifact boundaries

Public files contain software, authored tests, manifests, and research registration. Dataset records and generated evidence belong only in ignored `data/` and `runs/`. Secrets are never accepted in ordinary configuration. There are no live model calls in the implemented workflow.

`dlab doctor --offline` checks the Python version, installed dependency versions, and public-file scan. `dlab verify bootstrap` checks serialization, seeds, canonical configuration hashes, time conversion, and research registration. `uv.lock` pins the complete Python environment. The public scan considers tracked **and nonignored untracked** files; staging is not required.

## Immutable runs

Each execution creates a new `runs/<id>/` directory exclusively; existing IDs are rejected. Relevant files include:

- `manifest.json`: schema version, command (external import paths redacted), timestamps, status, exit code, seeds, hashes, resource identities, and code provenance.
- `source_inventory.json`: SHA-256 of every public candidate file, including unstaged work. Before a first commit, `code_commit` is explicitly null; the inventory supplies reproducible byte identity instead.
- `preregistration.json`, `config.resolved.yaml`, `environment.json`: frozen snapshots.
- `stdout.log`, `stderr.log`: command evidence. Failed operations retain a failed manifest without swallowing the exception. Error logs record exception types rather than potentially private OS paths.
- `artifact_index.json`: file inventory, sizes, and hashes; explanations for inapplicable model outputs.

Verification recomputes artifact hashes and configuration/seed round trips, compares current public source bytes and dependency lock, then checks resource hashes. Changed code requires a new run. Verification writes a separate immutable evidence record rather than changing the target. The artifact index deliberately excludes its own hash to avoid a circular digest.

## Audit outputs

`audit.json` records actual raw and retained denominators, source bytes, schema types, missingness and conversion failures, target-difference quantiles, lag distribution, ties and backwards observations, identity mappings, unknown/wildcard tags, and history diagnostics. Large findings are saved as Parquet rather than truncated summaries. `sample_rows.json` preserves 20 selected raw CSV records, raw fields, typed fields and parser results. Selection is reproducible using PCG64 seed 31415, plus the first German wildcard and missing-surface cases.

The modern exclusion ledger records zero-based original source row IDs and every exclusion reason. Exact duplicates mean identical UTF-8 CSV record bytes after removing the line terminator; record SHA-256 is the selector. Earliest copies are retained. The reference input never uses the exclusion ledger or the processed table. No language rows are removed from the full reference input.

History diagnostics cover every language, bounded in memory one language at a time. The verifier performs a second full recount using the standard-library CSV reader, independently of Polars, and checks the 20 deterministic raw selectors against the compressed source. It independently computes all German history-transition counts with Python integer arithmetic and chronological tuples. It also verifies processed-table hashes and retained/excluded denominators. The run retains its own processed table and parent-resource snapshot, so a later audit may update the working data cache without modifying earlier evidence.

## Parser and history limitations

The versioned, anchored grammar accepts `surface/lemma<pos><modifiers>`. The documented `<*sf>` surface marker becomes null. Wildcard tags never create coordinates. A missing surface retains the lemma identity, but has no morphology coordinates or surface/form indicator. The POS can remain in the structured identity; it is not a separate no-surface feature. No surface-based inference is performed.

Only tags listed in the pinned `lexeme_reference.txt` are mapped; explicitly undetermined values are omitted. The source reference does not document every German tag (including several case/inflection tags). All unsupported tags are enumerated and omitted, not guessed. Compounds and unsupported structures become an explicit `unknown_lemma` stratum; numeric-valid rows remain available with base features. A future documented map revision must be frozen before feature construction and scoring.

Cumulative unit histories may predate the observation window. They must never be summed across observations. The proposed personal aggregates start at zero and sum strictly earlier **session** counts. The audit compares each German raw unit's chronological counters with its previous counter plus previous session; equal timestamps are counted separately. Negative increments or counter decreases are not repaired, filtered away, or explained as established facts. When found, `findings.json` blocks model claims pending an owner decision. Passing an audit verifier means its evidence and counts are reproducible, not that source logging semantics are resolved.

## Test boundaries

Authored numeric and lexeme examples are handcrafted, not copied corpus rows. Real-data tests read frozen local resources and explicitly skip when unavailable. Default tests prohibit socket connections and transport commands; no downloads, secrets, model calls, or simulated learning claims are hidden behind fixtures. Slow full-CSV verification is an explicit CLI operation. Future training, mathematical gradient/parity checks, causal feature construction, and independent prediction-metric checks are registered but not implemented by this bootstrap.
