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

The original audit used the pinned `lexeme_reference.txt`. The revision in `configs/duolingo-tags-v2.json` adds exact German symbol declarations from Apertium's `apertium-deu.deu.dix`, commit `69e04192704a10e83d20c1f6008ef1544e542328`. Each entry cites its declaration selector; the map records the exact URL, file and SHA-256. The primary [Apertium symbol documentation](https://wiki.apertium.org/w/index.php?title=List_of_symbols&oldid=75686) is also cited. Documented additions cover nominative, accusative, dative, positive degree, strong/mixed/weak inflection, attributive/predicative function and postpositions. Exact Duolingo `@` extensions and `suff` remain omitted because the cited declarations do not establish their meaning; similar names are not evidence of equivalence. Explicitly undetermined values and wildcards remain missing. Compounds and unsupported structures remain an accepted `unknown_lemma` stratum with base information only; no rows are removed for this reason.

Acquire the primary dictionary only through an explicit fetch, then resolve the original audit without editing its immutable output:

```powershell
uv run dlab resources freeze --only apertium_tags --run e1-tag-sources
uv run dlab e1 resolve-audit --audit-run e1-audit --run e1-audit-resolution
uv run dlab verify e1-audit-resolution --run e1-audit-resolution
```

The resolution records old/new mapped-row coverage, every remaining tag, and hashes of the fixed pair/row sensitivity selectors. The dictionary itself stays in ignored data; no corpus is redistributed.

Cumulative unit histories may predate the observation window. They must never be summed across observations. The proposed personal aggregates start at zero and sum strictly earlier **session** counts. The audit compares each German raw unit's chronological counters with its previous counter plus previous session; equal timestamps are counted separately.

**Maintainer decision, 2026-10-16 UTC:** the 19,913 insufficient-increment transitions are accepted as a source limitation, not data to repair. This dataset samples traces, so increments larger than the preceding session can reflect activity outside the sample. Smaller increments and decreasing counters are source inconsistencies. The unchanged primary analysis retains every otherwise eligible row and uses source counters as given, exactly as the reference does. No counter repair or invented activity is allowed. This finding no longer blocks model claims; approval and timestamp are recorded in `experiments/e1/findings.json` and the new resolution run's `findings.json`. The original audit remains untouched.

An additional registered sensitivity excludes **all final held-out prediction rows** for any user-lexeme pair with an inconsistent strict-timestamp transition, rather than excluding only the affected transition. It is evaluation-only: use frozen primary predictions, without refitting, new selection, or recomputing personal histories. Recompute per-user means and the same paired-user bootstrap on eligible rows, explicitly reporting users with no remaining rows. Report it beside the primary comparison; it never replaces the primary analysis, metrics or decision rule. No German model has yet been fitted or scored.

## Test boundaries

Authored numeric and lexeme examples are handcrafted, not copied corpus rows. Real-data tests read frozen local resources and explicitly skip when unavailable. Default tests prohibit socket connections and transport commands; no downloads, secrets, model calls, or simulated learning claims are hidden behind fixtures. Slow full-CSV verification is an explicit CLI operation. Modern-model training, gradient checks and causal feature construction remain unimplemented. Reference reproduction is separate from that future workflow.

## Exact-byte checkouts

`.gitattributes` keeps vendored bytes untransformed (`vendor/** -text`) and uses LF for source text. The frozen JSON recipes are an explicit CRLF exception: their registered hashes identify those bytes, so `fixtures/manifests/*.json text eol=crlf` deterministically restores them on every checkout. `uv.lock` remains LF. This preserves the existing registration without changing hashes, even when automatic newline conversion is enabled. The checkout test clones the committed baseline into an external temporary scratch directory, verifies the default conversion problem, overlays the proposed uncommitted attributes, forces a fresh checkout, and runs a standard-library vendored-file hash verifier in that checkout. The overlay is explicit: without staging or committing, the clone cannot contain a commit that includes new attributes. This tests their checkout behavior, not a nonexistent new commit.

## Reference reproduction

The MIT-licensed `delearn.reference.compat` is generated from the pinned source by the complete compatibility recipe in `porting.py`. Changes are restricted to text/binary I/O, `intern`, iterator APIs, narrowing an overflow handler under valid input invariants, and preserving Python 2's left-to-right floating accumulation (Python 3.12 changed float `sum`). The predictor, feature order, target/prediction clipping, defaults, coordinate rates and three sequential weight updates remain unchanged. The port's exact diff is saved in the parity run.

```powershell
uv run dlab e1 reference-parity --rows 10000 --seed 1729 --run e1-reference-parity
uv run dlab e1 reference --full --seeds 1729,2718,31415 --run e1-reference-full
uv run dlab verify e1-reference --run e1-reference-full
```

Before a full run, measure the ordinary object representation on 100,000 real rows, project its full-data RSS, and prove that memory-mapped reconstruction preserves every consumed field and feature in the same order. The parity run checks every update on that 100,000-row representation, including changed weights, feature counters and predictions at absolute tolerance 1e-10. It also compares the requested small slice's four-decimal outputs under its own saved common permutation. These are representation/port checks, **not cross-runtime parity**.

No Python 2 interpreter is required. When none is available, report **source-port reproduction, cross-runtime parity unverified**; do not claim bit-exact original-runtime reproduction. All registered seeds run one shuffled training pass on the first 11,568,803 original rows and score the remaining 1,285,423. Actual permutations, pre-score fitted coefficients, final weights, full-precision predictions, source-format four-decimal outputs, timing and peak RSS are saved. The source uses language-qualified lexeme strings as released; the revised tag parser is not used by the reference.

The source's function named `spearmanr` actually computes raw-value correlation. Preserve it as `reference_cor_raw_p` and `reference_cor_raw_h`; report genuine rank correlation separately. The paper's HLR row reports rounded MAE 0.128, AUC 0.538 and half-life rank correlation 0.201. The companion R recipe rounds serialized session fractions into binary labels and chooses ROC direction from class medians. Its compatible AUC and rank-correlation diagnostics are labeled separately from modern trial-weighted metrics; R itself is not required or claimed to have run. Only MAE has a registered investigation range, [0.12, 0.14], not an equality tolerance or permission to tune. Other published metrics are comparison values without prespecified acceptance bands.

Verification independently recomputes full-output metrics, regenerates every saved permutation, checks positional selectors and update counts, and reconstructs predictions for fixed raw CSV test records using saved coefficients. No German model selection, fitting or final comparison is executed by these commands.
