# Diagnosis and validation experiments

The `e2` and `e3` commands are offline by default. They consume frozen blind
single-slot inputs, run the actual dictionary checker and pinned German spaCy
pipeline, and save predictions before joining independent labels. They never
build gold from checker outputs. Development runs, handcrafted transports and
scientific test results are different evidence populations.

## Inputs and safety boundaries

Supply a data-builder directory containing `sealed_manifest.json`,
`development_manifest.json` and `inputs/development.jsonl`. Only those files are
opened/authenticated in a development run. The general data-builder seal verifier
is deliberately **not** called: it would traverse other splits.

Gold must be supplied separately as a split-scoped JSONL export. The mixed-split
`gold/labels.jsonl` is rejected. Each row is either a complete builder `Label`
with the requested split, or a normalized evaluator `Gold` record plus a `split`
field. Every attempted ID must have exactly one label; extras, duplicates and
other splits are errors. An explicitly frozen validation subset may join against
the complete requested-split gold export, without changing its frozen IDs.
An authorized data custodian must prepare the export
without exposing other splits to development operators. This runner does not
silently read/filter a mixed gold file. Without `--gold`, commands produce useful
**blind, unscored** artifacts, not estimates of accuracy.

Primitive-feature violations, nonexistent-form status and gender-versus-case
certification are optional independent annotations. The builder's expected
morphology alone supplies none of them. Missing annotations produce null/unsupported
feature and article-split results, not invented gold.

A test run requires `--split test --approval <approval.json> --gold <test-gold.jsonl>`.
Approval is an external review artifact with `accepted: true`, `split: "test"`,
the exact `seal_sha256`, and `review_evidence_sha256`. A seal inventory is not
linguistic approval. The explicit approval requirement also covers the optional
held-out stress split. Never use scientific test outputs to change rules/prompts.

## Dictionary resources

```bash
uv run dlab evaluation resources --data <data-dir> --kaikki <source.jsonl.gz> --out runs/development-resources.json
```

Resource preparation for an accepted test split uses the same explicit
`--split test --approval <approval.json>` gate; this is never implicit in a
development import.

This imports only needed host/auxiliary source paradigms from supplied German
Kaikki bytes, preserving compressed-source hash and line/form index. It does not
read gold. Explicitly tagged finite `Flexion:` entries can have their source
pronoun wrapper removed; analytical phrases are not reduced to invented cells.
Overview pronouns and finite tags are projected conservatively. Unsupported or
multi-valued features remain unknown. Verb enumeration stays **partial**. Only
the finite, authored definite-article table has an enumeration certificate.
Consequently many ordinary verb negatives legitimately abstain.

The adapter derives *all applicable* expected comparisons from blind task facts,
not a supplied failing-skill label. A perfect auxiliary can have both auxiliary
selection and finite agreement comparisons. Article number is a fixed
non-assessed fact; nominal case is fixed when no governed-case comparison is
being tested. An explicit sentence-initial article spelling policy is bound to
the key, rather than global case folding. Resource/key preparation failures are
terminal invalid outputs, not removed rows. A resource bundle is not independent
whole-sentence grammar certification.

The tag baseline analyzes the actual reconstructed candidate and compares its
tags to the same expected facts. It does not use dictionary observed-form
validation or malformed-form rules. A task-label-copy sanity diagnostic is
reported separately. LLM inputs drop builder bookkeeping such as `skill_scope`,
pair/source/corruption identifiers and earlier validator outputs.

## Running

```bash
uv run dlab e2 run --data <data-dir> --resources runs/development-resources.json --gold <development-gold.jsonl> --out runs/diagnosis-development
uv run dlab e2 recompute --out runs/diagnosis-development
uv run dlab e2 verify --out runs/diagnosis-development
uv run dlab e2 figures --out runs/diagnosis-development
```

For transport-fixture runs, add `--mode fixtures --config <route-config.json>
--fixture-dir <recordings>`. Each recording is `<request-sha256>.json` with
`request_sha256` and a portable completion `response`. The hash binds the exact
model alias/messages/output cap payload. Missing fixtures are errors and can
never trigger network fallback. Fixture cash spend is zero **new** inference
spend; raw usage and hypothetical tariff-equivalent amounts remain separately
recorded. Fixtures do not establish provider quality or latency.

```bash
uv run dlab e3 run --data <data-dir> --resources runs/development-resources.json --gold <development-gold.jsonl> --mode fixtures --config <judge-config.json> --fixture-dir <judge-recordings> --languagetool-fixtures <lt-recordings.json> --out runs/validation-development
uv run dlab e3 verify --out runs/validation-development
uv run dlab e3 figures --out runs/validation-development
```

The LanguageTool recording map is indexed by SHA-256 of the exact request fields
`text`, `language: "de-DE"`, `enabledOnly: "false"`. Each entry has
`input_sha256` and `response`; version/policy checks are the real production
adapter. Without that option an explicitly live run contacts the configured
local LanguageTool server. Offline mode never contacts it.

Normal execution runs production construction/preflight against the **actual
candidate**, then real analyzer, LanguageTool and judge adapters with short
circuiting. The original dictionary key is never changed to the corrupt token.
The production read-only shadow adapter separately sends every actual candidate
to all three linguistic checks. No bank item is published. `not_run` is arrival
metadata, not a linguistic judgment. Missing shadow execution is an error, with
`executed: false`, never an inferred result. Input preparation errors remain in
attempted denominators.

The analyzer checks local task constraints, not whole-sentence grammar;
LanguageTool does not itself establish target-construction compatibility. Their
actual gate verdicts are nevertheless evaluated against each independently known
gold axis, without manufacturing an axis abstention from a pass/fail. A pass is
not a gold certificate. The judge's grammaticality and task-fit output axes
remain separate, even when uniqueness causes
overall rejection. Operational admission requires *every* required overall check
to pass. Blocking, abstention and technical non-serving are not conflated with
positive linguistic detection.

## Frozen panels, calls and budgets

`evaluation choose-panel --selection <pair-metadata.json> --config <panel-config.json>
--out <panel.json>` chooses matched clean/error pairs using fixed stratified
SHA-256 ordering, 50 pairs per each of seven skills, and a stratified 10% repeat
subset with two additional completions. Selection rows contain only
`example_id`, `pair_id`, `skill`, `variant`, `cluster`. The panel configuration has
`cap_usd` and `compared_routes` (a mapping to portable `Route` objects). No outputs
are used for selection. Inadequate support or an unaffordable **whole** attempt
tree produces `status: blocked`, not a quietly smaller 700-input experiment.

One development-selected frozen LLM route is supported by each live command.
Additional multi-route rankings are intentionally rejected until a dispatcher
can jointly commit and interleave every route; a pure deterministic
execution-order helper is available for that integration. Route aliases alone
are insufficient: actual model/family, capabilities, tariff and bounds are
frozen. Judge and generator families must differ.

Live runs require `--mode live --panel <frozen-panel.json> --budget-db <shared.sqlite>`
as well as the route configuration, and use **only** `LLM_BASE_URL` and
`LLM_API_KEY` for the compatible HTTP endpoint. There is no provider adapter or
hidden billable fallback. The route config has `route`, `cap_usd`,
`endpoint_retries_disabled: true`; validation also needs `generator_family` and
`languagetool_policy` (the same fields as the production `RulePolicy`). Optional
`languagetool_url` must refer to the local server. Do not store credentials in
configuration. The endpoint must disable its own inference retries.

At most three physical attempts are allowed for an initial request, plus one
schema-repair logical request with at most three attempts. Only completed
schema-invalid outputs authorize repair; transport/refusal/model drift cannot
spawn repair. Repeats are separate observations and never replace primary
predictions. Cache/replay is not used to fill live quality panels.

The full selected tree (normal plus shadow when applicable, plus repeats) is
committed before dispatch. An atomic SQLite parent container lends liabilities
to physical children without double counting. Use **one shared evaluation budget
database** across diagnosis and judge runs. Other applications/clients do not
share this database automatically; their prior/concurrent expenditure needs an
externally allocated cap, not a second supposedly shared allowance. Missing
actual usage retains unresolved liability. Actual cache-input partitions and
typed billing components are saved; reasoning is a subset of output. Unknown
tariffs are rejected. Caps without enforceable upstream liability bounds remain
operational estimates, not guaranteed invoice caps. Interruption leaves an
explicit blocked comparison and terminal unfinished IDs, not a successful-case
provider ranking.

`evaluation cost-projection --out <projection.json>` emits the illustrative
850/180 diagnosis and 750/120 judge token model using the published DeepSeek
peak tariff, with a source URL. This is a projection, not a measured pilot or a
route entitlement claim. The full 700-input design plus 70 twice-repeated items
means 840 logical requests per component. Mean tokens must not replace configured
maximum-token/tree reservations. Refresh and freeze prices before authorized
live work.

## Metrics and uncertainty

Diagnosis exact accuracy requires both outcome status and the entire certified
label set. Correct and unknown empty sets are not equal diagnoses. Outcome
accuracy, decisive coverage and conditional selective accuracy are separate.
All multilabel predictions contribute TP/FP/FN. Seven synthetic skills or three
MERLIN broad groups remain fixed in every replicate; absent-class F1 contributes
zero, while undefined precision/recall are null. MERLIN and synthetic are never
pooled. Unknown controls and invalid outputs remain in unconditional counts.

Both experiments use 5,000 paired original sentence/text cluster resamples with
seed 424242. Ordinary percentile estimates use [.025,.975]; the registered
two-comparison diagnosis family additionally emits [.0125,.9875] intervals.
These are approximate, conditional intervals, not distribution-free guarantees.
No significance stars or bootstrap sign-count p-values are emitted. Low-support
classes, MERLIN and all validation contrasts remain descriptive. A low-support
seventh class cannot be silently removed to reinterpret a six-class score as
the registered seven-class confirmatory metric. If that conflict is unresolved,
confirmatory improvement is blocked; descriptive seven-class scores remain.

Validation detection positive means an actual axis `fail`. Abstention/error do
not detect an error. Conditional-arrival tables are separate from original-panel
operational admission/non-serving rates. Corpus-silver has its own stage stratum
and becomes unknown, not independently known valid, in the primary grammaticality
admission table. Accepted counts are V/I/U: V/A and I/A are named known-valid and
observed-invalid fractions; labeled-subset ratios and full-population bounds are
also emitted. No accepted items means undefined ratios. Every zero-denominator
bootstrap draw is counted and withholds the nominal ratio interval; none is
silently dropped. Correlated pairs do not receive binomial safety certification.
The development precision lower bound is labeled post-selection engineering
information, never independent construction-uniform certification.

## Artifacts and independent audit

Each immutable output has manifest/commit/source hashes, protocol, resolved
configuration (no machine paths), environment, row-level Parquet, raw JSON,
metrics, cluster draws/distributions, logs and a complete byte/hash index.
Tables are CSV and Markdown with full-precision computations and explicit null
reasons. Saved-data figure commands write sibling SVG/series-JSON directories;
no provider is contacted. Diagnosis `recompute` is separate arithmetic code that
checks the outcome confusion matrix, per-class metrics and main metric table
exactly. It also independently checks typed token/cost totals against raw usage.
It never imports the primary metric implementation. `verify` authenticates saved
artifact bytes. It is not a declaration of linguistic gold approval.

Command names and output directories differ from a combined all-experiment
report command: these are self-contained experiment entry points. No full provider
pilot, tuned LanguageTool blocking policy, independent acceptance sample or
production-prevalence audit is implied by their implementation.
