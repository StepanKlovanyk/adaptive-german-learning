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
The explicitly invoked data-builder `export-gold` command may mechanically
partition the shared artifact by split into isolated files and a checksum index.
It never prints label rows. Run it only on a private worktree copy/build; the
original dataset stays read-only. Normal development scoring never reads the
mixed artifact or the test export. Without `--gold`, commands produce useful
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

The separated-head projection revision keeps the **full lexical lemma**. It can
project an explicit finite source cell such as a head plus particle, including a
recognized Flexion subject wrapper, only when blind task facts identify that
particle and its base relation. The cell is marked separable and remains partial;
its original source line/form index is retained. Key preparation verifies the
supplied `svp` fact, the exact particle span outside the gap, the corresponding
unchanged candidate span, and the full-lemma/base relation. It passes that particle
to the existing analyzer guard. No head is invented by stripping a lexical prefix,
no base-paradigm forms are borrowed into a compound paradigm, and analytical or
nonfinite phrases do not become finite head cells. Unsupported complete joint
answer tuples remain preparation failures, even when one answer has support.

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
SHA-256 ordering: 50 pairs for each of six non-passive skills and **all realized**
passive pairs plus their matched controls. Passive is descriptive and outside the
confirmatory family. `--dataset merlin` takes all realized complete MERLIN pairs,
also descriptive. The repeat subset has two additional completions: nearest 10%
overall, apportioned proportionally across skill × variant strata by largest
remainders, with deterministic hash ties. This states the necessary integer
rounding instead of padding sparse strata. Selection rows contain only
`example_id`, `pair_id`, `skill`, `variant`, `cluster`. The panel configuration has
`cap_usd` and `compared_routes` (a mapping to portable `Route` objects). No outputs
are used for selection. Inadequate support or an unaffordable **whole** attempt
tree produces `status: blocked`. The panel records actual input/repeat counts;
there is no fixed 700-input claim and no duplication or support-driven fallback
in the six fixed-size strata.

One development-selected frozen LLM route is sufficient. Multi-route dispatch
is **not needed** by this protocol; additional route rankings are not produced.
Route aliases alone are insufficient: actual model/family, capabilities, tariff
and bounds are frozen. Judge and LLM generator families must differ. Corpus-based
evaluation has no LLM generator; that absence is recorded, not an invented family
independence experiment.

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
actual usage retains unresolved liability. The pilot subcap is another atomic
cohort allocation in the same database, so concurrent/repeated pilot panels do
not each acquire a new USD 3 allowance. Actual cache-input partitions and
typed billing components are saved; reasoning is a subset of output. Unknown
tariffs are rejected. Caps without enforceable upstream liability bounds remain
operational estimates, not guaranteed invoice caps. Interruption leaves an
explicit blocked comparison and terminal unfinished IDs, not a successful-case
provider ranking.

The total evaluation cap is **USD 40**, including the development pilot. The
pilot has its own **USD 3** hard pre-dispatch tree limit; estimates are printed
before constructing the transport. An additional bounded-round ceiling can be
shared across pilots using `--spend-scope <stable-round-name> --spend-cap-usd 0.10`.
It is persisted in the same ledger and atomically gates each physical allocation
against ceiling-rounded accrued spend plus active/unresolved maximum liabilities.
Restarting or changing panels does not reset it; its cap is immutable. The ordinary
global/pilot-cohort full-tree reservations remain required and unchanged. The round
ceiling can refuse later attempts before dispatch; such failures stay in logical
request denominators rather than promising an entire retry tree fits that smaller
ceiling. Supply both arguments or neither. The external gateway must run with its own
physical-attempt limit set to one. Provider credentials belong only in that
process environment; the application receives only endpoint URL/local credential.

`evaluation pilot --data <development-data> --selection <development-selection.json>
--config <frozen-route.json> --budget-db <shared.sqlite> --out <pilot-run>` selects
one hash-ordered pair per realized development stratum and measures both baseline
and judge calls. No gold is passed to inference; no test split option exists.
Every physical attempt is durably charged or retained unresolved. Unknown usage
or model drift stops further pilot dispatch. Raw responses, validity, actual
identity, typed tokens, latency distributions and spend are saved.
`evaluation audit-calls --out <pilot-run>` independently recomputes typed usage
and cost arithmetic; `evaluation figures --out <pilot-run>` draws saved latency,
output-validity and measured-cost charts without inference. Output validity is a
schema/format metric, not linguistic accuracy.

`evaluation cost-projection --pilot-run <synthetic-pilot> --merlin-pilot-run
<merlin-pilot> --config <frozen-route.json> --panel-items <assumed-inputs>
--repeat-items <assumed-repeats> --merlin-items <assumed-inputs>
--merlin-repeat-items <assumed-repeats> --out <projection.json>` uses measured
initial-attempt token means, without assuming cache savings. All physical-attempt
distributions and repair/retry outcomes remain separately recorded. It also prices the
complete bounded trees for baseline, normal plus shadow judges and repeats,
including prior pilot accrual against the same total cap. Counts are projections
until authorized test selection; this command does not select or read tests.
Without pilot arguments, the command emits a clearly illustrative token model.
Measured means never replace maximum-token/tree reservations.

## Frozen multi-cohort commands and technical recovery

A single `e2 batch` command covers the frozen diagnosis cohorts, and a single
`e3 batch` command covers the validation cohorts. Both use the same **existing**
USD 40 ledger, including previous attempts and unresolved liabilities; a live
batch refuses a missing, empty, or differently capped ledger. No invocation
implicitly creates a fresh live spending allowance.

First export an anchor of the verified existing history (this makes no model
calls). Keep it unchanged in the later batch specifications:

```bash
uv run dlab evaluation ledger-anchor --budget-db runs/evaluation-pilot/evaluation-budget.sqlite --out runs/prior-evaluation-spend.json
uv run dlab e2 batch --plan runs/diagnosis-batch.json --out runs/diagnosis-test --estimate-only
uv run dlab e3 batch --plan runs/validation-batch.json --out runs/validation-test --estimate-only
# Only after accepted data, development freeze, explicit authorization and pricing:
uv run dlab e2 batch --plan runs/diagnosis-batch.json --out runs/diagnosis-test
uv run dlab e3 batch --plan runs/validation-batch.json --out runs/validation-test
```

Each batch JSON has `mode` (`live` or exact `fixtures`), `split`, a shared frozen
`config` path, `budget_db`, a `ledger_anchor` object copied from the anchor export,
and `datasets`. Each dataset object has unique `name`, `data`, `resources`,
`gold`, `approval`, and `panel` paths. Fixture operation additionally supplies
`fixture_dir` and, for E3, `languagetool_fixtures`. Live E3 instead requires an
explicit `languagetool_url` and the complete frozen policy in its configuration.
No credentials belong in these files. Exported split gold stays separate from
construction code and is opened for scoring only after blind rows are saved.

Before the first call, both cohorts' approvals, sealed inputs, resources, panels,
route, source/configuration fingerprints and previous ledger history are checked.
The command prints the full-tree estimate with prior spend and liability, then
atomically reserves **both cohorts**. An unfundable combination fails before
transport; it does not select a cheaper sample. The route still requires enforced
physical token bounds and one endpoint attempt. Its six-attempt application
retry/repair tree is unchanged. Real accrued usage is never clamped to a
reservation; an observed physical-bound violation is recorded and durably halts
later allocation. A received response with missing/different frozen model identity
also sets that halt atomically with its physical record: the old model tariff
cannot certify the new model's maximum. Unknown charge/liability and raw response
remain preserved. Runners propagate the halt and publish a blocked, incomplete
run without a completion marker; they do not turn all remaining logical slots
into synthetic failures. Missing usage from the correct, physically bounded model
instead retains the full maximum liability and does not by itself invalidate that
known bound. A restart never clears a durable halt automatically.

An OS owner lock protects publication and recovery. Stable live panel identities
bind experiment, sealed cohort and split, not output paths or model settings.
Prompt/schema/route/input/configuration/source fingerprints are immutable
attributes: changing them cannot create a new paid cache miss. The ledger saves
raw responses and parsed outputs with physical accounting, terminal logical
outcomes, E2 prediction rows and E3 local-stage results, including technical
failures and original timing. A final atomic completion marker binds the last
artifact index; an earlier metrics file is not a completion signal.

If a genuine technical interruption occurs, the **same command and directory**
may use explicit `--resume`. Completed cohorts are verified and skipped;
incomplete artifact directories are archived. Completed or terminal logical
requests replay from the ledger without HTTP dispatch; local LanguageTool/check
results replay too. Only never-claimed logical work is funded again, while all
uncertain physical liabilities remain reserved. An interrupted claim whose
response was not durably recovered becomes an explicit failure, never a repeated
request. This is conservative at-most-once logical recovery, not a guarantee that
a provider answer cannot be lost. A recovered answer lacking its final timing
checkpoint uses the saved physical-attempt sum and is explicitly marked; it must
not be presented as newly measured pipeline latency.

A new directory, edited frozen settings, or a completed run is **not** permission
to rerun for better results. Repeats stay in their separate artifact, never replace
primary predictions, and their costs remain in the full attempt ledger even when
normal/shadow-only cost tables exclude them. Subset LLM predictions are explicitly
retained in scored rows; independent arithmetic compares them on their actual
common panel, not an artificially padded full population.

## Metrics and uncertainty

Diagnosis exact accuracy requires both outcome status and the entire certified
label set. Correct and unknown empty sets are not equal diagnoses. Outcome
accuracy, decisive coverage and conditional selective accuracy are separate.
All multilabel predictions contribute TP/FP/FN. Full-population seven-skill
synthetic scores remain descriptive. Separately named six-skill scope/common-panel
scores use the six fixed non-passive classes and their matched clean/error inputs;
passive receives a separate one-class descriptive score. MERLIN uses its fixed
three groups. Every declared class list remains fixed in every replicate;
absent-class F1 contributes zero, while undefined precision/recall are null.
MERLIN and synthetic are never pooled. Controls and invalid outputs remain in
unconditional full-population counts.

Both experiments use 5,000 paired original sentence/text cluster resamples with
seed 424242. Ordinary percentile estimates use [.025,.975]; the registered
two-comparison diagnosis family additionally emits [.0125,.9875] intervals.
These are approximate, conditional intervals, not distribution-free guarantees.
No significance stars or bootstrap sign-count p-values are emitted. Low-support
classes, passive, MERLIN and all validation contrasts remain descriptive. The
pre-test amendment explicitly registers the six-skill family; it is not a
post-result reinterpretation of the original seven-skill score. Development
contrasts remain engineering/descriptive results, never confirmatory evidence.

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

## Saved-row descriptive false positives

An additional, explicitly **post-hoc descriptive** report is available from
verified E2 scored rows. It does not alter the registered metric family, frozen
predictions, original metrics or their intervals:

```bash
uv run dlab evaluation false-positives --out <saved-e2-run> --scope six_skill_llm_common > <fresh-report.json>
```

Keep the redirected report outside the immutable run directory. This command
uses no inference or local language-check service. `full` uses each method's
actual saved inputs, never padding a subset LLM to the full population;
`llm_common` restricts methods to the actual LLM input IDs. The six-skill common
scope additionally excludes passive synthetic inputs. MERLIN retains its broad
article/verb/auxiliary label mapping.

A clean-row false positive is an `incorrect` outcome on a gold `correct` row;
its denominator is all gold-correct rows in that scope, including abstentions
and invalid outputs. Technical invalid outputs are reported separately, not
misrepresented as asserted linguistic rejection. Label-level FP counts also
include wrong extra labels on genuinely erroneous rows and therefore are not
the same quantity as clean-row false positives. The report uses 5,000 original
sentence/text-cluster bootstrap draws with seed 424242 and [.025,.975] quantiles.
Any undefined denominator draw withholds the nominal interval and is counted.
An empirical [0,0] interval after zero observed false positives is not a
population risk bound or safety certification. This additional diagnostic must
not be silently substituted for the registered exact accuracy, coverage or
multilabel macro-F1 comparison.

## Secondary dictionary-first hybrid

The fixed dictionary-first rule is **secondary, not part of the confirmatory
family**. For each saved input, retain the entire dictionary prediction if it is
decisive (`correct` or `incorrect`, with `parse_status == valid`); otherwise
retain the entire frozen spaCy prediction. Dictionary `unknown`, `ambiguous`,
`invalid_output`, and non-valid parse/technical failures all fall back. A spaCy
abstention or failure stays an abstention or failure. No inference, tuning,
thresholds, new variants or gold-dependent routing is performed. This command
implements the rule; it does not establish when an external preregistration
was recorded, nor make an already inspected holdout untouched again.

Compute development first and check its saved-baseline reproduction before test:

```bash
uv run dlab evaluation hybrid --out <development-synthetic-e2> --scope six_skill_scope > <fresh-dev-six.json>
uv run dlab evaluation hybrid --out <development-synthetic-e2> --scope full > <fresh-dev-full.json>
uv run dlab evaluation hybrid --out <development-merlin-e2> --scope full > <fresh-dev-merlin.json>
uv run dlab evaluation hybrid --out <test-synthetic-e2> --scope six_skill_llm_common > <fresh-test-six.json>
uv run dlab evaluation hybrid --out <test-synthetic-e2> --scope full > <fresh-test-full.json>
uv run dlab evaluation hybrid --out <test-merlin-e2> --scope full > <fresh-test-merlin.json>
```

Redirect JSON **outside** the read-only source run. `full` requires matching
complete dictionary/spaCy ID sets and includes controls and passive inputs;
it never uses the subset LLM as the full-population denominator. `llm_common`
uses actual saved LLM IDs. `six_skill_llm_common` additionally restricts synthetic
to clean/corrupted six-skill inputs; passive and special controls are excluded.
`six_skill_scope` is the corresponding offline development panel without an
invented LLM subset. Six-skill membership reuses the scorer's focus annotation
or unique corrupted label within the source cluster. MERLIN common panels
retain all requested IDs and three broad classes; use `full` for offline MERLIN
development. Other synthetic panels use all seven fixed classes. A requested
scope must already exist in the authenticated saved metrics.

The command verifies artifact indexes/completion markers, canonical row models,
unique method/input joins and identical gold across methods. It reuses the
original scorer and requires **exact equality**, not rounded agreement, of all
recomputed dictionary/spaCy point metrics and bootstrap intervals with the
saved panel. Any mismatch stops the command. Source runs are reauthenticated
before returning. Tests use small authored saved-run fixtures, not redistributed
research data. Optional private-artifact regressions are enabled by setting
`DELEARN_E2_SAVED_RUNS` to the directory containing `accepted-development-final/`
and `accepted-test/`, then running
`uv run pytest tests/research/test_saved_hybrid_published.py -q`. These check
published rounded headline counts/F1 as well as the command's exact archived
metric/CI parity; without that environment variable they explicitly skip.

JSON contains all-attempted fixed-class macro-F1 (absent classes contribute zero),
exact accuracy, decisive coverage, selective exact accuracy and invalid-output
count; clean-row FP counts/rates with the all-gold-correct denominator; and
5,000-draw percentile 95% intervals using original sentence/text clusters and
seed 424242. Paired hybrid minus spaCy macro-F1/exact intervals use the **same**
cluster multiplicities for both methods, not differences of separate CI bounds.
The existing scorer's invalid count means `outcome == invalid_output`; other
non-valid parse statuses are non-decisive but not relabeled as invalid outcomes.
Routing records preserve the selected prediction's outcome, parse status,
terminal reason and other fields, plus the dictionary's fallback status/reason.
Input hashes, evaluator commit/source hashes and baseline reproduction checks
are retained. Undefined ratio draws suppress intervals rather than being dropped.
Intervals are conditional descriptive estimates, not population safety bounds;
observed-zero FP intervals do not certify zero risk. No original result or
confirmatory family is changed.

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
report command: these are self-contained experiment entry points. A measured
bounded development pilot does not imply a tuned LanguageTool policy, an
independent acceptance sample, production-prevalence accuracy or deployment
certification.

## Pre-test protocol deviations and reasons

The following decisions were made before any test result was accessed:

- **Isolated gold export:** the builder now has an explicit mechanical split
  export, rather than requiring a separately supplied custodian export. Reason:
  the shared gold artifact otherwise prevented lawful development scoring.
  Inference/scoring does not acquire permission to open mixed/test gold.
- **Re-registered scope:** six skills retain 50 matched pairs each; passive uses
  all realized pairs descriptively, and MERLIN uses realized descriptive counts.
  Reason: sparse passive support cannot fund the original fixed-size seven-skill
  design. No padding or duplication is allowed. Stratified repeats use the
  declared integer apportionment. Seven-class descriptive results are retained.
- **Budget and route pilot:** total cap rises from USD 3 to USD 40; a development
  pilot is limited to USD 3, with the gateway's retries disabled. Reason: the full
  permitted retry/repair tree cannot be funded by first-pass token means. One
  frozen primary route is sufficient; multi-route dispatch is not needed.

To score previously saved blind development predictions without re-inference:

```bash
uv run dlab eval-data export-gold --data <worktree-data-dir>
uv run dlab evaluation score-development --from-run <blind-run> --data <worktree-data-dir> --gold <development-gold.jsonl> --out <fresh-scored-run>
uv run dlab evaluation development-selection --data <worktree-data-dir> --gold <development-gold.jsonl> --out <development-selection.json>
```

The rescoring command verifies the original artifact index and exact development
source identity, preserves decisions and call records, and records both producing
and scoring commits. It has no test split option. Forbidden mixed/test artifact
names are rejected before even hashing them. All development tables/plots
are labeled development engineering outputs, not independent scientific evidence.

## Explicit route parameters and local LanguageTool development

A route can freeze `thinking: {"type": "disabled"}` and
`response_format: {"type": "json_object"}`. Both generation and evaluation clients
send these typed endpoint options unchanged; unsupported options must be rejected
by the configured endpoint, not silently ignored. JSON-object mode does **not**
guarantee the task schema: the same strict local validation and one-repair limit
remain in force. The complete parameter set is recorded in evaluation attempts.
Absent options preserve legacy request payloads. Reasoning/output bounds and
provider support must be verified before freezing a new route version. Primary
references are the provider's [thinking-mode guide](https://api-docs.deepseek.com/guides/thinking_mode),
[JSON-output guide](https://api-docs.deepseek.com/guides/json_mode), and
[chat-completion request schema](https://api-docs.deepseek.com/api/create-chat-completion).

LanguageTool runs as a separate official local Java HTTP service, not as an app
library or a hosted fallback. Set `languagetool_url` in the E3 configuration and
supply `languagetool_policy` with an exact `server_version`, blocking/nonblocking
rule and category lists. Every response must report that exact version and
`de-DE`; unclassified matches abstain and server failures are technical errors.
With fixture LLM responses, real local LT use requires the explicit
`--languagetool-live` flag; it cannot be combined with LT fixture files.

A development-only component study measures all candidate sentences without
making any LLM calls:

```bash
uv run dlab evaluation languagetool-development --data <development-data> --resources <resources.json> --gold <development-gold.jsonl> --policy <policy.json> --url http://127.0.0.1:8081 --out <fresh-lt-run>
uv run dlab evaluation languagetool-development --data <development-data> --resources <resources.json> --gold <development-gold.jsonl> --policy <revised-policy.json> --from-run <saved-real-lt-run> --out <fresh-policy-replay>
```

The first command saves actual server responses before development gold is
opened. The second verifies the original artifact index and exact split/source
identity, then replays only saved real responses through the production policy
adapter. It never contacts LT or an LLM. All attempted IDs, unknown grammar gold
and failures remain in the denominator. Policy selection and its development
metrics are engineering results, not independent acceptance or test evidence.
Use fresh output directories and retain each candidate policy/version.

### Pinned standalone installation

The development service uses the official [LanguageTool 6.6 ZIP](https://languagetool.org/download/LanguageTool-6.6.zip)
(251,998,221 bytes), SHA-256
`53600506b399bb5ffe1e4c8dec794fd378212f14aaf38ccef9b6f89314d11631`.
This is a locally computed byte pin, not a claim of a publisher signature.
The official [standalone README](https://languagetool.org/download/README.md)
requires Java 17 or newer. The measured setup reused an existing Temurin
21.0.12.1 LTS runtime; it did not need another Java installation. Download and
extract outside the checkout and set `LT_HOME` to the directory containing
`languagetool-server.jar`. Verify the ZIP hash before extraction.

Create a server properties file outside the checkout and set `LT_CONFIG` to it:

```properties
maxCheckThreads=4
maxTextCheckerThreads=4
textCheckerQueueSize=8
```

Start the loopback-only service (do not add `--public`):

```powershell
java -Xms128m -Xmx768m -XX:ActiveProcessorCount=4 -Dfile.encoding=UTF-8 -cp "$env:LT_HOME/languagetool-server.jar" org.languagetool.server.HTTPServer --config "$env:LT_CONFIG" --port 8081
```

The heap cap is not a cap on total JVM memory. Apply the host's low-priority and
worker limits when running a local study. Readiness is `GET /v2/languages`;
`POST /v2/check` must identify `software.version=6.6` and `language.code=de-DE`.
The freeze is `configs/languagetool-6.6.json`. Copy its complete object into the
E3 configuration's `languagetool_policy` field and set
`languagetool_url` to `http://localhost:8081`, preserving the separately frozen
route and generator-family fields. The component-study `--policy` argument
accepts the policy file directly.

This policy blocks observed grammar, spelling and casing categories, explicitly
nonblocks style, typography and recommended spelling variants, and abstains on
unclassified categories. It is a development engineering choice, not a claim
that every blocked match is correct or that every admitted sentence is grammatical.

The actual local endpoint returned all 1,202 synthetic and 28 MERLIN development
responses without technical errors. Three policies were compared by authenticated
saved-response replay; no gold was passed to LT and no new LLM call was made.
Task-axis development results (original full split, not conditional arrivals):

| Blocking categories | Synthetic error detection / 601 | Synthetic clean rejected / 601 | MERLIN error detection / 14 | MERLIN clean rejected / 14 |
|---|---:|---:|---:|---:|
| Grammar | 233 | 3 | 6 | 0 |
| Grammar + spelling | 435 | 13 | 9 | 0 |
| Grammar + spelling + casing (frozen) | 435 | 17 | 9 | 0 |

The freeze retains casing checks for whole-sentence orthographic correctness;
it is not the policy that maximizes this slot-only development score. The four
additional clean-slot rejections are retained, not relabeled away. Frozen task
error-detection recall is 0.723794 on synthetic and 0.642857 on MERLIN. Conditional
5,000-cluster bootstrap 95% intervals are [0.688114, 0.759077] and
[0.357143, 0.857143], respectively; they are post-development engineering intervals.
On the grammaticality axis the supplied synthetic construction-certified invalid
stratum has 383/501 detections; MERLIN source-annotated errors have 9/14. There
are no independently known-valid grammar cases in the primary population, so
its false-rejection ratio is undefined. Corpus-silver clean cases are unknown
there; these counts cannot certify linguistic precision or safe admission.

The E3 integration was also rerun with these actual saved LT responses and the
existing **constant-abstention LLM judge fixture**, not a live judge. Synthetic
normal mode admitted 58 valid-slot / 0 invalid-slot inputs after LT (61/0 before
LT); the shadow cumulative analyzer-plus-LT profile admitted 340/0 (347/70 before
LT). MERLIN remained 2/0 normal and 7/0 shadow. Final admissions remained zero
because of the judge fixture. Replay latency is not real server latency; no
real-LT end-to-end linguistic certification is implied.

## Measured development pilot: engineering finding

The bounded DeepSeek Flash pilot used 4,096 input / 1,024 output token bounds,
one gateway physical attempt per request, and the published peak tariff above.
Across synthetic and MERLIN development pairs, 40 logical requests produced 48
physical attempts (including authorized schema repairs). All actual identities
were `deepseek-flash`; no usage remained unresolved. Typed Decimal accrued cost
was USD 0.046024416. The shared ledger conservatively charged USD 0.046046 after
per-attempt micro-USD ceilings. Gateway token totals agreed exactly: 21,912 input
(11,136 cached, 10,776 uncached), 35,604 output, including 33,708 reasoning tokens.
The gateway's floating-point cost serialization differed from the Decimal total
by less than USD 1e-15; it is not represented as exact Decimal cost agreement.

Only 12/40 logical requests ended with a schema-valid output: synthetic baseline
7/14 and judge 2/14; MERLIN baseline 2/6 and judge 1/6. Many completions exhausted
the output bound during reasoning; other outputs failed the strict schema.
This frozen configuration is **not a production-readiness endorsement** and is
not suitable for an unqualified main-experiment launch. No failed request was
dropped or silently reclassified as a linguistic abstention. Revising the route
or its bounds requires another explicit, recorded development decision/pilot
inside the same shared caps, not a silent test-time adjustment.

For unselected assumptions of 608 synthetic inputs / 61 repeats and 126 MERLIN
inputs / 13 repeats, full baseline plus normal/shadow judge trees reserve
USD 36.840504. With pilot ceiling charges, the total is USD 36.886550, within
USD 40. The measured uncached first-pass token proxy is approximately USD 2.797253;
it is neither a reservation bound nor an expected retry-inclusive cost. Actual
held-out panel counts must be frozen only after independent acceptance.
A validated LanguageTool endpoint and policy remain separate prerequisites;
the development LanguageTool fixtures are not a tuned policy.

### Second route freeze and residual contract failures

A separately retained second route explicitly disabled thinking and requested
JSON-object mode, keeping the 4,096/1,024 bounds. The same 40 logical development
tasks produced 52 physical attempts: synthetic baseline 8/14 and judge 14/14
schema-valid; MERLIN baseline 3/6 and judge 6/6. Final validity was **31/40
(77.5%)**, below the 90% engineering target. All completions stopped normally and
were JSON objects; this is not equivalent to satisfying the strict task contract.
Twenty physical outputs violated the baseline cross-field compatibility validator;
one judge note exceeded its schema length limit. Raw failures remain failures.
This observation does not establish that 90% is unattainable with a revised prompt.

Typed cost was USD 0.007992252; conservative ledger charges were USD 0.008017.
The two pilots together charged USD 0.054063. Input tokens were 23,773 (11,392
cached, 12,381 uncached), output 3,508. Reasoning usage was absent in the provider
responses, so it is unknown rather than measured zero. With the same explicitly
unselected count assumptions above, complete trees plus both pilot charges total
USD 36.894567, within USD 40. No design reduction is needed on those assumptions;
actual authorized selection still must be repriced.

The baseline prompt was subsequently revised to state the complete
outcome/compatibility/label contract, including the distinction between slot fit
and sentence grammaticality. It was **unmeasured at the second pilot's close**;
the separately authorized next measurement is reported below. No saved second-
pilot response was rewritten or given a new success status. Neither pilot is an
independent linguistic endorsement for held-out execution.

### Revised baseline prompt pilot: format target met

The next frozen prompt contract measured the already committed explicit
cross-field baseline instructions, retaining the exact second-route settings and
the same 40 development example/component identities. Contract SHA-256:
`b4d40cb5bd2e2cb3892e92c7424b2e8c99def828acb4778b1384e28355ef18fc`.
Neither the schema validator nor model route was weakened. A USD 0.10 physical-
spend scope in the existing ledger protected this bounded round, in addition to
the unchanged USD 3 cohort / USD 40 global full-tree funding.

| Component | Initial valid / logical | Final valid / logical | Physical attempts | Typed metered USD |
|---|---:|---:|---:|---:|
| Synthetic baseline | 13/14 | 14/14 | 15 | 0.002523648 |
| Synthetic judge | 13/14 | 14/14 | 15 | 0.002104878 |
| MERLIN baseline | 6/6 | 6/6 | 6 | 0.000985620 |
| MERLIN judge | 6/6 | 6/6 | 6 | 0.000945708 |
| Total | 38/40 | 40/40 | 42 | 0.006559854 |

Final logical schema validity was **100%**, meeting the 90% engineering target.
Two initial invalid outputs remain recorded: one missing certified skill for an
incorrect baseline verdict, and one overlong judge note. Both completed a permitted
fresh schema repair; no output was coerced or omitted. Because the target was met,
no conditional follow-up pilot or further prompt/schema change was performed.
Judge validity was measured only in this pilot, not a live E3 development run.

All returned identities were `deepseek-flash`, all gateway attempt numbers were
one, and all 42 completions stopped normally. Input was 20,557 tokens (10,109
cached + 10,448 uncached); output was 2,804. Reasoning usage was absent in all
responses, not measured zero. Typed billing recomputation and evaluator/gateway
token totals agree; gateway floating cost differs from Decimal by less than
USD 1e-15. The conservative charge was USD 0.006580; no unresolved liability
remained. Cumulative charges across all three pilots are **USD 0.060643 / 3**;
cumulative typed costs are USD 0.060576522. The bounded-round scope used only
USD 0.006580 / 0.10.

On the same explicitly unselected future count assumptions, full trees remain
USD 36.840504; with cumulative pilot charges the total is **USD 36.901147 / 40**.
The revised uncached initial-attempt proxy is approximately USD 0.544073, not a
reservation bound or an expected retry-inclusive total. These reused development
requests establish an observed format-validity result, not independent linguistic
accuracy or a guarantee about future outputs. Data acceptance and explicit
held-out authorization remain required.

### Dictionary retrieval and conservative coverage

On the original synthetic development population, dictionary full seven-class
macro-F1 was 0.3352793995 and exact accuracy 820/1202, whereas the tag-only spaCy
baseline scored 0.7012603545 and 893/1202. These are different metrics, not a
scoring discrepancy: 382 of 601 error variants received dictionary abstentions.
Partial observed verb paradigms do not certify an exhaustive competitor set.
Observed surface absence does not prove an invalid form. Neither development
labels nor tagger predictions are used to fabricate coverage certificates.

`paradigm_sets_v2` adds scoped, case-only lexical candidate retrieval after an
empty exact lookup. It uses lowercase, not casefold, and preserves answer text,
offsets, explicit normalization aliases and dictionary bytes. Retrieved case-only
analyses **always remain unscoreable unknown**, even with an affirmative tuple,
a grammatical alternative, or an enumerated inventory. They explain an abstention
without licensing answer capitalization or proving a negative diagnosis. Existing
exact lookups and approved explicit aliases retain their behavior. Old version-1
durable records remain readable under the same strict scoring-axis validation.

Fresh offline development runs and independent recomputation show zero changed
grading decisions: synthetic macro-F1 remains 0.3352793995 (820/1202 exact),
MERLIN 0.3333333333 (15/28 exact). One MERLIN capitalization case now records 11
source-backed lexical candidates rather than none, while still abstaining. No
resource completeness certificate, key, gold label or assessed feature was
changed to manufacture a score gain.

### Rebuilt development data

Reported counts identify these saved runs, not application invariants. Projection
commands require explicit panel/repeat counts (including explicit MERLIN counts
when supplied); selectors and scorers derive realized populations from manifests.
After an accepted builder correction is integrated, use fresh output directories:
mechanically export split-scoped gold, rebuild resources from the new development
inputs, rerun offline E2 and the local-LT development study, verify/audit outputs,
and record any new method/policy freeze before testing. Old captures and selection
artifacts must not be replayed across a changed input/source identity. Held-out
access still requires independent acceptance and explicit authorization. No
history rewrite or rebuild is triggered by these commands automatically.
