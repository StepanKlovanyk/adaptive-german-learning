# Adaptive German Learning Research

A reproducible Python research foundation for an adaptive German-learning system. The first experiment studies recall prediction with half-life regression (HLR), including strictly causal personal lemma and morphology histories. It tests predictive association on held-out users—not whether a scheduler improves human learning.

**Current implementation:** resource acquisition, provenance, preregistration, full dataset audit and resolution, a memory-bounded source-port reference reproduction, strictly causal German features, train/validation fitting with offline verification, frozen-model test evaluation under the frozen E1 decision rule, strict domain contracts, durable SQLite evidence, linguistic resources, conservative dictionary/rule answer diagnosis with certified distractors, corpus-first generation with a validation cascade, and pure learning-state/scheduler algorithms. An authenticated local FastAPI backend connects these modules; the Ukrainian browser UI is served by the same application, and a reviewed work-topic bank is included. The fitted predictor remains an external prerequisite. Neither reference reproduction nor validation selection establishes the history extension's held-out quality.

[Learning state and scheduling](docs/learning.md) documents the frozen HLR/calibration adapter, decayed skill priors, evidence replay, feedback clocks, constrained direct-gain policy, duration reservations and small exact adaptive oracle. Its offline control commands are:

```powershell
uv run dlab state replay-check --events 10000 --seed 2718 --run state-replay
uv run dlab scheduler constraint-check --sessions 1000 --seed 2718 --run scheduler-constraints
uv run dlab scheduler oracle-check --max-units 8 --run scheduler-oracle
uv run dlab verify learning --run state-replay,scheduler-constraints,scheduler-oracle
```

These use authored mathematical fixtures, not a final deployed model or human-learning evidence. The local application integrates diagnosis with this reducer; multi-learner policy evaluation remains separate.

## Setup

Install [uv](https://docs.astral.sh/uv/) and Git. Python 3.12 is managed by uv. The explicit download command also requires `curl` with a working system TLS trust store.

```powershell
uv sync --locked
uv run dlab doctor --offline
uv run pytest -q
uv run dlab verify bootstrap --run bootstrap
```

Bootstrap validates the **current checkout** and records its lock and recipe hashes
separately from the historical frozen E1 hashes; a difference is not a setup failure.
It does not claim historical reproduction or verify installed-package integrity.
For the separate historical resource/environment gate, first synchronize the
matching frozen environment, then explicitly identify its Git snapshot:

```powershell
uv run dlab verify e1-environment --source <frozen-source-commit> --run e1-environment
```

This step authenticates the protocol, configuration, lock and recipes against that
Git snapshot and requires the current lock and recipes to match the registered
frozen hashes. It reports both hashes and fails on mismatches (including the
current app lock, which differs from frozen E1). It never refits or runs models;
complete historical run authentication remains a separate research workflow.
Do not replace frozen protocol hashes to make a newer environment pass.

Commands run from the repository root. Downloaded data, environments, processed tables, and immutable run evidence are ignored by Git. Tests disable network access and remove inherited credential-like environment variables before offline helpers run; local-resource tests skip explicitly when their frozen inputs are absent.

## Diagnosis and validation experiments

Standalone [supplementary bounded analyses](docs/supplementary-bounded-analyses.md)
recompute exploratory measurement, routing, missing-label, reachability, and
calibration results from authenticated frozen inputs. They preserve the primary
experiment classifications and do not change application behavior.

[`docs/diagnosis-validation-experiments.md`](docs/diagnosis-validation-experiments.md)
documents blind development/authorized-test runners, real dictionary/spaCy and
normal/shadow cascade adapters, fixed-class cluster bootstrap metrics, explicit
unknown-gold bounds, frozen panels, transport fixtures and bounded call budgets.
Mixed-split gold is not opened by development runs. A separate deterministic
`eval-data export-gold` operation may mechanically partition it in a private build;
`evaluation score-development` then joins only isolated development gold to saved
predictions. Six fixed-size skills and realized descriptive passive/MERLIN strata
are registered before test access. Example offline entry points:

```powershell
uv run dlab e2 --help
uv run dlab e3 --help
uv run dlab evaluation cost-projection --panel-items 600 --repeat-items 60 --out runs/cost-projection.json
# Secondary, not part of the confirmatory family; authenticated saved rows only.
# Run development sanity checks first; write reports outside the source run.
uv run dlab evaluation hybrid --out <saved-development-e2-run> --scope full > <fresh-development-hybrid.json>
uv run dlab evaluation hybrid --out <saved-test-e2-run> --scope six_skill_llm_common > <fresh-test-hybrid.json>
```

A projection or fixture run is not measured provider quality or scientific test
evidence. The explicit development `evaluation pilot` command measures one frozen
route, with an atomic USD 3 pilot subcap inside the shared USD 40 evaluation cap.
Multi-route dispatch is not required. Authorized frozen test cohorts can run in
one `e2 batch` command and one `e3 batch` command, with all-cohort pre-dispatch
funding, an existing-ledger history anchor, and explicit ledger-only technical
`--resume`. See the experiment guide for the plan format and freeze boundaries.
Saved-data plots retain development labels, unknown denominators and
fixture-versus-metered distinctions.

## Data acquisition and audit

The checked-in manifests fix the source versions and checksums. Network access for raw research artifacts happens only in the explicit `resources freeze` command; `uv sync` also retrieves the locked runtime dependencies, including the pinned spaCy model. The dataset DOI is resolved using the Dataverse API; the documented filename, release, size, MD5, license, and newly computed SHA-256 are checked. Existing cached bytes are reverified. Source files are never fetched during a benchmark or test.

```powershell
# Download through the DOI, or verify existing frozen local bytes.
uv run dlab resources freeze --only duolingo,hlr_reference --run e1-resources
# Alternatively import an existing compressed dataset without recompression.
uv run dlab resources freeze --only duolingo,hlr_reference --from-file $env:DUOLINGO_FILE --run e1-import
uv run dlab e1 audit --run e1-audit
uv run dlab verify e1-audit --run e1-audit
```

Set `DUOLINGO_FILE` in the shell to your own source file when using the import option. No local source path is persisted in the run record. Run IDs are immutable: choose a new ID for a new execution. Verification does not modify its target; it saves its own timestamped verification run. Repeating verification is safe.

The audit reads **every original row**, checks the 12-column schema, bounds, targets, identities, timestamps, duplicate records, language distribution, and German cumulative-history transitions. It prints 20 reproducible German raw records alongside their parsed forms, including wildcard and missing-surface cases. Large evidence tables live in `runs/<run-id>/`; the materialized German input and its manifest live in `data/processed/e1/`.

Reference input remains the complete compressed source in original order. The separate modern input excludes only invalid numeric/count rows and later exact duplicate raw records under the registered rule. Nonidentical conflicts are retained. Audit findings and their accepted resolutions are explicit; read `findings.json`, not just the exit code. The accepted counter inconsistencies do not change the primary input; a separately registered pair-filtered final-comparison sensitivity is required. See the reproducibility guide for sourced tag revisions and reference commands.

## Domain contracts and storage

```powershell
uv run dlab schemas export --out schemas
uv run dlab db migrate --db runs/storage/app.sqlite
uv run pytest tests/contracts tests/integration/test_transactions.py tests/integration/test_idempotency.py -q
uv run dlab verify storage --run storage
```

The eight core families are `Exercise`, `AnswerKey`, `LearnerAnswer`, `Diagnosis`, `LearningEvent`, `ModelState`, `TaskBankItem`, and `LLMCallRecord`; supporting records are exported too. Public exercises cannot reach private key fields through their schema. Unknown properties are rejected. Immutable evidence and SQL uniqueness constraints protect answer submissions and feedback acknowledgements against duplicate requests.

The migration command seals an immutable migration snapshot; use a new run ID for another execution. Verification leaves it unchanged and records separate handcrafted SQLite probes, including 100 concurrent duplicate submissions, direct SQL constraint checks, rollback, event hashes, and checkpoint replay. These are storage tests, not linguistic or learning-quality results. Runtime callers can use `delearn.storage.database.migrate()` and `Store` for a mutable local database. See [`docs/contracts.md`](docs/contracts.md) for identifier, clock, credit, revision, text-only endpoint, reservation, and model-projector boundaries. The evidence index does not invent a fitted learner model.

## German linguistic resources

The checksum-pinned resource recipes cover Kaikki/Wiktextract German, the German Tatoeba detail/CC0/German–Ukrainian exports, spaCy with `de_core_news_md` 3.8.0, and the local LanguageTool 6.6 server. Raw corpus and server artifacts are downloaded only by the explicit freeze command; `uv sync` installs the locked Python dependencies and model wheel. Downloaded files and extracted paradigms remain under ignored `data/`.

```powershell
uv run dlab resources freeze --only kaikki,tatoeba,spacy,languagetool --run language-resources
uv run dlab linguistics build --run lexicon-raw
uv run dlab verify resources --run lexicon-raw
```

The lexicon is a local SQLite database. It preserves raw tags, source line/form identifiers, artifact hashes, license/attribution metadata, article candidate sets, and all observed auxiliary candidates. Kaikki does not certify complete paradigms, so observed forms are marked partial and missing evidence unknown. Tatoeba sentence text is not indexed by this acquisition stage; any later reuse must join the CC0 IDs or retain author attribution, and exclude non-CC0 sentences without a recoverable author.

LanguageTool runs as a local HTTP server and uses the standard-library HTTP client, not the GPL Python wrapper. Java 17 or newer must be available on `PATH`, in `LANGUAGETOOL_JAVA`, or passed with `--java`; `.env.example` documents the variable without a machine-specific value. Start the server in one terminal and run the HTTP smoke check in another:

```powershell
uv run dlab languagetool serve --java <path-to-java-executable> --port 8081
uv run dlab languagetool smoke --base-url http://127.0.0.1:8081 --run languagetool-smoke
```

The smoke request explicitly sets `de-DE`. The pinned 6.6 ZIP is the last fixed-version standalone release; its published SHA-256 is checked before launch.

## Corpus-first generation

The generation package adds dictionary-fixed typing tasks, a licensed local Tatoeba
index, bank-first durable jobs, the analyzer/LanguageTool/independent-judge cascade,
atomic ready publication, exact-price token accounting, bounded budget commitments
and offline replay. Inference is disabled by default; endpoint credentials come
only from `LLM_BASE_URL` and `LLM_API_KEY`. The endpoint must have hidden retries
disabled for physical-attempt accounting. See [`docs/generation.md`](docs/generation.md)
for commands, interfaces, recovery, configuration prerequisites and evidence limits.

```powershell
uv run python -m delearn.generation --help
uv run pytest tests/integration/test_cascade.py tests/integration/test_bank_jobs.py tests/integration/test_corpus_retrieval.py -q
```

No live corpus-coverage, language-quality or provider-cost result is implied by the
offline tests. The application UI and certified multiple-choice integration remain
separate from this builder.

## Lexical inventory

A data-only inventory of the 202 noun and verb lemmas of the DTZ bank (constructions, Ukrainian translations per direction, gender, plural and verb forms, each with provenance). Build, validate and report with `uv run python -m delearn.lexicon build|validate|report`; see [`docs/lexical-inventory.md`](docs/lexical-inventory.md).

## Deterministic answer diagnosis

The app makes two decisions. **Answer acceptance** checks whether the submitted
form is accepted for this exercise. **Feature diagnosis** identifies only errors
supported by dictionary evidence or an approved rule. An unmatched nonempty
answer is not accepted and gives the word a failure signal, even when the exact
feature error is unknown; the skill then stays unchanged. Certified feature
violations still update both word and skill.

Umlaut/ß transliteration from the licensed spelling (`läuft` → `laeuft`, `ß` →
`ss`) and harmless letter-case differences on non-nouns count as correct with a
spelling note. The reverse spelling substitution is not accepted automatically.
Wrong noun capitalization is not accepted and affects the word alone. Empty
answers and explicit “don't know” retain their separate handling.

An observed zero false-incorrect result applies to **feature diagnosis**, not
answer acceptance. A valid form absent from the key's licensed variants can be
marked not accepted. This residual risk requires maintaining the licensed
variants; the app does not claim zero answer-level rejection errors.

The known-slot checker compares all dictionary readings, keeps syncretism and unknown facts, separates certain skills from certain primitive errors, and uses source-bound malformed-form rules rather than parser guesses. Keys bind an explicit normalization policy and jointly licensed answer variants. Multiple-choice distractors require current, exhaustive-coverage certificates; partial dictionaries fall back to typing. No LLM or analyzer call grades a learner answer.

```powershell
uv run pytest tests/unit tests/property/test_paradigm_sets.py -k "test_diagnosis_ or test_paradigm_sets" -q
uv run dlab diagnosis evaluate-dev --dataset <dataset-id> --from-file <development-panel.json> --run diagnosis-dev
uv run dlab distractors audit --from-file <development-panel.json> --run distractor-certificates
uv run dlab verify diagnosis --run diagnosis-dev
uv run dlab verify distractors --run distractor-certificates
```

The input is a portable `DevelopmentPanel`, not an automatically discovered or sealed benchmark. Handcrafted controls do not certify deployment precision. See [`docs/diagnosis.md`](docs/diagnosis.md) for the Python interfaces, coverage/slot licenses, normalization, rule restrictions, evidence compatibility and artifact format.

## Independent evaluation data

Offline evaluator-only builders create seven-family synthetic pairs and MERLIN
TH1 broad-group pairs without invoking the methods under test. Generated data
and labels remain ignored under `runs/data/`. See
[`docs/evaluation-data.md`](docs/evaluation-data.md) for source versions, exact
construction/split rules, blind inputs, the two validity axes, limitations and
review obligations.

```powershell
uv run dlab eval-data build-synthetic --tatoeba $env:TATOEBA_FILE --kaikki $env:KAIKKI_FILE --output runs/data/synthetic-v1
uv run dlab eval-data build-merlin --relannis $env:MERLIN_RELANNIS_FILE --metadata $env:MERLIN_METADATA_FILE --text-archive $env:MERLIN_TEXT_FILE --kaikki $env:KAIKKI_FILE --output runs/data/merlin-v1
uv run dlab eval-data seal --data runs/data/synthetic-v1
uv run dlab eval-data seal --data runs/data/merlin-v1
uv run dlab eval-data verify --data runs/data/synthetic-v1
uv run dlab eval-data verify --data runs/data/merlin-v1
```

Set each input variable to its local raw file. Existing output directories are
refused. A seal authenticates artifact integrity, not independent approval of
linguistic gold; samples and the ten-text MERLIN schema review remain explicit
reviewer gates. Low-support families are reported, never padded to targets.

## Research contracts

- [`experiments/e1/protocol.json`](experiments/e1/protocol.json): model matrix, loss, user split, selection grid, bootstrap, checks, and frozen decision rule.
- [`configs/e1.yaml`](configs/e1.yaml): seeds, resource locations, expected counts, offline defaults.
- [`docs/reproducibility.md`](docs/reproducibility.md): run format, filtering, verification, limitations.
- [`docs/research-scope.md`](docs/research-scope.md): intended scope and module boundaries.
- [`fixtures/manifests/`](fixtures/manifests/): portable, content-addressed source recipes, not dataset content.

## Causal features and validation selection

After the audit limitations have been accepted and resolved:

```powershell
uv run dlab e1 prepare --seed 1729 --run e1-german-data
uv run dlab e1 fit --data-run e1-german-data --config configs/e1.yaml --run e1-fit
uv run dlab verify e1-fit --run e1-fit
```

Preparation fixes disjoint training/validation/test users and the training-only vocabulary. Within each user, every row of a timestamp group is featurized before any outcome in that group updates personal histories. Frozen test features are saved, but the fitting loader rejects test data and the prediction writer accepts validation users only.

Fitting retains all four regularization candidates for each of the six trainable primary variants and both registered squared-loss sensitivities. The constant baseline is analytic; Leitner has no fitted parameters. Every lambda/start has the same registered 5,000-iteration cap; the grid remains [1e-6,1e-4,1e-2,1], and edge selections are explicitly marked without extending it. Each lambda gets the same three deterministic starts: zero, a training positive-median-lag intercept, and a training-only intercept search. Choose starts by training objective, not validation. Plateau/identifiable-recovery controls and training saturation diagnostics distinguish fit acceptance from solver success. Selection and a fresh, deterministic training-only refit never use test scores. `selection.json` contains validation losses, grid-boundary selection flags, acceptance, convergence and resource evidence; `validation_diagnostics.json` describes prediction distributions and loss contributions relative to the constant baseline without changing selection or inference; `feature_diagnostics.json` records training-only correlation/condition and static-component diagnostics without changing the design. These are predictive representations, not identified causal effects. ECE is descriptive only, never a population-calibration claim from percentile-bootstrap bounds; `freeze.json` binds data, reference code, features, user split, environment, configuration, protocol, source inventory and every selected model to actual SHA-256 hashes. Nonconvergence is a recorded blocker, not permission to change the budget. Independent review is required before opening final test scores.

## Final E1 test evaluation

After independent fit review, score the frozen fit **once**, without refitting or
changing any model. Run from a clean, committed evaluator checkout. Set
`E1_RUNS_ROOT` to the directory containing your historical input runs,
`DUOLINGO_FILE` to the original compressed dataset, and `E1_FIT_CHECK_RUN` to the
successful `e1-fit` verification run for this exact freeze:

```powershell
uv run dlab e1 evaluate --fit-run e1-fit-cap5000 --runs-root $env:E1_RUNS_ROOT --raw-file $env:DUOLINGO_FILE --fit-source d3bb85c --fit-check-run $env:E1_FIT_CHECK_RUN --reference-run e1-reference-full --run e1-test-cap5000
```

`--fit-source` identifies the Git snapshot whose **entire inventory** matches the
fit's recorded source hashes. A fit made with uncommitted changes can have a
recorded commit different from that snapshot; both are reported, not conflated.
Every historical source byte must match the requested Git blob or its exact
recorded CRLF checkout hash. Every `freeze.json` record (including the raw data,
all ten selected models, features, and sensitivity masks) is SHA-256 verified
before any model or feature is loaded. The successful independent fit verification
must bind the same freeze and source inventory. Historical run inventories and
manifests are also authenticated. This separate historical-reader path does not
relax current-source provenance checks in `fit` or `verify`.

Inputs are read-only, including the frozen fit; output goes to the evaluator
checkout's **new** `runs/e1-test-cap5000/`. Existing output directories are refused.
No data or generated results belong in Git. The evaluator records its own commit
and inventory, the fit's recorded commit and inventory, the authenticated snapshot
commit, and hashes identifying the exact input freeze and verification.

The frozen E1 decision rule checks invalidity **before** guardrail or primary
contrasts. Failed causal, user-isolation, row-count, numerical, reproducibility,
or independent-metric checks produce **A**. With checks passed, `hlr_lex` must
have a strictly negative upper 95% bound against **both** constant and Leitner;
otherwise the result is **D**, retained, with dependent work stopped. If that
guardrail holds, a strictly negative upper bound for `hlr_history - hlr_lex`
produces **B**, otherwise **C**. An upper endpoint of zero is not improvement.
For C with a strictly positive lower endpoint, the report states “the extension
is worse.” Another variant never replaces `hlr_lex` through this rule. Counts
outside expectations and reference MAE outside its investigation range are
flagged for investigation, never tuning.

Main artifacts:

- `result.json`: classification, checks, provenance, model scores, all 28 primary-model pairwise log-loss contrasts and the squared-loss sensitivity contrast. Only `hlr_history - hlr_lex` is the primary scientific contrast; other ablation pairs are exploratory. The effect, relative change, and 0.002 practical reference are retained even if the guardrail fails.
- `predictions.parquet`, `per_user_losses.parquet`, `bootstrap.npz`: every frozen model's predictions and per-user losses, full per-user differences, and the registered 5,000 shared PCG64 user-resample contrasts (seed 860281, linear 2.5/97.5 percentiles).
- `metrics.json`: equal-user and row-micro log-loss/MAE/soft-target Brier, trial-weighted secondary scores, trial-mass AUC and single-trial AUC, with user-cluster CIs. AUC is recomputed from tied-score/user sufficient statistics in every replicate. An undefined replicate withholds the interval; none are silently discarded.
- `independent_check.json`: scalar-logarithm per-user losses and independently interpolated contrast CIs from a separately written implementation reading saved predictions. Every per-user loss, difference, bootstrap draw and CI endpoint must agree within 1e-12; otherwise A.
- `sensitivity.json`, `strata.json`: the frozen inconsistent-pair exclusion sensitivity (no refit/history recomputation), OOV, cold/observed lemma and combined aggregate history, and observed-window-age strata. These never change the decision.
- `development_stress.json`: pre-result synthetic symmetric-null and rare-user-null diagnostics. A missing rare user type can yield a misleading empirical-bootstrap interval even at a population null; this limitation is reported, not used as a new veto or a post-result estimator choice.
- `reliability.png` and per-model calibration bins: descriptive ten-bin equal-user ECE, signed residuals, user/row support, mass and empty bins. No ECE confidence interval or population-calibration claim.

Intervals are approximate and conditional on the frozen fit, user panel,
clustering and empirical support. Influence reports include sample SD, range,
quantiles, zero-difference mass, maximum leave-one-user-out change and top 1%
absolute-difference share; rare-tail coverage is not guaranteed. History features
combine static and history-conditioned representation, not an identified causal
effect of grammatical learning. Original-runtime reference parity remains
explicitly unverified when that runtime was unavailable. Test outcomes never
authorize retuning the frozen fit or reopening the same holdout for selection.

## Conditional scheduling simulation

[Scheduling-policy simulation](docs/scheduling-simulation.md) documents the separate disjoint-user HLR fits, training-only catalog and replay histories, encounter-keyed randomness, real scheduler/reducer integration, independent fixed-interval pilot and power gate, registered primary and sensitivity commands, paired inference, plots and byte-level trajectory reruns. Scientific runs require their complete saved artifacts; short engineering smoke panels are not day-90 results. Learner-level process parallelism accepts `--workers 1` through `--workers 14`, without changing encounter seeds or numerical evidence; each worker uses one numerical-library thread. The separate `stacked` command is an exploratory sensitivity analysis of planner v2 with two-slot composite actions; it is outside the registered protocol and leaves the registered commands and their outputs unchanged. An optional sign-bounded (monotone) scheduler model, fitted by `fit-monotone` and passed to `stacked` and `panel` with `--scheduler-fit-dir`, is likewise exploratory.

```powershell
uv run python -m delearn.simulation --help
uv run pytest tests/research/test_scheduling_simulation.py -q
uv run pytest tests/research/test_stacked_simulation.py -q
uv run pytest tests/unit/test_monotone_history.py tests/integration/test_monotone_models.py -q
```

## Post hoc calibration analysis (exploratory)

The [registered protocol](experiments/e1/calibration_protocol.json) defines an
**exploratory post hoc calibration analysis** of saved, frozen E1 predictions.
The test split has already been seen. This analysis cannot change frozen E1
classification **D**, retroactively satisfy its guardrail, or authorize deployment.
No HLR coefficients, features, hyperparameters or original runs are modified.
The protocol was committed before any calibrated metric; the runner checks its
pinned SHA-256 before opening inputs or fitting any calibrator. A defect-driven
change requires a numbered, reasoned protocol amendment before recomputation.

Temperature scaling `sigmoid(b * logit(p))`, with positive inverse temperature
`b = 1/T` and no intercept, is the registered primary calibrator. The fixed
one-parameter alternative is half-life power scaling `p^a`, `a > 0`, equivalent
to scaling half-life by `1/a` before clipping. Both minimize equal-user soft-label
log-loss, use float64 and the original probability clip, and have the same
registered scalar optimization budget and fixed bounds. Neither candidate is
selected using its results. All eight models are retained, including calibrated
constant and Leitner; comparison denominators always use the **original frozen
constant**, not its calibrated version.

The primary exploratory estimate uses ten-fold, user-grouped CV within the
1,438 validation users. Users are sorted by SHA-256 of the registered namespace
plus user ID and assigned rank modulo ten. Fit on nine folds and predict only
the tenth. The secondary, explicitly post hoc test estimate freezes maps fitted
on all validation users before applying them once to saved test predictions.
Validation predictions are out-of-sample for HLR coefficient fitting, but this
panel was previously used for HLR hyperparameter selection: CV does not undo
that selection or the post hoc design.

Report equal-user log-loss and MAE with 5,000 paired-user percentile bootstrap
CIs, PCG64 seed 860281, and linear 2.5/97.5 percentiles. Bootstrap fixed predictions,
not refitted calibrators. Ten-bin equal-user ECE is descriptive, without CIs.
All model-versus-constant and model-versus-uncalibrated contrasts, plus calibrated
history-versus-lexical contrasts, are exploratory. Intervals are conditional on
the frozen fit, selected panel, fixed folds and empirical support; they exclude
HLR selection and full calibrator fitting uncertainty and need not cover rare
tails. A separate scalar-logarithm/`fsum` implementation reads saved predictions
and checks per-user log-loss and MAE, differences, bootstrap draws, estimates and
independently interpolated CI endpoints to absolute tolerance `1e-12`.

From a clean, committed checkout, set `E1_FIT_DIR` and `E1_TEST_DIR` to the
historical fit and test run directories. Set `E1_CALIBRATION_PACKAGE` to a **new
external directory**, and `E1_CALIBRATION_SALT_FILE` to a secret salt file outside
both the repository and package. Generate the salt once and retain it privately
for exact export reproduction; never publish it:

```powershell
uv run python -c "import os,secrets; from pathlib import Path; p=Path(os.environ['E1_CALIBRATION_SALT_FILE']); p.parent.mkdir(parents=True,exist_ok=True); f=p.open('x',encoding='utf-8'); f.write(secrets.token_hex(32)); f.close()"
uv run dlab e1 calibrate --fit-dir $env:E1_FIT_DIR --test-dir $env:E1_TEST_DIR --package-dir $env:E1_CALIBRATION_PACKAGE --salt-file $env:E1_CALIBRATION_SALT_FILE --run e1-calibration-final
uv run pytest tests/research/test_e1_calibration.py -q
uv run pytest -q
```

Both existing run directories and existing package directories are refused.
Registered prediction and freeze hashes, complete historical inventories,
partition isolation, row identities and targets are checked before scoring;
input authentication is repeated after execution. Raw data and HLR inference
are unnecessary because the authenticated frozen predictions already exist.

New evidence remains untracked under `runs/<run-id>/`:

- `preregistration.json`, `provenance.json`, `manifest.json`: exact calibration
  protocol bytes, registered input hashes, source commit/inventory and immutable
  output hashes. The command record uses placeholders, not local paths.
- `folds.parquet`, `fold_calibrators.json`, `validation_oof_predictions.parquet`,
  `validation_cv.json`, `validation_bootstrap.npz`: fold membership, all 160
  fold-specific calibrators, out-of-fold predictions, every model's log-loss,
  MAE and descriptive reliability bins, all registered contrasts and shared
  user-bootstrap arrays.
- `all_validation_calibrators.json`, `posthoc_test_predictions.parquet`,
  `posthoc_test.json`, `test_bootstrap.npz`: all 16 frozen all-validation maps
  and secondary post hoc test evidence, never used for further selection.
- `validation_independent_check.json`, `test_independent_check.json`,
  `result.json`: independent discrepancies, unchanged frozen classification,
  checks, artifact references and limitations.
- `package_check.json`: package file hashes, size and a real fresh-process pandas
  load, float64 round-trip check and peak resident memory below 2 GB.

The external package contains only `README.md` and **uncalibrated** eight-model
predictions, with source-row identity, salted anonymous user hash, split, lag,
soft target and session count. It includes validation-fold membership and an
anonymous original-user ordering for exact outside CV/bootstrap reproduction;
original user IDs and salt are withheld. The README reproduces the protocol,
loss/bootstrap definitions and original uncalibrated test context, not calibrated
results. The package must stay below 100 MB. Export uses Parquet when a pandas
Parquet engine is available; otherwise `predictions.csv.gz` with round-trip
float64 parsing. The runner invokes `uv run --with pandas` solely for the isolated
load check; pandas is not a model dependency and the project lock is unchanged.

## Run the local learning app

The local startup order is **setup → export bundled bank → model setup → import →
serve**. The reviewed 44-entry work-topic bank is included at `src/delearn/data/work-bank.json`,
with its adjacent provenance manifest. An optional 365-entry DTZ bank is also bundled;
see [DTZ bank installation](docs/bank-setup.md#install-the-additional-dtz-bank) for
exporting the combined 409-entry catalog before model setup. The retained general bank, fitted weights
and calibration artifact remain external. A fresh checkout supplies exercises but
cannot start a fitted predictor without those model inputs; see
[model setup](docs/model-setup.md) for locating them or reproducing the research
pipeline. No synthetic model fallback is provided.

```powershell
# 1. Setup (commands run from the checkout root).
uv sync --locked
uv run dlab app init --db runs/app.sqlite
# 2. Export and validate the packaged work-topic bank without inference.
uv run python -m delearn.app_setup.bank_bundle --output data/processed/app-bank.json
# 3. Locate the frozen E1 fit and all-validation map, or first produce them with
#    the documented research commands. Set these two local input variables.
uv run dlab app setup-model --model-dir $env:APP_MODEL_SOURCE --calibrators $env:APP_CALIBRATORS --bank data/processed/app-bank.json --output data/models/app
$env:APP_DB = 'runs/app.sqlite'
$env:APP_PREDICTOR_CONFIG = 'data/models/app/predictor.json'
$env:APP_LLM_MODE = 'off'
# Set APP_SECRET privately to a random value of at least 32 ASCII characters.
uv run dlab app import-bank --from-file data/processed/app-bank.json
uv run dlab app replay
# 4. Serve the API and Ukrainian UI together; no Node.js/build/proxy is needed.
uv run dlab app serve --port 8000
```

Choose fresh database and output paths. Export reads the package resource, also
from an installed wheel, and refuses to overwrite its output. To include a trusted
external general bank, add `--general <general-bank.json>` to the export command
before model setup. Use the same combined bundle for model setup and one import
into a fresh database; this respects the general bank's certificate-only migration
restriction. Duplicate item revisions and conflicting unit definitions fail closed.
Updating the catalog in a database with learner history requires explicit
migration/replay; these commands do not perform that migration.

Enter `Jobcenter, Допоміжне дієслово в пасиві` in the scope field, or
choose the work topic and passive skill (`topics:["work"]`,
`skills:["passive_aux"]` in the API) for the prepared Jobcenter session. Imported
ready exercises need no content worker, LanguageTool server, downloaded dictionary
or inference. Exhausted or unsupported scopes can still return `content_pending`;
an unstarted worker does not replenish them. Automatic format selection allows
typing-only entries. Optional prose explanations need separate inference settings.

To regenerate content, follow [bank setup](docs/bank-setup.md): source-bound
curriculum, frozen corpus reservations and the full analyzer, LanguageTool and
independent-judge cascade with explicit bounded generation budget.
[Model setup](docs/model-setup.md) explains exact
input locations, hash receipts, the conservative unit mapping and refusal to
overwrite installed artifacts. Setup uses the frozen `hlr_history` model plus
`T=2.5030548448775112`; it does not refit or claim evaluated app calibration.
Inspect the bank report's realized per-skill/per-format coverage and pending
reasons instead of assuming every requested target became ready. Multiple choice
is offered only with current certificates; unsupported targets remain typing.

Open **http://127.0.0.1:8000/** and privately enter the configured `APP_SECRET`
(not a provider key). A same-origin HttpOnly, SameSite=Strict session cookie
keeps browser authentication across a backend restart. The secret is never in
the page source, URL or local storage. The UI has typing/choice exercises,
keyboard controls, explicit don't-know, diagnosis, feedback acknowledgement,
optional explanations, item reporting, session summaries and progress.

The [application guide](docs/application.md) documents the authenticated loopback
FastAPI API, portable predictor/bank configuration, both response formats, durable
feedback/session recovery, background content worker and Ukrainian explanations.
The work bank is bundled; provider credentials and fitted weights are not.
An additional 365-entry DTZ bank covers twelve fields and seven skills. It has
passed the automated gates and awaits independent editorial review. To export it
with the unchanged 44-entry work bank, use
`uv run python -m delearn.app_setup.bank_bundle --general src/delearn/data/dtz-bank.json --output data/processed/app-dtz-bank.json`.
Use that same combined bundle for `setup-model` and a single import into a fresh
database. See [DTZ bank installation](docs/bank-setup.md#install-the-additional-dtz-bank)
for provenance, coverage and remaining limits.
The app can also serve translation tasks in both directions (Ukrainian to German and
German to Ukrainian, typing only), built from the committed lexical inventory by
`uv run python -m delearn.translation build` (204 tasks packaged in
`src/delearn/data/translation-bank.json`; see
[translation bank](docs/lexical-inventory.md#translation-bank)). Add `--translation` to the
export command, then run a **new** `setup-model` and import into a **fresh** database: meaning
units change the predictor feature schema, and their forecasts apply the history model to
units without validation ([meaning units](docs/learning.md#meaning-units)).
`uv run python -m delearn.lexical build` writes the packaged lexical bank (gender, plural, auxiliary,
Partizip II, Präteritum and verb-frame items and two-slot article and noun tasks; `--lexical` on the
export command adds it, see [lexical bank](docs/lexical-inventory.md#lexical-facts-and-the-lexical-bank)).
Prepared work-topic passive tasks include `wird`, `werden`, `wurde` and `wurden`,
with explicit Ukrainian time/person/number/mood conditions; see
[bank coverage and regeneration](docs/bank-setup.md).
Inference is off by default. The app's explicit engineering default is frozen
`hlr_history` plus the all-validation temperature map; it is not evaluated evidence
of app calibration or a reversal of the original research conclusion.

```powershell
uv run pytest tests/e2e -q
uv run dlab app self-test --restart-at-each-boundary --run app-e2e
uv run dlab verify app --run app-e2e
```

Offline evidence uses real transactions, dictionary grading, learning/replay and
scheduling, authored protocol record/replay, and hard process exits at observed
SQL write/transaction boundaries. It does not replace a live provider smoke,
external LanguageTool acceptance, real-resource bank coverage or linguistic
quality evaluation. The guide gives the separately authorized live-smoke command.

Install the browser once for offline browser tests, then run them with the normal
suite. Every browser HTTP request is intercepted and fulfilled by the real ASGI
backend or deliberately failed; no provider/network call is permitted:

```powershell
uv run playwright install chromium
uv run pytest tests/e2e/test_browser_ui.py -q
uv run pytest -q
```

Optionally set `UI_SCREENSHOT_DIR` to an output directory to capture desktop and
mobile states and rendered contrast checks. Captures are generated outputs; do
not commit them. Details and limits: [browser interface](docs/browser.md).

## Local operational benchmark

Measure process-cold readiness, warm next/answer/feedback HTTP latency, shared-
SQLite throughput at 1/2/4/8 concurrent clients, isolated durable event submission,
and repeated hard-exit recovery with one offline command:

```powershell
$env:APP_LLM_MODE = 'off'
uv run python experiments/operations/benchmark.py --out runs/operations-local
```

The [benchmark protocol](docs/operations-benchmark.md) defines the fixed seed,
three repetitions, seven-skill/two-format authored workload, timing boundaries,
empirical p50/p95 and repetition spread. Results, raw databases, source commit
and anonymous machine description, hashes and scaling/recovery plots go to the
new **gitignored** `runs/operations-local/`; use a new directory for each run.
No paid calls or external inputs are used. This measures a local fixture-backed
single-user app, not provider latency, production-bank scale or human learning.

## Sources and licenses

**Software:** the original code and documentation are released under the [MIT License](LICENSE). Third-party code, fonts, models and data keep their own licenses; the scope notice in [`LICENSE`](LICENSE) lists the material shipped here, including CC BY-SA 4.0 dictionary-derived records and CC BY 2.0 FR Tatoeba sentences with per-item attribution.

**Duolingo learning traces:** Burr Settles, *Replication Data for: A Trainable Spaced Repetition Model for Language Learning*, Harvard Dataverse, version 1.0, [DOI 10.7910/DVN/N8XJME](https://doi.org/10.7910/DVN/N8XJME). Dataset terms: **[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)**. Noncommercial research use; the dataset is not redistributed here. The metadata's terms of use govern the data, separately from the software license.

**HLR source:** [duolingo/halflife-regression](https://github.com/duolingo/halflife-regression), commit `0041df0dcd436bf1b4aa7a17a020d9c670db70d8`, copyright © 2016 Duolingo Inc., **MIT**. Five unmodified software/documentation files are vendored under `vendor/hlr_reference/`, with the original license. The paper PDF is not vendored. This code is archival evidence; it is not imported into the Python 3 package or executed by the audit.

Please cite: Burr Settles and Brendan Meeder (2016), “A Trainable Spaced Repetition Model for Language Learning,” *ACL*, pp. 1848–1858, [DOI 10.18653/v1/P16-1174](https://doi.org/10.18653/v1/P16-1174).
