# Supplementary bounded analyses

These standalone commands recompute exploratory analyses of frozen research
evidence. They quantify target ambiguity, stored-response complementarity,
missing-label risk, fixed-cardinality reachability, and sensitivity to a
calibration family. They do not modify the application, fit a new original HLR
model, or replace the primary experiments and their decision rules.

Run commands from the repository root after `uv sync --locked`. Inputs remain
outside Git: downloaded resources, saved predictions, fitted parameter data,
and run evidence are not redistributed. Each command authenticates its declared
input bytes and refuses an existing output path. A caller-supplied SHA-256 must
come from an independently retained acquisition or run receipt; calculating a
digest from an arbitrary replacement input does not establish its provenance.
Outputs contain numerical summaries and input digests, without local paths or
learner/user identifiers. Hypothetical admission witnesses retain opaque
source-record identifiers, and optional diagnosis cluster tables retain
source-cluster identifiers so those calculations can be traced to their inputs.
Neither output is a new linguistic annotation or a participant-data export.

The small authored tests exercise the calculations and rejection cases. They
do not regenerate empirical results. Regeneration requires the authentic inputs
described below, including all saved records for the selected analysis.

## Interpretation

All five analyses reuse observed or simulated outcomes. Their resampling
intervals condition on fixed inputs, fits, and the empirical sampling units.
They do not include the uncertainty from research choices, model selection,
refitting, source selection, or generalization to human learning.

The primary recall classification remains D. The routing analysis fails its
added-risk criterion. The admission analysis supplies no measured grammatical
safety. The reachability analysis supplies no improved scheduling policy or
causal effect of changing introduction counts.

## First response within an aggregated trace

`first_response.py` reads the original
[Duolingo release 1.0](https://doi.org/10.7910/DVN/N8XJME), file ID 3091087,
and the official metadata response containing `data.latestVersion`. Its
compressed SHA-256 is
`26cf9b33f2e9b2e8aa9a8f262a017b30699ca2f625c56a12ce699d4ea7076873`.
The source is CC BY-NC 4.0; retain its attribution and usage restrictions.
The official metadata can be retained from the
[Dataverse API](https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/N8XJME).
Use the exact bytes of the
[pinned upstream README](https://raw.githubusercontent.com/duolingo/halflife-regression/0041df0dcd436bf1b4aa7a17a020d9c670db70d8/README.md),
SHA-256 `5f826cb353e271c16e67219ba8abc7dbc7d23d1ca59bd74833b429a738b38fb6`.
Raw acquisition is also documented in the repository's resource commands.

```powershell
uv run python -m experiments.supplementary.first_response `
  --raw $env:DUOLINGO_FILE --metadata $env:DUOLINGO_METADATA `
  --readme $env:DUOLINGO_README --out runs/supplementary/first-response.json
```

The full command scans every released row and includes German exactly when
`learning_language == 'de'`. It reports equal-row, equal-user and pooled-attempt
quantities separately. The sharp extrema assume unrestricted binary orders
consistent with each trace's counts: lower `1[s == n]`, upper `1[s > 0]`.
Additional response-process restrictions can narrow these outer bounds. Actual
response order, first lifetime exposure and unaided recall remain unidentified.

The descriptive user bootstrap uses 5,000 paired PCG64 draws, seed 771904,
lexicographic source-user order, int64 indices in chunks of 20, and linear
percentiles. User identifiers stay in memory. Adding `--max-rows 100000` runs
only a source-prefix smoke check after authenticating all compressed bytes;
its explicit prefix status cannot support a complete-source claim.

## Saved diagnosis routing and an action-class ceiling

`diagnosis_routing.py` needs the original synthetic and learner-corpus test run
directories. Each contains `scored.parquet`, `predictions.parquet`,
`attempted_panel.json`, `metrics.json` and `artifact_index.json`. Each historical
full-panel reference JSON supplies `metadata` with the saved index/scored/metric
hashes, dataset/scope/counts/source identity, and `routing` with the saved
directional predictions. Supply each reference's independently retained digest.

```powershell
uv run python -m experiments.supplementary.diagnosis_routing `
  --synthetic-run $env:DIAGNOSIS_SYNTHETIC_RUN `
  --synthetic-reference $env:DIAGNOSIS_SYNTHETIC_REFERENCE `
  --synthetic-reference-sha256 $env:DIAGNOSIS_SYNTHETIC_REFERENCE_SHA256 `
  --merlin-run $env:DIAGNOSIS_MERLIN_RUN `
  --merlin-reference $env:DIAGNOSIS_MERLIN_REFERENCE `
  --merlin-reference-sha256 $env:DIAGNOSIS_MERLIN_REFERENCE_SHA256 `
  --out runs/supplementary/diagnosis-routing.json
```

The loader binds references to indices, raw/scored predictions, attempted LLM
slots and source identities. It retains all four historical panels and all
attempts in rate denominators. Complete feedback requires the correct outcome
and full label set. MERLIN scoring projects native labels to the three declared
broad groups after routing; consensus uses native labels.

Defaults preserve 5,000 paired whole-source-cluster multinomial resamples,
sorted cluster order, PCG64 seed 830271 and linear percentiles. Only the four
common-six contrasts use 98.75% marginal intervals. Other intervals remain
descriptive. `--seed` and `--draws` identify separate sensitivity calculations.
Optional `--cluster-out <fresh-directory>` writes the paired ceiling count table.

The ceiling allows only empty-label confirmation, unchanged saved LLM output
and abstention. Its oracle uses gold and is not an implemented key matcher.
Dictionary negative diagnoses extend that action class. The conservative
route and the saved directional route are distinct, and the computed added-risk
check must be reported with any complementarity result. These data establish
neither independent linguistic truth nor actual inference-cost savings.

## Admission risk with unresolved grammar truth

`admission_risk.py` needs each original test run and its sealed source snapshot.
The run's independently retained `completion.json` digest anchors the artifact
index, attempted panel and normal/shadow stage records. The source snapshot
contains `inputs/` and `gold_exports/` and must match the attempt-panel hashes.
The controlled-study summary is a separate authenticated saved JSON input;
counting it does not rerun validators or supply missing historical truth.

```powershell
uv run python -m experiments.supplementary.admission_risk `
  --synthetic-run $env:ADMISSION_SYNTHETIC_RUN `
  --synthetic-source $env:ADMISSION_SYNTHETIC_SOURCE `
  --synthetic-completion-sha256 $env:ADMISSION_SYNTHETIC_COMPLETION_SHA256 `
  --merlin-run $env:ADMISSION_MERLIN_RUN `
  --merlin-source $env:ADMISSION_MERLIN_SOURCE `
  --merlin-completion-sha256 $env:ADMISSION_MERLIN_COMPLETION_SHA256 `
  --challenge-summary $env:ADMISSION_CHALLENGE_SUMMARY `
  --challenge-sha256 $env:ADMISSION_CHALLENGE_SHA256 `
  --output runs/supplementary/admission-risk.json
```

Calculations are exhaustive or exact rational arithmetic; no random seed
applies. For N source records, A admissions and exactly k hidden bad records,
the admitted bad count lies between `max(0, k-(N-A))` and `min(k,A)`.
An at-most contamination fraction q gives the upper risk
`min(floor(q*N),A)/A`. Conditional risk is undefined when A is zero.
All truth completions and witnesses are hypothetical. A `[0,1]` interval hull
expresses absent identifying labels, not an estimated grammar-error rate.
Fractional sensitivity thresholds are sufficient and may be conservative for
finite populations. Fresh iid zero-error sample-size arithmetic is explicitly
separate from inference about the fixed historical panels.

## Reachability at fixed realized introductions

`reachability.py` needs the original primary and sensitivity run root. It reads
`simulation-primary-registered/primary_nested_family/endpoints.parquet` and
`simulation-sensitivity-recovered/<scenario>/endpoints.parquet` for the seven
remaining scenarios listed in the module. All eight SHA-256 identities,
27-column schema, exact cohorts, paired policy support and initial-state hashes
are checked. The source argument is authenticated as bytes and never executed.

```powershell
uv run python -m experiments.supplementary.reachability `
  --runs-root $env:SIMULATION_RUNS_ROOT `
  --learner-source src/delearn/simulation/learner.py `
  --output runs/supplementary/reachability.json
```

The saved simulator assigns zero recall before introduction and probabilities
at most one afterwards, hence retained value K cannot exceed introduced count I.
The signed shortfall `K_comparator-I_proposed` is an obstruction at the fixed
realized cardinality. Positive-part shortfall is reported separately.
Nonpositive shortfall does not establish attainability. Zero-I ratios are
undefined and have explicit support exclusions; the bound remains defined.

The command preserves all eight scenarios and one continuous PCG64 stream,
seed 884021, 5,000 draws per scenario in lexicographic scenario order,
ascending integer learner order and int32 indices. Each mean's 97.5% interval
targets approximately 95% joint coverage for the two means by Bonferroni;
it does not cover all scenarios, components or Wilson intervals jointly.
The symmetric decomposition is descriptive. An exact authored counterexample
shows that identical observed decompositions permit opposite quota effects.

## Representation and calibration sensitivity

`representation.py` reconstructs predictions from the original frozen runs and
saved calibration parameter data. It needs the original run root, original
calibration protocol, the saved parameter JSON, the saved row-order table,
the saved prediction NPZ and their authenticated provenance receipt. These are
data inputs; the command imports no executable input file and refits no HLR
model. Every input digest must be independently retained.

The required retained data contract is:

- Original runs contain `e1-fit-cap5000/freeze.json`, the eight
  `models/<model>/validation.parquet` tables, the history/lexical `model.json`
  files and their coefficient/index arrays; `e1-test-cap5000-final/` contains
  `result.json` and `predictions.parquet`; `e1-german-data-cap5000/` contains
  `features.json` and `train/rows.parquet`. The checked-in calibration protocol
  pins original fit/test/validation identities. `--protocol` can name another
  copy of those exact protocol bytes.
- Parameter JSON has stages `fold_0` through `fold_9` and
  `all_validation_to_seen_test`. Each maps the eleven calibrated model names
  in the module to records with training-row/user counts and the saved
  constant, temperature, smooth-coefficient or isotonic parameters.
- Row order is CSV or Parquet with sequential `trace_row_id`, opaque
  `user_hash`, `split`, `validation_fold`, `delta_days`, `target`,
  `session_seen`, and the original eight `p_<model>` columns. Numeric values
  and group correspondence must agree exactly with the original saved tables.
- NPZ contains `models` in the declared fourteen-model order,
  `trace_row_id`, and the finite `predictions` matrix. It is opened with
  `allow_pickle=False`.
- The retained numerical-verification receipt has `inputs` entries with
  `sha256` and `bytes`, the fixed `bootstrap` settings, `authentication.rows`
  and `authentication.group_bijection`, all 121 `fit_verification.records`
  with stage/model/training/evaluation counts and zero user overlap, and
  `replay_max_abs_error`. Its digests must bind the supplied parameter,
  row-order and NPZ files and the original source artifacts. Input labels
  in that receipt are opaque and are never executed or copied to output.

Supply the genuine retained artifacts and receipt; inventing a receipt or
refitting replacements would define a different analysis. The command performs
the source joins, original-user fold reconstruction, parameter checks and
numerical recomputation itself; it requires no separate preprocessing program.

```powershell
uv run python -m experiments.supplementary.representation `
  --original-runs $env:RECALL_RUNS_ROOT `
  --parameters $env:RECALL_PARAMETERS --parameters-sha256 $env:RECALL_PARAMETERS_SHA256 `
  --row-order $env:RECALL_ROW_ORDER --row-order-sha256 $env:RECALL_ROW_ORDER_SHA256 `
  --saved-predictions $env:RECALL_PREDICTIONS --saved-predictions-sha256 $env:RECALL_PREDICTIONS_SHA256 `
  --provenance $env:RECALL_PROVENANCE --provenance-sha256 $env:RECALL_PROVENANCE_SHA256 `
  --out runs/supplementary/representation.json
```

The analysis uses equal-user soft-target loss, fixed folds, saved parameter
reconstruction, fitting-subset objective checks and paired user intervals.
Its 5,000 draws use PCG64 seed 240219 and the saved ascending opaque group order;
this order is authenticated against original groups. Three primary validation
practical criteria use upper family bounds below -0.002 nat. Seen-test intervals
are conditional exploratory summaries. Matching calibration family and lag
does not isolate causal history effects, remove prior test exposure, or establish
instructional benefit. The original recall classification remains D.

## Tests

```powershell
uv run pytest tests/research/test_supplementary_first_response.py tests/research/test_supplementary_diagnosis_routing.py tests/research/test_supplementary_admission_risk.py tests/research/test_supplementary_reachability.py tests/research/test_supplementary_representation.py -q
uv run pytest -q
```

The default suite is offline. Missing authentic local resources are reported as
skips by the corresponding existing tests; a skip is not a successful resource
check. See each command's `--help` for its exact input flags.
