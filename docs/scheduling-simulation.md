# Conditional scheduling-policy simulation

The offline experiment compares the real `learning.policy.Scheduler` and
`learning.state.Reducer` with observation-only Leitner and fixed-interval
baselines. Only the learner is simulated. It makes no claim of a measured
educational treatment effect. The primary learner and policy are related nested
HLR models with different feature families and disjoint fitted users, not
independently validated causal practice mechanisms.

## Reproduction

Use the locked environment and a frozen German feature run created by the recall
experiment. Pass external inputs by argument; no local installation paths are
stored. In PowerShell, set `E1_DATA_DIR` to that run's directory. All commands below
write new, ignored output directories and refuse existing run identifiers.

```powershell
uv sync --locked
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:POLARS_MAX_THREADS = '1'
uv run python -m delearn.simulation fit --data-dir $env:E1_DATA_DIR --run simulation-fit
uv run python -m delearn.simulation catalog --fit-dir runs/simulation-fit --run simulation-catalog
# Engineering smoke only: not the scientific endpoint or registered sample.
uv run python -m delearn.simulation panel --fit-dir runs/simulation-fit --catalog-dir runs/simulation-catalog --learners 20 --days 3 --run simulation-smoke
uv run python -m delearn.simulation verify --source runs/simulation-smoke
# Complete independent 50-learner, 90-day pilot, all four intervals and both comparators.
uv run python -m delearn.simulation pilot --fit-dir runs/simulation-fit --catalog-dir runs/simulation-catalog --workers 14 --run simulation-pilot
# These refuse to run without the completed pilot and paired power report.
uv run python -m delearn.simulation run --fit-dir runs/simulation-fit --catalog-dir runs/simulation-catalog --pilot-dir runs/simulation-pilot --workers 14 --run simulation-primary
uv run python -m delearn.simulation sensitivity --fit-dir runs/simulation-fit --catalog-dir runs/simulation-catalog --pilot-dir runs/simulation-pilot --workers 14 --run simulation-sensitivity
uv run python -m delearn.simulation verify --source runs/simulation-primary
uv run python -m delearn.simulation verify --source runs/simulation-sensitivity
uv run python -m delearn.simulation rerun --source runs/simulation-primary/primary_nested_family --fit-dir runs/simulation-fit --catalog-dir runs/simulation-catalog --learners 0,1 --run simulation-replay-two
uv run python -m delearn.simulation rerun --source runs/simulation-primary/primary_nested_family --fit-dir runs/simulation-fit --catalog-dir runs/simulation-catalog --learners 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19 --run simulation-replay-sample
uv run pytest -q
```

A command implementation is not evidence that the corresponding scientific run
completed. Consult the saved manifest, progress, ledger validation and numerical
outputs. Incomplete panels cannot be treated as a completed-case policy ranking.
Do not extrapolate a short smoke outcome to the day-90 endpoint. Engineering
panels derive a distinct seed from `<scheduler namespace>:smoke/<scenario>` and
record an `engineering_` name, so even early registered-panel encounters remain
unopened before the independent pilot.

## Frozen inputs and boundaries

`simulation/registration.json` fixes independent seeds, sample sizes, scenarios,
endpoint clock, contrast family and bootstrap quantiles. The primary panel is
500 learners, 90 days, a 600-second daily budget, 500 units and 50 warm units.
Each sensitivity has 200 learners. Sensitivities are separate conditions for
300/1200-second budgets, all-cold initialization, a power-law curve, a fixed
learner-specific lognormal half-life multiplier, variable durations, and a
missed-practice block on session indices 31 through 37. The duration and missed
block conditions are separate rather than conflated. The split namespace is 1729,
the bootstrap namespace is 860281, and the primary scheduler namespace is
20261016. Catalog, pilot and sensitivity seeds are the unsigned big-endian first
four SHA-256 bytes of `<scheduler namespace>:<label>`; exact labels and values
are frozen in the registration. Scientific catalog/pilot/main commands reject
dependencies from another registration. Main panels also verify that the pilot
used these exact model and catalog artifacts.

Fitting opens **only** the original `train/rows.parquet`. It hash-ranks these
users into two equal halves, then hash-ranks each half into 80/20 fit/validation
splits. Each role fits its own vocabulary and uses the recall experiment's
current four penalties, three deterministic starts, 5,000-iteration per-start
limit, acceptance controls, equal-user log loss, validation tie rule and
training-only deterministic refit. Simulator uses `hlr_counts`; scheduler uses
`hlr_history`. No original held-out labels are opened. Fit evidence records
candidate objectives, statuses, gradients and saturation, inner user membership
and the source-row hash. Artifacts are portable, checksum-authenticated JSON and
NumPy arrays without wall-clock-dependent fields.

The catalog uses only simulator inner-training German identities. It contains
200 present person-number verb forms and 300 gender-known noun forms. Lemmas are
hash-ranked and up to two forms are preferred before more lemmas; remaining forms
fill the stratum. Units must have a replayable source row with 1..30 prior
attempts and a lag of 0..3650 days. These are **synthetic isolated lexical-form
recall keys** checked against the parsed source, not grammatical sentence tasks
or independently dictionary-certified exercises. Canonical lemma/form/morphology
mappings survive the saved per-learner catalog permutation. Unknown morphology is
never inferred. Only explicitly assessed categorical targets receive success
history; no-recall never creates grammar-failure evidence.

For 50 units in the common permutation, a source count/lag configuration is
sampled independently from the saved training pool. Its source success/failure
multiset gets a deterministic synthetic ordering and 60-second spacing ending
at the sampled lag before day zero. The original unknown response ordering and
left-truncated source lemma/morphology aggregates are **not** asserted to have
been recovered. Their only replacement is the explicitly saved replay history.
Excluded rows and their reasons are counted. Source attempt cap, independent
per-unit sampling and constructed timing limit external representativeness.
Warm outcomes condition the initialization; they are replayed rather than sampled
from a cold simulator. A first warm observation can therefore be correct. The
zero-unaided-recall introduction rule applies to new actions in the experiment,
not to the conditioned historical observations. All-cold initialization skips
warm observations. An abstract positive time origin allows nonnegative app
timestamps while keeping warm events before session zero.

`policies.py` imports no hidden learner implementation. It receives only app
checkpoints, observed feedback and the known candidate cost map. Hidden counts,
parameters, multiplier and true probabilities stay in `learner.py`/`runner.py`.
True probabilities are written to evaluation evidence only after selection.

## Transitions, costs and dose

Both observations and forecasts call the actual pure reducer through
`binary_recall_v1`. Correct typing credits one unit, host lemma and explicitly
assessed success targets. Failure is explicit no-recall with one unit/host-lemma
failure, never fabricated skill or morphology failure. Both acknowledge feedback
at action end. New units fail before their first teaching feedback. True counts
update separately and exposure resets on feedback.

A direct-only forecast projects a cloned checkpoint onto the tested unit and its
complete feature dependencies. Committed events and both forecast branches invoke
the same pure `Reducer.apply_knowledge` projection/feedback kernel. Journal hashes,
answer delivery indexes and cursor authentication remain in `advance`; ephemeral
forecasts reuse ordinary authorized binary projection templates rather than
constructing throwaway authenticated journals. Only derived half-life/hash cache
materialization is deferred in a transient forecast, never count/skill/clock
updates. Full spillover forecasts retain the full catalog. Tests compare to full
ordinary authenticated event-branch enumeration, including MC, shared lemmas,
calibration, repeated calls and changed clocks/costs.

Direct forecasts memoize the two resulting half-lives by candidate and complete
raw unit/lemma/morphology count dependencies (not rounded probabilities). Exposure
age and the fixed horizon are evaluated afresh by the ordinary retention function.
The 8,192-entry bound is independent of trajectory length. Predictor caches are
bounded to 16,384 numeric vectors and eight immutable state indexes; dense feature
hashes are computed lazily using exactly the canonical dense JSON bytes, without
Python loops over zero coordinates. No hidden learner state or time-dependent
recall is cached. Inputs must not be mutated in place. Cache access is synchronized.
Incremental reduction reuses immutable unchanged leaves; exact inverse dependency
indexes invalidate shared-feature siblings. Session/feasible records reuse validated
immutable leaves and check newly derived scalars instead of revalidating entire
histories. Fresh strict-validation and trajectory-byte comparisons cover these paths.

Baseline due tables are reconstructed from ordered feedback. Leitner boxes are
0..5 with intervals 1/2/4/8/16/32 days; first failure stays at zero, success moves
up one, review failure resets to zero. Fixed interval is feedback end plus the
pilot-selected interval. Both choose oldest feasible due review, then the first
feasible new unit in the common permutation, otherwise stop. They use the real
scheduler's common budget/dose/reservation/cap/spacing/completion path; computing
unused greedy gains is explicitly disabled. Their due sets can produce different
introduction doses: this is a **complete-policy** comparison, not an isolated
review-order experiment.

Session indices are 0..89. Day-30/day-60 probes precede those sessions; the day-90
probe has no following practice. Probes are read-only. This terminal endpoint is
not the scheduler's seven-day session lookahead objective. Missed sessions have
zero available budget. Unused-time ledgers measure unused *available* session
time, not a hypothetical allowance on missed days.

Fixed costs are 35/60 seconds. Variable costs use a mean-parameterized lognormal
with CV .35, clipped to [5,180] and quantized to milliseconds before selection.
Known cost is drawn once per learner/unit/integer next-exposure ordinal/channel,
not retried until feasible. Response uses a separate encounter-keyed SHA-256
uniform channel with the same key across policies. No universal variance
reduction is claimed; covariance, correlation and difference variance are
reported. Active time includes feedback, with no simulated interruptions or
budget borrowing. Learner multiplier is `exp(N(0,.3²))`, sampled once before
warm-up and applied in log space before clipping at every state update, never
compounded. Its theoretical mean is `exp(.045)`, not one.

## Inference and outputs

The pilot evaluates all four intervals on an independent 50-learner panel, using
common encounters across intervals and choosing the largest day-90 retained mean,
exact ties toward the shorter interval. Its
additional proposed/Leitner trajectories support paired SD/correlation, a
normal-approximation interval-width/detectability report for a one-item reference,
and 5,000 pilot-bootstrap uncertainty draws **before** any registered main output.
One item is not a new success criterion; the pilot is selection-conditional and
not a power guarantee.

Each learner is flushed separately to Parquet and deterministic gzip JSON. Saved
records include catalog order, explicit warm observations/source rows, integer
encounter ordinals, channels, costs, complete decisions, action clocks, daily
allocation ledgers, probes, endpoint and full final checkpoint. No all-learner
state is retained in memory. `--workers` accepts 1..14; independent spawned workers
load frozen inputs once, each execute one learner at a time and flush only their
own learner directory. At most one task per worker is in flight. The parent
receives only endpoints/resource summaries and assembles them in the original
learner order, independent of completion order. Every random channel is keyed by
learner identity, never process/worker identity. Each numeric library uses one
thread. Aggregate parent/child RSS is sampled separately from numerical evidence.
Resource timings are separate from deterministic numerical evidence. `rerun` checks every per-learner evidence byte, not just an
aggregate mean, excluding resource timings only.

Results use 5,000 shared paired learner resamples. Both mean and median paired
differences have ordinary 95% percentile intervals. Only primary day-90
proposed-minus-Leitner and proposed-minus-fixed belong to the confirmatory
family; improvement additionally requires the paired Bonferroni 97.5% interval
(quantiles .0125/.9875) wholly above zero. Other scenarios/medians are exploratory.
Intervals are approximate and conditional on the frozen fit/catalog/transitions,
not exact familywise guarantees or human-effect uncertainty. Per-learner
differences, SD, range, quantiles, zero fraction, influence and top-1% share are
saved. Covariance/correlation and achieved interval widths qualify interpretation.

Completed panels emit numerical JSON, `T13_e4_primary`/`T14_e4_paired`/
`T15_e4_sensitivity` CSV and Markdown, bootstrap arrays and SVG retention/time
allocation figures with exact series/hash JSON sidecars. Sensitivity aggregation
adds its paired-difference figure. Missing or failed scientific panels have no
invented result tables or empty success plots.
