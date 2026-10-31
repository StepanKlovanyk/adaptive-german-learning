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

## Exploratory extension: two-slot composite actions

This is a sensitivity analysis, **not part of the registered protocol**. The registered commands, `registration.json`
and every file they write are unchanged; the extension is the separate `stacked` command (`simulation/stacked.py`)
and writes only to its own run directory. Nothing in it is a confirmatory result, and it uses a scenario seed of its
own (derived like the engineering seeds, from `<scheduler namespace>:stacked/<scenario>`), so it does not reuse the
registered encounters.

```powershell
uv run python -m delearn.simulation stacked --fit-dir runs/simulation-fit --catalog-dir runs/simulation-catalog --learners 10 --days 3 --alphas .25,.5,.75,1 --workers 8 --run simulation-stacked-smoke
```

`--days` takes 1..90, `--first-learner` offsets the learner ids, and at least two learners are needed for the
intervals. The scenario is `primary_nested_family` (600 s a day, warm start).

### What it measures

It asks how the planner v2 (`learning.stacking.StackingScheduler`) behaves when an anchor action (a review or an
introduction) may carry one attached slot, as a function of what the attached slot costs. Three policies run on the same learners and the same
encounters:

- `single`: planner v2 with no composite actions. It does not depend on the cost fraction, so it runs once per learner
  and is shared by every alpha contrast.
- `stacked`: composites allowed, accepted by the rate rule (the pair must not lower the gain per second and must add
  value on its own targets).
- `stacked_positive`: the ablation, accepting any partner that adds value on its own targets. It exists only to
  measure the rule the rate gate rejects.

The composite actions are built when the catalog is loaded: a two-slot typing task for every ordered pair of catalog
units of one lemma (92 lemmas of the 500-unit catalog have two or more forms). Each slot carries its own unit's
catalog key, the slots are independent and neither depends on the other. They are not written into the catalog run.

The attached-slot cost fraction `alpha` takes the values .25, .5, .75 and 1. A composite costs the anchor's known cost
plus `alpha` times the attached unit's own known one-slot cost, so the driver only supplies one-slot costs, drawn as
in the registered experiment. The values of `alpha` are scenarios of an assumption, not an interval and not a
measurement; no composite duration has been measured.

Common random numbers carry over from the registered experiment with these rules. Each slot is an encounter of its own
unit and its ordinal advances separately. Truth is one draw per slot, `uniform(seed, learner, unit, ordinal,
'response')`, and both slots of an action read the hidden learner as it was before the action, then update it. The
observed events are built by the same outcome kernel (`binary_recall_v2`) that the planner forecasts with, never by
the driver. Session ids do not contain the policy name, so the hash part of the planner's tie-break is identical
across policies.

Outputs, under the run directory: `endpoints.parquet` (one row per learner and variant), `daily.parquet` (probes and
the session ledger by day), per-learner action traces that name the attached unit, `summary.json`, `benchmark.json`
and `resolved.json`. The probes are daily and read-only: the **weighted retained** value (the sum over units of the
unit's target weight times the true recall probability, with the weights of the slot kinds: 1 for noun gender, .5 for
the present-tense form) and the unweighted retained count. In this catalog the noun weight applies to the recall of an
isolated noun form, so the weighted value is not separately measured gender knowledge.

`summary.json` has, for each alpha, the day-`D` means per policy and the paired mean differences `stacked - single`,
`stacked_positive - single` and `stacked - stacked_positive` for the weighted retained value, the retained count and
the number of introduced units. The intervals are 95% percentile bootstrap intervals (the registered bootstrap seed
and draw count) that resample whole learners, one resample for every contrast, metric and alpha, so a learner's
differences move together. The means also cover the number of tasks, attachments and the attachment rate (attachments
over tasks), introduction and review slots, introduced units, time used with its review and new-material parts, and
cap hits. Review and new seconds are split by the planner's own formula for a mixed action and checked, session by
session, to add up to the accounted time. A cap hit is a unit that took its two slots, or a lemma that took its four
tasks, in a session.

### Interpretation and hypotheses

The contrast is conditional on the nested HLR simulator and on the assumed second-slot cost. It measures the whole
two-slot rule, not only saved seconds: a pair gives the lemma one observation where two single tasks give two, an
attached introduction uses less new-material time, the lemma cap counts tasks, and pairs change repeat spacing. A
difference may therefore have a cause other than time saved, and the experiment does not separate the causes.

These hypotheses were fixed before the first run and can be refuted by it:

1. At `alpha = 1` the rate rule attaches rarely and `stacked` is close to `single`.
2. `stacked` is not worse than `stacked_positive`.
3. Any benefit of `stacked` is larger at `alpha = .25` than at `alpha = 1`.

A result against them is reported as found.

### Limits

- Exploratory: the family of runs is not corrected for multiplicity and no confirmatory claim follows from it.
- The planner is a greedy one-step rule. An attachment can crowd out a better later task, and a refused one can leave
  seconds unused; the exact oracle on small fixtures measures that gap, this simulation does not.
- The composite is a pair of same-lemma forms with independent slots. Real stacked tasks (a noun with its article and
  case, a verb with its auxiliary) will have dependent slots and different costs.
- The two slots of an action succeed or fail independently given the learner state, in both the planner's forecast and
  the simulator. The simulator and the planner's predictor are related nested HLR models, so agreement between them is
  built in.
- Baselines (Leitner, fixed interval) are not run with composites; the comparison isolates the attachment rule against
  the one-slot planner v2.
- A short smoke run shows that the pipeline works, not a day-90 effect. Only a longer panel, sized after the smoke
  timings, can speak to the hypotheses.

## Exploratory variant: a monotone scheduler model

The scheduler's model (`hlr_history`) is an unconstrained half-life regression, and an unconstrained fit can give a
success-history feature a negative coefficient. On the scheduler split the fitted coefficients are bias 9.50,
`unit_success` +0.348, `unit_failure` -0.757, `lemma_success` -0.866 and `lemma_failure` -0.760. Every answer also
raises the lemma's history count, so one more correct answer shortens the believed half-life unless the lemma count is
about six times the unit count. The hidden learner of the simulation does not behave that way (its `unit_success` is
positive), so the planner believes that reviewing a word makes it less durable, and its belief updates are poor.

The monotone variant (`hlr_history_monotone`) is the same model and the same features fitted under sign bounds: the
coefficients of the success-history features (`unit_success`, `lemma_success`, `morph_history_success|*`) lie in
[0, 20], those of the failure-history features (`unit_failure`, `lemma_failure`, `morph_history_failure|*`) in
[-20, 0], and all others in [-20, 20]. A wholly correct answer therefore never shortens a believed half-life and a
wholly wrong one never lengthens it. A partly right answer updates each history with its own sign: a right sub-choice
inside a wrong slot can lengthen the half-life through its feature history, and a wrong anchor shortens the attached
unit through the shared lemma history even when the attached slot was right. A history feature whose name has no sign
rule is rejected rather than left unbounded.

`fit-monotone` refits it on the same training users of an existing fit, over the same regularization grid, and selects
on the same validation users. It opens only that fit's `scheduler` training and validation artifacts, each checked
against its recorded hash, and writes a run directory whose `scheduler/` can replace the original one:

```powershell
uv run python -m delearn.simulation fit-monotone --fit-dir runs/simulation-fit --run simulation-fit-monotone
uv run python -m delearn.simulation stacked --fit-dir runs/simulation-fit --catalog-dir runs/simulation-catalog --scheduler-fit-dir runs/simulation-fit-monotone --learners 10 --days 3 --run simulation-stacked-monotone
```

`stacked` and `panel` take the optional `--scheduler-fit-dir`; the simulator model, the catalog and the encounters still
come from `--fit-dir`. Without it every output, including `resolved.json`, is as before. With it the run records the
scheduler model hash and family and is marked exploratory. The registered `pilot`, `run`, `sensitivity` and `rerun`
commands have no such option: **the registered numbers stay on the original model**, and runs with the monotone model
are exploratory comparisons beside them.
