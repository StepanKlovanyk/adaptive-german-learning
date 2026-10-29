# Learning state and scheduling

This module supplies deterministic state transitions and a constrained scheduling
policy. It does not select the deployed HLR fit, certify its calibration, fit a
human-learning transition, or measure an educational treatment effect.

## Interfaces

- `FrozenHLR.load(directory, encodings, expected_sha256=..., calibration=...)`
  verifies the frozen `model.json`, its accepted/selected HLR status, coefficient
  and index hashes, array shapes, and finite coefficients. `UnitEncoding` explicitly
  maps each app unit to optional training lexeme/lemma indicators and documented
  morphology coordinates. Unknown indicators contribute zero; omitted mappings
  are never guessed. The model, mapping and calibration jointly identify the
  predictor. No model family or calibration is selected automatically.
- `Calibration` is identity by default; optional `power` and `logit_temperature`
  maps have a positive configured parameter and preserve endpoints. The due time
  inverts that map. With identity it is exactly
  `last_exposure_ms - half_life_days * log2(target) * 86400000` (target `.90`).
- `Reducer(predictor, frozen_keys)` consumes existing `LearningEvent` and
  `EvidenceAtom` contracts through `EffectiveEvent(event, effective_at_ms)`.
  `advance(checkpoint, event)` and `replay(events)` share one pure transition.
  `initial(predictor)` creates all seven skill priors and the unintroduced catalog.
- `Checkpoint` includes `ModelState`, effective time, processed event digests,
  scored-answer identities and acknowledgement status. Persist the entire
  checkpoint and effective-event envelopes for incremental restart/imports.
  `snapshot(...)` returns immutable prefix/revision/time/predictor metadata and a
  probability; store it alongside a presentation. Reading never advances clocks.
- The `ModelProjector` adapter `Reducer.project(previous, event, evidence_prefix)`
  works with the current SQLite `Store`. That older interface persists only
  `ModelState`, so the adapter reconstructs from the full prefix (linear work per
  commit), using raw occurrence time as the default effective time. It deliberately
  has no process-local cache. The richer checkpoint API avoids prefix reconstruction.
  Store-side presentation snapshots and imported effective-time persistence require
  callers to use the richer records; they are not silently added to existing tables.
- `Candidate.from_task(task)` builds a candidate from a ready one-slot v2 task
  (see `delearn.domain.task`); `Candidate.from_bank(item, exercise)` validates the
  public/private pair and goes through the same one-slot adapter. The simulator
  catalog and the mathematical controls build their candidates from tasks made of a
  frozen key. A candidate carries one unit and skill,
  response format, choice count and certified-distractor availability. Keys are
  immutable item/revision lookups in the reducer. Diagnosis remains separate.
- `Scheduler.start(...)`, `choose(...)`, `complete(...)` use immutable `Session`
  ledgers. A `Selection` includes the updated reservation ledger, complete durable
  `SchedulerDecision`, chosen action and an accounting digest. Pass
  `selection.session` to `complete`; stale/double completion is rejected. State
  evidence is committed separately through the reducer, not by completing a time
  ledger. Callers must serialize session selection/completion around a presentation.

## Evidence and clocks

Each nonneutral answer projects once onto its unit, assessed skill, host lemma
and each explicitly authorized **expected** morphology tag. Three assessed
features do not become three unit attempts or three skill successes. Neutral
support adds nothing; conflicting outcome/weight support is rejected. Projection
records retain originating atom, constraint assessment and assessed-feature
identity. Unit/lemma evidence is not reconstructed by summing skills/features.
The initial contract has exactly one target unit. Dictionary diagnosis and
credit authorizations stay the responsibility of the domain credit boundary;
the reducer validates the frozen key, constraint, skill, feature and unit scope.

Correct typing credits `1`; correct MC credits `1-1/m`. Explicit no-recall credits
one unit and host-lemma failure of weight `1`, never skill/morphology failures.
Unresolved evidence stays neutral. Success resets its retrieval clock immediately;
failure waits for separately acknowledged feedback. An acknowledgement changes
exposure only, never counts. Duplicate event delivery is idempotent, conflicting
redelivery or an extra outcome/acknowledgement is rejected. Voiding rebuilds the
whole original hash-chain prefix without the voided answer/feedback effects.
No-evidence invalid items cannot introduce units even if feedback is recorded.

Effective times are nondecreasing, independent of raw occurrence/recording clocks.
A backdated correction needs a complete, ordered import/replay; negative decay and
future exposure clocks are rejected. Presentation snapshots preserve the exact
committed sequence prefix even when submissions share a millisecond or arrive in
reverse presentation order. A session cannot resume after its fixed value horizon.
New feedback at or beyond that horizon cannot introduce a unit or reset exposure.
Cancellation retains scored evidence and accounts already reported answer time;
it does not append a learning event. Already committed feedback remains idempotent.

In the application, skill/topic/unit filters restrict the initial review backlog
before the new-material cap is calculated. Unrelated due units consume no review
reservation. Future bank arrivals still use the saved original content scope.

Unit half-life uses square-root count features, frozen HLR coefficients and
bounds `15/1440` to `274` days. After all projections the assessed unit cache is
refreshed; affected siblings get an invalid feature hash (the zero digest),
without moving their exposure clocks. Every probability query constructs features
from current shared history and the frozen artifact, never a stale half-life
cache. Cache invalidation scans the catalog; there is no separate dependency index.

Skill propensity is a separate decayed logistic model: intercept `logit(.60)`,
success coefficient `.30`, failure coefficient `-.50`, decay `ln(2)/30` per day.
The priors are engineering choices, not fitted Duolingo skill parameters. A
read-only query decays masses without mutation. Decaying failures can increase
propensity; this is not an HLR forgetting curve. Propensity is never multiplied
by recall. `knowledge.pfa.observation_loss` weights each current observation
uniformly; its historical mass inputs retain credit weights. It is a fitting
primitive, **not** an automatic operational fitter. No refit is enabled before
training-only support, prospective splits and acceptance validation are available.
Any fitted propensity concerns scoreable outcomes under the frozen task/format
policy, not unconditional free-form correctness.

## Meaning units

A translation task (see [lexical inventory](lexical-inventory.md#translation-bank)) is a unit
of its own: one per sense and direction, with the lemma history shared with the grammar units
of the same lemma. A meaning unit carries no morphological tags, so the frozen history
model sees only its unit and lemma history. Applying `hlr_history` to such units is an
**unvalidated transfer**: the model was fitted and checked on word-level traces and the
app calibration was not evaluated for meaning units, so their forecasts are engineering
defaults, not evidence of recall. Because the predictor schema hash covers every encoding,
meaning units need a new predictor setup and a fresh learner database; an existing
database and its predictor configuration are never changed.

## Scheduling

The session fixes its horizon at start plus budget plus seven days. Its lifetime
is half-open: active before the horizon, expired at or after it. A new action's
reserved completion must precede the horizon; this does not censor accounting
for an action already started. The default
`direct_gain_v1` evaluates the tested unit only. It enumerates the two branches
of `binary_recall_v1`, calls the actual reducer on separate cloned states, and
acknowledges feedback at action end. A success emits ordinary assessed success
projections; failure emits explicit no-recall, without invented grammar blame.
Reviews use recall probability, MC uses `1/m+(1-1/m)*recall`, and an unintroduced
unit has success probability zero. Post-introduction half-life is computed after
that first failure and feedback, not from untouched zero counts.

Initial backlog is one capped reservation per due unit eligible under the same
skill, topic, unit and format filters as selection. The original catalog scope
remains available for later bank arrivals. Established inventories
allow `.30 * max(0, budget-backlog)` seconds of new material; completely empty
inventories allow the entire budget. New actions must fit both their remaining
quota and protected review reservation. Completing a reserved unit releases its
original reservation exactly once. Infeasible bank/format/cap/spacing/time
reservations are released with reasons. The initial new cap never increases.

There are at most two completed actions per unit and four per lemma per session;
a repeat needs 120 seconds **and** five intervening completed actions. After four
ordinary due reviews the next feasible due-review slot is oldest due first.
Other choices maximize nonnegative direct gain per reserved second, ties by due
time, unit and item identity. Not-due practice is allowed only without a feasible
due/new action and with positive gain. Aging may override negative gain and is
recorded explicitly. Urgency never changes knowledge state.

Automatic format uses MC below skill propensity `.55` when certified choices
exist; otherwise typing. Missing MC is logged as a bank-constrained typing
choice. Explicit format scope overrides that heuristic. It is not a calibrated
remediation rule.

Reservations are separate for `(review/introduction, format)`: priors are
20 seconds for MC review, 35 for typed review, 60 for introduction. After 30
completions in a stratum use the NumPy linear `.90` quantile of its latest 200
active durations, clipping **estimates only** to `[5,180]`. Active time includes
answer and feedback, excluding recorded interruptions. `complete` records both
reservation and actual duration, which may exceed 180 or the remaining real
budget. No next action starts after exhaustion. Real quota/budget overruns by an
already started action are logged, not retroactively censored.

For hard-budget simulations, pass the common already-sampled `known_costs` map
and complete with `known_cost=True`. Cost generation, stable encounter ordinals
and common-random-number channels belong to the simulator; the scheduler never
draws/retries a cost or sees simulator truth.

## Reproducible mathematical controls

Run from a committed source tree; outputs stay in ignored `runs/`:

```powershell
uv run pytest tests/property/test_knowledge_state.py tests/property/test_scheduler.py tests/integration/test_learning_projector.py -q
uv run dlab state replay-check --events 10000 --seed 2718 --run state-replay
uv run dlab scheduler constraint-check --sessions 1000 --seed 2718 --run scheduler-constraints
uv run dlab scheduler oracle-check --max-units 8 --run scheduler-oracle
uv run dlab verify learning --run state-replay,scheduler-constraints,scheduler-oracle
```

Reports identify command/config, source inventory, commit and exact numerical
outputs. Replay equality tolerance is `1e-10`. The adaptive oracle enumerates
feasible actions and both observation branches, maximizing total terminal
retained value with the same pure transitions, horizon and constraints. The
bounded comparison has two actions and two through eight units; it is exponential,
not a production optimizer. Actual gaps are saved, never assumed zero. The
separately labeled static additive knapsack control has budget 60, costs
`[35,30,30]`, gains `[.4,.3,.3]`: greedy `.4`, exact `.6`, gap `.2` up to floating
roundoff. Neither control is an empirical policy-performance result. A full
multi-learner scheduling experiment and live diagnosis integration are separate.
