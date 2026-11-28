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
Policy v1 has exactly one target unit per answer (policy v2 below has up to two). Dictionary diagnosis and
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

### Tasks with two scored slots (policy v2)

A frozen task holds one or two slots; slot 0 is the **anchor**, slot 1 the **attached**
slot, and their units are distinct. The attached slot may declare `depends_on` the anchor:
its answer then counts only when the anchor is right. A slot may also have one or two
**sub-choices** (a case next to a number, say): each has 2..4 options and tests one
assessed `(skill, feature)` of the slot's key, with distinct features; several may belong
to one skill. A slot with sub-choices is presented only as a choice slot. Let `k` be the
option count of a sub-choice and `m` the number of choices of a plain choice slot or the
product of the `k` of a sub-choice slot.

**Credit** (`credit_policy_v2`, `delearn.domain.slot_credit.credit_task`) gives each slot
exactly one unit atom, unless the whole answer is an invalid item (no atoms at all; an
invalid item in either slot empties the whole answer, whatever the dependency or a don't know).
A plain slot keeps the atoms of its kind's own credit rule for that slot's answer. A
sub-choice slot gives one feature atom per sub-choice (right: success of weight `1-1/k`;
wrong: failure of weight `1`; unresolved: neutral) and a unit atom for their conjunction:
success of weight `1-1/m` if every sub-choice is right, failure of weight `1` if any is
wrong, neutral otherwise. If the attached slot depends on the anchor and the anchor's unit
atom is not a success, every atom of the attached slot is neutral. "Don't know" covers
the whole answer: each slot not neutralized by the dependency gets a unit failure of
weight `1` and no feature blame; an answer with a don't know in one slot only is rejected.

**Projections** (`learning_state_v2`, `learning.state.task_projections`) authenticate
every atom against the frozen key of its own slot, exactly as for one slot, and then:

- *unit*: one projection per slot;
- *lemma*: one per task, from the **anchor's** unit atom on the anchor's lemma; the
  attached slot never reaches lemma history, whatever its lemma;
- *skill*: one per (slot, skill). A plain slot merges its non-neutral atoms as before;
  in a sub-choice slot the sub-choices of the skill are a conjunction (any failure:
  failure of weight `1`; all right: success of weight `1-1/prod(k)` over that skill's
  sub-choices; otherwise nothing). A skill tested by both slots is updated twice, once for
  each checked unit;
- *morph*: one per (slot, expected tag), merged within the slot as before; a sub-choice
  feature credits its own tag with its own weight `1-1/k`. A tag projected by both slots
  keeps only the anchor's observation.

Each slot is checked on its own: a plain slot's skill and feature projections must equal its
unit outcome; a sub-choice slot must carry one atom per sub-choice and its unit atom must
equal the conjunction recomputed from them; a dependent slot after an unsolved anchor
carries no non-neutral atom. The success weight of a plain slot follows the **presented**
mode recorded in the event, not the frozen item: typing `1`, choice `1-1/m` over the frozen
choices (one frozen choice slot may be presented either way, as the application already
does with one bank item); failure weighs `1`. Exposure works as for one slot: exposed
units are among those with a unit success, and the feedback of an answer with atoms
acknowledges all of its slot units, a slot neutralized by the dependency included; an
answer without atoms exposes nothing. Voiding removes the answer's and its feedback's effects.

**Versions.** The pair of the event's reducer policy and credit policy selects the rule:
`learning_state_v1` with `credit_policy_v1` (one target unit, unchanged) or
`learning_state_v2` with `credit_policy_v2` (a frozen task and `presented_modes`, the mode
of every slot). Other pairings are rejected, feedback and void events carry the pair of the
answer they refer to, and every event, including those of a voided answer during replay,
is dispatched by its own pair, so one journal may mix versions. As in v1, the events of a
voided answer are checked for their pair and their place in the hash chain only and add no
learning effect. Stored v1 events keep their
bytes and hashes: the new event field and the new task fields are absent from their
serialization. A one-slot plain task reduces under v2 to the same projections and the same
state as under v1. The `Reducer` takes frozen tasks next to frozen keys. The writers (the
store, the application, the simulator and the forecasts) still write v1; the store's feedback
and void records copy only the reducer policy, which must also copy the credit policy
before the store writes v2 events. `history_policy` and the predictor feature schema do not
change.

**Forecasts.** The binary forecast keeps its observation model: a slot success is the
all-right answer (every sub-choice right), a slot failure is explicit no-recall (unit
failure only, no feature atoms). The four joint branches of a two-slot action are exact
within that model, not over every mixed sub-choice answer.

Effective times are nondecreasing, independent of raw occurrence/recording clocks.
A backdated correction needs a complete, ordered import/replay; negative decay and
future exposure clocks are rejected. Presentation snapshots preserve the exact
committed sequence prefix even when submissions share a millisecond or arrive in
reverse presentation order. A session cannot resume after its fixed value horizon.
New feedback at or beyond that horizon cannot introduce a unit or reset exposure.
Cancellation retains scored evidence and accounts already reported answer time;
it does not append a learning event. Already committed feedback remains idempotent.

In the application, skill/topic/unit filters restrict the initial review backlog
before the new-material cap is calculated. A topic filter keeps only tasks tagged with a chosen topic
(for vocabulary tasks the topics of the lemma, see [topics](lexical-inventory.md#topics)). Unrelated due units consume no review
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

In `direct_gain_v1`, automatic format uses MC below skill propensity `.55` when certified choices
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

### Planner v2 (`direct_gain_v2`)

`StackingScheduler` (in `learning/stacking.py`) is the planner the application runs. It keeps the session ledger,
the horizon, the new-material dose, the review reservations and the repeat spacing of v1, and changes what an action
is worth, how its format is chosen and how ties are broken. Decisions it records carry
`policy_version: direct_gain_v2`; v1 decisions have no such field, so their ids and stored sessions are unchanged.
The simulation and the v1 controls still use `Scheduler`.

**Target weights.** The value of an action is the change in a weighted sum of horizon recall. The weight of a unit is
the weight of the slot kind that targets it: `1` for `noun_gender` and the two translation kinds, `.5` for the other
grammar kinds. The weights sit on slot kinds, not on unit kinds, because every grammar unit kind is `form`, so a unit
kind could not tell a gender drill from a case drill. A unit's weight comes from the slot kind of every one-slot
candidate for it (the skill its item is served under, whether or not its bank is ready) and of every frozen task
slot, so bank readiness never changes a weight. A unit targeted by kinds of different weights is a configuration error
and stops the scheduler at construction. The weighted gain of a one-slot action is exactly its
weight times the v1 gain. The weights are a design choice, not a measured quantity.

**Format ladder.** With automatic format a unit is typed when its last two answers (counted over the journal; a don't
know ends the streak, a neutral outcome is skipped, a voided answer counts for nothing) were successes and its recall
is at least `.7`; otherwise it gets a choice if a certified choice candidate exists, else typing. The streak ignores the
format of the earlier answers. The `.7` threshold is preliminary: it is not calibrated, and moving it changes the
format of an action and with it the cost stratum (typed or choice) its review reservation is drawn from. An explicit
format scope overrides the ladder.

**Ranking.** Candidates are ranked by weighted gain per reserved second, then earlier due time, then least recently
served skill, then least recently served answer surface in the session, then a hash of the session and unit, then the
item identity. The hash avoids a fixed alphabetical preference. The aging override orders by due time, then the hash.

**Composite actions.** After the anchor is chosen as in v1 among one-slot actions, the planner may attach one more
slot (a second unit of a two-slot task) to the same action. The task must keep the anchor's exact key: same key id,
revision, contract hash, skill and format. The cost is `c_A + alpha * c_v`, where `c_v` is the attached unit's own
standalone cost and `alpha = .5` is an assumption (the attached slot shares the sentence and the reading time), not a
measured fraction. A composite is accepted only if it adds value on its own and does not lower the rate:

- `g_c - g_A' > 0`, where `g_c` is the weighted gain of the composite and `g_A'` the gain of the anchor alone,
  both measured on the same two targets, so that spillover to the attached unit through a shared lemma is counted
  on both sides;
- `g_c / cost_c >= g_A' / c_A` (the rate rule). The `positive` ablation drops this second test.

Among the accepted partners the one with the highest marginal rate `(g_c - g_A') / (cost_c - c_A)` is attached.
Caps count slots per unit and tasks per lemma. For the new-material dose, the new part of a composite is the anchor
cost when the anchor is an introduction plus `alpha * c_v` when the attached unit is new, and the actual duration is
split in the same proportions; a reviewed attached unit releases its reservation. Composite completions do not feed
the app's duration estimates.

**Joint kernel `binary_recall_v2`.** A composite has four outcome branches (anchor failed or succeeded, attached
failed or succeeded), assumed independent given the learner state, each with its own v2 answer and feedback events.
A failure writes a unit atom only, with reason `binary_incorrect`. A dependent attached slot gets neutral evidence
when the anchor fails. The forecast works on a restricted checkpoint (the two units, their lemma and morph
aggregates and the whole skill state) that predicts like the full one; composite forecasts are not memoized. Slots with
sub-choices are rejected. The independence assumption is the main simplification: one sentence can make the two
answers correlated.

**Oracle v2.** `uv run dlab scheduler oracle-check --planner v2` enumerates, for up to eight units and one to four
actions, every anchor alone or with every physically feasible partner (including partners the rate rule would refuse),
using the same kernel, and maximises the weighted terminal value over all units. The greedy side is
`StackingScheduler.choose`. The report carries the gap and the share of greedy actions that attach a second slot.

**Limits.** The planner is greedy: it picks one action at a time and gives no guarantee for the whole session. The
oracle compares it with the optimum on tiny fixtures only. Open edge cases: a unit may appear in a task without a
one-slot candidate of its own (it is then reported as having no one-slot anchor and cannot anchor); composite
and one-slot actions are compared only through the anchor, so the best composite for a worse anchor is never
considered; attachment is limited to two slots, and the oracle fixtures build composites only for units of one lemma;
the cost of a unit never seen in a given mode falls back to the priors above.

## Reproducible mathematical controls

Run from a committed source tree; outputs stay in ignored `runs/`:

```powershell
uv run pytest tests/property/test_knowledge_state.py tests/property/test_scheduler.py tests/integration/test_learning_projector.py -q
uv run dlab state replay-check --events 10000 --seed 2718 --run state-replay
uv run dlab scheduler constraint-check --sessions 1000 --seed 2718 --run scheduler-constraints
uv run dlab scheduler oracle-check --max-units 8 --run scheduler-oracle
uv run dlab scheduler oracle-check --planner v2 --max-units 8 --run scheduler-oracle-v2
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
