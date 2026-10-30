"""Reproducible mathematical controls; handcrafted inputs, not learning evidence."""
from __future__ import annotations

import random

from delearn.domain.boundaries import contract_hash
from delearn.domain.contracts import AnswerKey, Constraint, Morph, Span, UnitRef, require
from delearn.domain.kinds import CURRENT
from delearn.domain.task import Slot, Task, task_from_key
from delearn.knowledge.pfa import DAY_MS
from delearn.learning.forecast import Candidate, binary_events
from delearn.learning.oracle import compare, compare_stacked, static_knapsack
from delearn.learning.policy import Scheduler
from delearn.learning.predictor import FrozenHLR, UnitEncoding
from delearn.learning.stacking import StackingScheduler
from delearn.learning.state import Reducer, initial
from delearn.repro import digest


ORACLE_V2_ALPHA = .5
ORACLE_V2_BUDGET = 105.  # seconds: a composite (52.5 s at alpha .5) can be followed by a single review or another composite
ORACLE_V2_ACTIONS = 3


def fixture(units: int = 8, *, shared_lemmas: bool = False, stacked: bool = False) -> tuple[Reducer, list[Candidate]]:
    """Authored units; with ``stacked`` also a two-slot typing task for every ordered pair of units of one lemma."""
    require(1 <= units <= 100, 'Invalid mathematical fixture size')
    keys, encodings, candidates, tasks = [], [], [], []
    for i in range(units):
        lemma = f'fixture{i // 3 if shared_lemmas else i}'
        morph = Morph(pos='VERB', person=3, number='Sing', tense='Pres', verb_form='Fin')
        unit = UnitRef(unit_id=f'de:VERB:{lemma}|present.slot{i}.v1', lemma_id=f'de:VERB:{lemma}',
                       lemma=lemma, form_id=f'present.slot{i}.v1', form=morph)
        constraint = Constraint(constraint_id=f'assessment{i}', skill='praesens_form', kind='paradigm_cell',
                                target_lemma_id=unit.lemma_id, lookup_lemma_ids=[unit.lemma_id],
                                assessed_feature_names=['person', 'number', 'tense'], expected_cells=[f'cell{i}'],
                                expected_morph=morph, fixed_context_spans=[], construction='present', evidence_sources=[])
        key = AnswerKey(key_id=f'key{i}', exercise_id=f'item{i}', revision=1, canonical_sentence='Er macht.',
                        gap_span=Span(start=3, end=8), canonical_answer='macht', accepted_answers=['macht'],
                        accepted_cell_ids=[f'cell{i}'], target_units=[unit], tested_constraints=[constraint],
                        incidental_skills=['passive_aux'], distractors=[], dictionary_manifest_sha256=digest('authored math fixture'),
                        contract_sha256='0' * 64)
        key = AnswerKey(**{**key.model_dump(), 'contract_sha256': contract_hash(key)})
        keys.append(key)
        encodings.append(UnitEncoding(unit=unit, tags={'person:3': 'person:p3', 'number:Sing': 'number:sg', 'tense:Pres': 'tense:pri'}))
        candidates.append(Candidate.from_task(task_from_key(key, 'praesens_form')))
    if stacked:
        slots = [Slot(slot_id='a', kind='praesens_form', mode='type_form', unit=k.target_units[0], choices=[], key=k) for k in keys]
        for i, first in enumerate(keys):
            for j, second in enumerate(keys):
                if i != j and first.target_units[0].lemma_id == second.target_units[0].lemma_id:
                    tasks.append(Task(registry_id=CURRENT.registry_id, task_id=f'stack{i}-{j}', revision=1, status='ready',
                                      sentence_with_marker='{a} und {b}', bank=None,
                                      slots=[slots[i], slots[j].model_copy(update={'slot_id': 'b'})]))
        candidates.extend(Candidate.composite(task) for task in tasks)
    predictor = FrozenHLR(('bias', 'unit_success', 'unit_failure', 'lemma_success', 'lemma_failure'),
                          (-1., 1.3, -.25, .15, -.1), encodings, model_sha256=digest('authored HLR coefficients v1'))
    return Reducer(predictor, keys, tasks), candidates


def replay_check(event_count: int, seed: int) -> dict:
    require(event_count > 0, 'Event count must be positive')
    rng = random.Random(seed)
    reducer, candidates = fixture()
    online = initial(reducer.predictor)
    events = []
    at = 0
    while len(events) < event_count:
        at += rng.randint(0, 100_000)
        item = rng.choice(candidates)
        next_state, pair = binary_events(reducer, online, item, bool(rng.getrandbits(1)), at, f'replay-{len(events)}')
        if len(events) + 2 <= event_count:
            online = next_state
            events.extend(pair)
        else:
            online = reducer.advance(online, pair[0])
            events.append(pair[0])
    replayed = reducer.replay(events)
    require(online == replayed, 'Online and replay checkpoints differ')
    require(reducer.advance(online, events[-1]) == online, 'Duplicate delivery changed state')
    return {'events': event_count, 'seed': seed, 'maximum_absolute_difference': 0.,
            'byte_identical': online.model_dump_json() == replayed.model_dump_json(),
            'final_state_sha256': digest(online.model_dump(mode='json')), 'duplicate_delivery_idempotent': True,
            'forecast_kernel': 'binary_recall_v1', 'tolerance': 1e-10}


def randomized_sessions(count: int = 1000, seed: int = 2718) -> dict:
    """Exercise all real constraints, not a random selection from a toy policy."""
    rng = random.Random(seed)
    reducer, candidates = fixture(12, shared_lemmas=True)
    action_count = repeats = aging_count = 0
    for index in range(count):
        state = initial(reducer.predictor)
        warm_count = rng.randint(0, len(candidates))
        for ordinal, item in enumerate(rng.sample(candidates, warm_count)):
            state, _ = binary_events(reducer, state, item, bool(rng.getrandbits(1)), ordinal * 1000, f'warm-{index}-{ordinal}')
        now = 10 * DAY_MS
        budget = float(rng.choice([0, 35, 60, 120, 300, 600, 1200]))
        # A fixed known cost per candidate: infeasible draws are never retried.
        costs = {c.identity: float(rng.choice([20, 35, 60, 90, 180])) for c in candidates}
        scheduler = Scheduler(reducer, [c for c in candidates if rng.random() > .12])
        session = scheduler.start(state, session_id=f'random-{index}', now_ms=now, budget_seconds=budget, known_costs=costs)
        cap = session.new_cap_seconds
        for _ in range(40):
            before = state.model_dump_json()
            selected = scheduler.choose(session, state, now, costs)
            require(state.model_dump_json() == before, 'Scheduling mutated mastery state')
            session = selected.session
            if selected.action is None:
                break
            action = selected.action
            require(action.cost_seconds <= session.remaining_seconds, 'Budget reservation exceeded')
            # Independent ledger assertions, not a second call to the policy's
            # feasibility predicate (which could reproduce the same mistake).
            previous = [(i, a) for i, a in enumerate(session.completed)
                        if a.candidate.unit_id == action.candidate.unit_id]
            host = reducer.predictor.encodings[action.candidate.unit_id].unit.lemma_id
            host_count = sum(reducer.predictor.encodings[a.candidate.unit_id].unit.lemma_id == host
                             for a in session.completed)
            require(len(previous) < 2 and host_count < 4, 'Unit/lemma action cap violated')
            if previous:
                position, last = previous[-1]
                require(now - last.ended_at_ms >= 120_000 and len(session.completed) - position - 1 >= 5,
                        'Repeat time/exercise spacing violated')
            if action.action_kind == 'introduction':
                require(action.cost_seconds <= session.new_remaining and
                        action.cost_seconds + session.review_reservation <= session.remaining_seconds + 1e-10,
                        'New dose consumed protected review time')
            repeats += int(any(a.candidate.unit_id == action.candidate.unit_id for a in session.completed))
            aging_count += int(selected.aging_override)
            end = now + round(action.cost_seconds * 1000)
            state, _ = binary_events(reducer, state, action.candidate, bool(rng.getrandbits(1)), end,
                                      f'random-{index}-{len(session.completed)}')
            session = scheduler.complete(session, selected, ended_at_ms=end,
                                         actual_active_seconds=action.cost_seconds, known_cost=True)
            require(session.accounted_active_seconds <= budget + 1e-10 and session.new_spent_seconds <= cap + 1e-10,
                    'Completed known-cost session violated budget or dose')
            require(session.new_cap_seconds <= cap, 'New cap increased')
            now = end
            action_count += 1
        else:
            raise AssertionError('Finite catalog/caps did not terminate')
    return {'sessions': count, 'seed': seed, 'completed_actions': action_count, 'repeated_units': repeats,
            'aging_overrides': aging_count, 'constraint_failures': 0, 'mastery_mutations_by_selection': 0,
            'known_cost_hard_budget': True}


def oracle_check_v2(max_units: int, max_actions: int = ORACLE_V2_ACTIONS) -> dict:
    """Planner v2 against the exact enumeration, on shared-lemma fixtures with a composite task for every same-lemma pair."""
    sizes = [n for n in (3, 5, 8) if n <= max_units]
    require(bool(sizes), 'Oracle v2 requires at least three units')
    reports = []
    for size in sizes:
        reducer, candidates = fixture(size, shared_lemmas=True, stacked=True)
        state = initial(reducer.predictor)
        for i, item in enumerate([c for c in candidates if c.attached is None]):
            state, _ = binary_events(reducer, state, item, i % 2 == 0, i * 1000, f'oracle-warm-{i}')
        scheduler = StackingScheduler(reducer, candidates, alpha=ORACLE_V2_ALPHA)
        now = 3 * DAY_MS
        session = scheduler.start(state, session_id=f'oracle-v2-{size}', now_ms=now, budget_seconds=ORACLE_V2_BUDGET,
                                  format_scope='type_form')
        reports.append(compare_stacked(scheduler, state, session, now, max_actions=max_actions))
    return {'adaptive_comparisons': reports,
            'interpretation': 'Tiny conditional policy comparisons; not human-learning evidence or a global optimality claim.'}


def oracle_check(max_units: int) -> dict:
    require(2 <= max_units <= 8, 'Oracle requires two to eight units')
    reports = []
    for size in range(2, max_units + 1):
        reducer, candidates = fixture(size, shared_lemmas=True)
        state = initial(reducer.predictor)
        for i, item in enumerate(candidates):
            state, _ = binary_events(reducer, state, item, i % 2 == 0, i * 1000, f'oracle-warm-{i}')
        scheduler = Scheduler(reducer, candidates)
        now = 3 * DAY_MS
        session = scheduler.start(state, session_id=f'oracle-{size}', now_ms=now, budget_seconds=70.)
        reports.append(compare(scheduler, state, session, now, max_actions=2))
    return {'adaptive_comparisons': reports,
            'static_counterexample': static_knapsack([35., 30., 30.], [.4, .3, .3], 60.),
            'interpretation': 'Tiny conditional policy comparisons; not human-learning evidence or a global optimality claim.'}
