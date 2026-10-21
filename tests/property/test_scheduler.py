"""Allocation, constraints, adaptive forecasts and exact enumeration controls."""
import numpy as np
import pytest

from delearn.knowledge.pfa import DAY_MS, update
from delearn.learning.duration import CompletionDuration, DurationHistory
from delearn.learning.forecast import binary_events
from delearn.learning.oracle import compare, static_knapsack
from delearn.learning.policy import Scheduler, Session
from delearn.learning.probes import fixture, randomized_sessions
from delearn.learning.state import initial

pytestmark = pytest.mark.property


def warm(reducer, items, count=None, success=True):
    state = initial(reducer.predictor)
    for i, item in enumerate(items[:count]):
        state, _ = binary_events(reducer, state, item, success, i * 1000, f'warm-{i}')
    return state


def test_thousand_randomized_sessions():
    report = randomized_sessions(1000, 2718)
    assert report['sessions'] == 1000 and report['constraint_failures'] == 0
    assert report['completed_actions'] > 1000
    assert report['mastery_mutations_by_selection'] == 0


@pytest.mark.parametrize('budget', [0., 35., 600.])
def test_empty_inventory_full_new_quota_and_fixed_horizon(budget):
    reducer, items = fixture()
    state = initial(reducer.predictor)
    scheduler = Scheduler(reducer, items)
    session = scheduler.start(state, session_id='empty', now_ms=DAY_MS, budget_seconds=budget)
    assert session.new_cap_seconds == budget
    assert session.horizon_at_ms == 8 * DAY_MS + round(budget * 1000)
    selected = scheduler.choose(session, state, DAY_MS)
    if budget < 60:
        assert selected.action is None
    else:
        assert selected.action.action_kind == 'introduction'
    assert selected.decision.horizon_at_ms == session.horizon_at_ms


def test_backlog_new_dose_and_release_once():
    reducer, items = fixture(8)
    state = warm(reducer, items, 3)
    scheduler = Scheduler(reducer, items)
    session = scheduler.start(state, session_id='dose', now_ms=DAY_MS, budget_seconds=600.)
    assert session.initial_backlog_seconds == 105.
    assert session.new_cap_seconds == pytest.approx(.3 * (600 - 105))
    selected = scheduler.choose(session, state, DAY_MS)
    assert selected.action.action_kind == 'review'
    end = DAY_MS + round(selected.action.cost_seconds * 1000)
    completed = scheduler.complete(selected.session, selected, ended_at_ms=end,
                                   actual_active_seconds=selected.action.cost_seconds, known_cost=True)
    assert len(completed.remaining_reservations) == 2
    assert completed.review_reservation == 70.
    assert completed.new_cap_seconds == session.new_cap_seconds
    assert completed.accounted_active_seconds == 35.


def test_large_due_backlog_blocks_new_dose():
    reducer, items = fixture(8)
    state = warm(reducer, items, 7)
    scheduler = Scheduler(reducer, items)
    session = scheduler.start(state, session_id='backlog', now_ms=DAY_MS, budget_seconds=120.)
    assert session.new_cap_seconds == 0.
    _, feasible, _ = scheduler.feasible(session, state, DAY_MS)
    assert all(a.action_kind == 'review' for a in feasible)


def test_blocked_due_bank_releases_reservation_without_increasing_cap():
    reducer, items = fixture(8)
    state = warm(reducer, items, 2)
    scheduler = Scheduler(reducer, items)
    session = scheduler.start(state, session_id='blocked', now_ms=DAY_MS, budget_seconds=600.)
    scheduler = Scheduler(reducer, items[2:])
    selected = scheduler.choose(session, state, DAY_MS)
    assert selected.session.review_reservation == 0.
    assert len(selected.session.released_reasons) == 2
    assert selected.session.new_cap_seconds == session.new_cap_seconds
    assert selected.action.action_kind == 'introduction'
    assert any('reservation_released:bank_or_format_unavailable' in r for r in selected.decision.constraint_reasons)


def test_known_infeasible_cost_never_redrawn_to_fit():
    reducer, items = fixture(2)
    state = initial(reducer.predictor)
    scheduler = Scheduler(reducer, items)
    costs = {c.identity: 180. for c in items}
    session = scheduler.start(state, session_id='cost', now_ms=0, budget_seconds=100., known_costs=costs)
    first = scheduler.choose(session, state, 0, costs)
    second = scheduler.choose(session, state, 0, costs)
    assert first == second and first.action is None
    assert all(c == 180 for c in costs.values())


def test_started_real_action_can_overrun_but_no_next_action_starts():
    reducer, items = fixture(2)
    state = initial(reducer.predictor)
    scheduler = Scheduler(reducer, items)
    session = scheduler.start(state, session_id='human', now_ms=0, budget_seconds=60.)
    selected = scheduler.choose(session, state, 0)
    after = scheduler.complete(selected.session, selected, ended_at_ms=600_000,
                               actual_active_seconds=500., interrupted_seconds=100.)
    assert after.accounted_active_seconds == 500. and after.new_spent_seconds == 500.
    assert scheduler.choose(after, state, 600_000).action is None
    assert after.completed[0].duration.reservation_seconds == 60.
    assert after.completed[0].duration.active_seconds == 500.


@pytest.mark.parametrize('offset_ms', [0, 1])
def test_session_expires_at_fixed_value_horizon(offset_ms):
    reducer, items = fixture(2)
    state = initial(reducer.predictor)
    scheduler = Scheduler(reducer, items)
    session = scheduler.start(state, session_id='expired', now_ms=0, budget_seconds=600.)
    selected = scheduler.choose(session, state, session.horizon_at_ms + offset_ms)
    assert selected.action is None and 'session_expired' in selected.decision.constraint_reasons


@pytest.mark.parametrize('offset_ms', [-1, 0, 1])
def test_session_action_must_finish_before_horizon(offset_ms):
    reducer, items = fixture(2)
    state = initial(reducer.predictor)
    scheduler = Scheduler(reducer, items)
    session = scheduler.start(state, session_id='boundary', now_ms=0, budget_seconds=600.)
    selected = scheduler.choose(session, state, session.horizon_at_ms - 60_000 + offset_ms)
    assert (selected.action is not None) == (offset_ms == -1)
    if offset_ms >= 0:
        assert any('horizon_infeasible' in reason for reason in selected.decision.constraint_reasons)


def test_typing_fallback_and_explicit_format_scope():
    reducer, items = fixture(2)
    state = warm(reducer, items, 1, False)
    # Explicit no-recall leaves skills neutral; supply a diagnosed skill failure
    # separately to exercise the format heuristic's weak-propensity input.
    skills = [update(s, 1000, 'failure', 1.) if s.skill == items[0].target_skill else s for s in state.model.skills]
    state = state.model_copy(update={'model': state.model.model_copy(update={'skills': skills})})
    scheduler = Scheduler(reducer, items)
    session = scheduler.start(state, session_id='weak', now_ms=1000, budget_seconds=600.)
    selected = scheduler.choose(session, state, 1000)
    assert any('bank_constrained_typing' in r for r in selected.decision.constraint_reasons)
    mc = items[0].model_copy(update={'format': 'multiple_choice', 'choice_count': 4, 'certified_distractors': True})
    scheduler = Scheduler(reducer, [*items, mc])
    session = scheduler.start(state, session_id='mc', now_ms=1000, budget_seconds=600.)
    _, feasible, _ = scheduler.feasible(session, state, 1000)
    assert all(a.candidate.format == 'multiple_choice' for a in feasible if a.candidate.unit_id == mc.unit_id)
    session = scheduler.start(state, session_id='typing', now_ms=1000, budget_seconds=600., format_scope='type_form')
    _, feasible, _ = scheduler.feasible(session, state, 1000)
    assert all(a.candidate.format == 'type_form' for a in feasible)


def test_aging_fifth_due_slot_chooses_oldest_not_highest_gain():
    reducer, items = fixture(8)
    state = warm(reducer, items)
    scheduler = Scheduler(reducer, items)
    session = scheduler.start(state, session_id='aging', now_ms=DAY_MS, budget_seconds=600.)
    session = Session(**{**session.model_dump(), 'ordinary_due_reviews': 4})
    _, feasible, _ = scheduler.feasible(session, state, DAY_MS)
    oldest = min((a for a in feasible if a.was_due), key=lambda a: (a.due_at_ms, a.candidate.unit_id, a.candidate.identity))
    selected = scheduler.choose(session, state, DAY_MS)
    assert selected.action == oldest and selected.aging_override
    after = scheduler.complete(selected.session, selected, ended_at_ms=DAY_MS + 35_000,
                               actual_active_seconds=35., known_cost=True)
    assert after.ordinary_due_reviews == 0
    assert 'aging_oldest_due_override' in selected.decision.constraint_reasons


def test_repeated_unit_needs_time_and_five_intervening_actions_and_caps():
    reducer, items = fixture(8)
    state = warm(reducer, items)
    scheduler = Scheduler(reducer, items)
    now = DAY_MS
    session = scheduler.start(state, session_id='spacing', now_ms=now, budget_seconds=1200.)
    first_item = None
    for index in range(7):
        session, feasible, reasons = scheduler.feasible(session, state, now)
        action = next(a for a in feasible if a.candidate.unit_id == items[index % 6].unit_id)
        if index == 0:
            first_item = action.candidate
        selected = scheduler.selection(session, state, now, feasible, action, False, reasons)
        end = now + 35_000
        state, _ = binary_events(reducer, state, action.candidate, True, end, f'space-{index}')
        session = scheduler.complete(session, selected, ended_at_ms=end, actual_active_seconds=35., known_cost=True)
        now = end
        if index == 0:
            assert scheduler._constraint(session, first_item, now) == 'repeat_time_spacing'
            assert scheduler._constraint(session, first_item, now + 120_000) == 'repeat_exercise_spacing'
        if index == 5:
            assert scheduler._constraint(session, first_item, now) is None
    assert scheduler._constraint(session, first_item, now + 120_000) == 'unit_cap'


def test_lemma_cap_across_different_forms():
    reducer, items = fixture(8, shared_lemmas=True)
    state = warm(reducer, items)
    scheduler = Scheduler(reducer, items)
    session = scheduler.start(state, session_id='lemma', now_ms=DAY_MS, budget_seconds=1200.)
    selected = scheduler.choose(session, state, DAY_MS)
    after = scheduler.complete(selected.session, selected, ended_at_ms=DAY_MS + 35_000,
                               actual_active_seconds=35., known_cost=True)
    # An explicit accounting fixture tests the across-form cap separately from spacing.
    first = after.completed[0]
    same_lemma = next(c for c in items if c.unit_id != first.candidate.unit_id and
                      reducer.predictor.encodings[c.unit_id].unit.lemma_id ==
                      reducer.predictor.encodings[first.candidate.unit_id].unit.lemma_id)
    after = Session(**{**after.model_dump(), 'completed': [first.model_copy(update={'candidate': same_lemma}) for _ in range(4)]})
    assert scheduler._constraint(after, first.candidate, DAY_MS + 180_000) == 'lemma_cap'


def test_duration_kind_strata_latest_two_hundred_and_linear_quantile():
    history = DurationHistory()
    for index in range(230):
        history = history.add(CompletionDuration(action_id=f'review-{index}', action_kind='review', format='type_form',
                                                  reservation_seconds=35., active_seconds=float(index + 1)))
    assert history.estimate('review', 'type_form') == min(180., np.quantile(np.arange(31., 231.), .9, method='linear'))
    assert history.estimate('introduction', 'type_form') == 60.
    assert history.estimate('review', 'multiple_choice') == 20.
    linear = DurationHistory(completions=[CompletionDuration(action_id=f'linear-{i}', action_kind='review', format='type_form',
                                                              reservation_seconds=35., active_seconds=float(i + 1)) for i in range(30)])
    assert linear.estimate('review', 'type_form') == pytest.approx(27.1)
    assert DurationHistory(completions=linear.completions[:29]).estimate('review', 'type_form') == 35.
    last = history.completions[-1]
    assert history.add(last) == history
    with pytest.raises(ValueError, match='Conflicting'):
        history.add(last.model_copy(update={'active_seconds': 2.}))


def test_scheduler_prefers_gain_per_second_over_absolute_gain():
    reducer, items = fixture(2)
    state = initial(reducer.predictor)
    for index, item in enumerate(items):
        state, _ = binary_events(reducer, state, item, True, 1000, f'ranking-{index}')
    costs = {items[0].identity: 20., items[1].identity: 90.}
    scheduler = Scheduler(reducer, items)
    session = scheduler.start(state, session_id='ranking', now_ms=DAY_MS,
                              budget_seconds=600., known_costs=costs)
    _, feasible, _ = scheduler.feasible(session, state, DAY_MS, costs)
    assert len(feasible) == 2
    assert all(action.was_due and action.action_kind == 'review' for action in feasible)
    assert {action.cost_seconds for action in feasible} == {20., 90.}
    # Independent objective oracle: do not use the scheduler's priority or sort key.
    best_rate = max(feasible, key=lambda action: action.gain / action.cost_seconds)
    best_gain = max(feasible, key=lambda action: action.gain)
    assert best_rate.candidate.identity != best_gain.candidate.identity
    selected = scheduler.choose(session, state, DAY_MS, costs)
    assert not selected.aging_override
    assert selected.action.candidate.identity == best_rate.candidate.identity


def test_exact_two_item_adaptive_oracle_and_static_nonzero_gap():
    reducer, items = fixture(2)
    state = warm(reducer, items)
    scheduler = Scheduler(reducer, items)
    session = scheduler.start(state, session_id='tiny', now_ms=DAY_MS, budget_seconds=35.)
    result = compare(scheduler, state, session, DAY_MS, max_actions=1)
    # With one action, disjoint lemmas and identical morphology-free predictor
    # coefficients, ranking by direct gain must match enumerated total gain.
    assert result['absolute_gap'] == pytest.approx(0., abs=1e-12)
    assert result['exact_nodes'] >= 5
    control = static_knapsack([35., 30., 30.], [.4, .3, .3], 60.)
    assert control['absolute_gap'] == pytest.approx(.2)


def test_selection_and_completion_do_not_mutate_state_and_are_bound_to_ledger():
    reducer, items = fixture(2)
    state = initial(reducer.predictor)
    scheduler = Scheduler(reducer, items)
    session = scheduler.start(state, session_id='pure', now_ms=0, budget_seconds=120.)
    before, session_before = state.model_dump_json(), session.model_dump_json()
    selected = scheduler.choose(session, state, 0)
    assert state.model_dump_json() == before and session.model_dump_json() == session_before
    after = scheduler.complete(selected.session, selected, ended_at_ms=60_000, actual_active_seconds=60., known_cost=True)
    assert state.model_dump_json() == before
    with pytest.raises(ValueError, match='Stale'):
        scheduler.complete(after, selected, ended_at_ms=120_000, actual_active_seconds=60.)
