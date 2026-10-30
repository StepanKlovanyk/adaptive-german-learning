"""Planner v2 on a stacked fixture: composite choice, caps, accounting, the format ladder, ranking and the joint kernel."""
import math
from unittest import mock

import pytest

from delearn.knowledge.pfa import DAY_MS
from delearn.learning.duration import CompletionDuration
from delearn.learning.forecast import (Candidate, binary_events, expected_gain, outcome_branches, restricted_context,
                                       weighted_gain)
from delearn.learning.policy import FeasibleAction, Scheduler, Session, estimated_new_seconds
from delearn.learning.probes import fixture, oracle_check_v2
from delearn.learning.state import Reducer, initial
from delearn.learning.stacking import StackingScheduler, _hash

pytestmark = pytest.mark.property
NOW = 3 * DAY_MS


def stacked(size=5, *, warm=None, budget=105., **options):
    """Shared-lemma units with a composite task for every same-lemma pair; unit i is warmed by a success if ``warm(i)``."""
    reducer, candidates = fixture(size, shared_lemmas=True, stacked=True)
    state = initial(reducer.predictor)
    for i, item in enumerate([c for c in candidates if c.attached is None]):
        if warm is None or warm(i):
            state, _ = binary_events(reducer, state, item, warm is not None or i % 2 == 0, i * 1000, f'warm-{i}')
    scheduler = StackingScheduler(reducer, candidates, **options)
    session = scheduler.start(state, session_id='plan', now_ms=NOW, budget_seconds=budget, format_scope='type_form')
    return reducer, candidates, state, scheduler, session


def brute_gain(reducer, state, item, now_ms, cost, horizon_ms, weights):
    """The expected change of the weighted recall of ``weights`` over the kernel's branches, on the full checkpoint."""
    def value(checkpoint):
        return sum(w * reducer.predictor.probability(checkpoint.model, j, horizon_ms) for j, w in weights.items())
    total = -value(state)
    for branch in outcome_branches(reducer, state, item, now_ms, now_ms + round(cost * 1000), 'brute'):
        after = state
        for event in branch.events:
            after = reducer.advance(after, event)
        total += branch.probability * value(after)
    return total


def reasons_of(selection):
    return selection.decision.constraint_reasons


# The rate rule

def test_rate_gate_refuses_a_partner_that_the_ablation_accepts():
    *_, rate_scheduler, rate_session = stacked(rule='rate')
    reducer, _, state, positive_scheduler, positive_session = stacked(rule='positive')
    gated = rate_scheduler.choose(rate_session, state, NOW)
    ablated = positive_scheduler.choose(positive_session, state, NOW)
    assert 'stack2-1:partner_rate_gate' in reasons_of(gated) and 'stack2-1:partner_attach' in reasons_of(ablated)
    assert 'stack2-0:partner_attach' in reasons_of(gated)


def test_the_partner_with_the_best_marginal_rate_is_attached_under_both_rules():
    for rule in ('rate', 'positive'):
        reducer, _, state, scheduler, session = stacked(rule=rule)
        _, feasible, _ = scheduler.feasible(session, state, NOW)
        anchor = next(a for a in feasible if a.candidate.item_id == 'item2')
        partners = scheduler.partners(session, state, NOW, anchor)
        assert {p.action.candidate.item_id for p in partners} == {'stack2-0', 'stack2-1'}
        marginal = {p.action.candidate.item_id: (p.action.gain - p.alone_gain) / (p.action.cost_seconds - anchor.cost_seconds)
                    for p in partners}
        chosen = scheduler.choose(session, state, NOW).action
        assert chosen.candidate.item_id == max(marginal, key=marginal.get)


def test_alone_gain_is_measured_on_the_same_two_targets():
    reducer, _, state, scheduler, session = stacked()
    _, feasible, _ = scheduler.feasible(session, state, NOW)
    anchor = next(a for a in feasible if a.candidate.item_id == 'item2')
    for partner in scheduler.partners(session, state, NOW, anchor):
        unit, attached = partner.action.candidate.unit_ids
        weights = {unit: scheduler.weights[unit], attached: scheduler.weights[attached]}
        assert partner.alone_gain == pytest.approx(
            brute_gain(reducer, state, anchor.candidate, NOW, anchor.cost_seconds, session.horizon_at_ms, weights), abs=1e-12)
        assert partner.action.gain == pytest.approx(
            brute_gain(reducer, state, partner.action.candidate, NOW, partner.action.cost_seconds, session.horizon_at_ms, weights),
            abs=1e-12)
        # The two units share a lemma, so the review also moves the other unit; the one-target gain misses that.
        assert partner.alone_gain != pytest.approx(scheduler.weights[unit] * expected_gain(
            reducer, state, anchor.candidate, NOW, anchor.cost_seconds, session.horizon_at_ms), abs=1e-12)


def test_a_composite_needs_the_anchors_exact_key():
    reducer, candidates, state, scheduler, session = stacked()
    task = reducer.tasks[('stack2-0', 1)]
    other = task.slots[0].key.model_copy(update={'revision': 2})
    foreign = task.model_copy(update={'task_id': 'foreign', 'slots': [task.slots[0].model_copy(update={'key': other}), task.slots[1]]})
    extended = Reducer(reducer.predictor, list(reducer.keys.values()), [*reducer.tasks.values(), foreign])
    planner = StackingScheduler(extended, [*candidates, Candidate.composite(foreign)])
    _, feasible, _ = planner.feasible(session, state, NOW)
    anchor = next(a for a in feasible if a.candidate.item_id == 'item2')
    assert {p.action.candidate.item_id for p in planner.partners(session, state, NOW, anchor)} == {'stack2-0', 'stack2-1'}


def test_the_marginal_test_catches_a_partner_that_only_lowers_the_pair():
    # An unintroduced attached unit adds nothing on its own target, so the pair cannot beat the anchor alone.
    reducer, candidates = fixture(3, shared_lemmas=True, stacked=True)
    state, _ = binary_events(reducer, initial(reducer.predictor), candidates[0], True, 0, 'only-one')
    scheduler = StackingScheduler(reducer, candidates, rule='positive')
    session = scheduler.start(state, session_id='plan', now_ms=NOW, budget_seconds=600., format_scope='type_form')
    _, feasible, _ = scheduler.feasible(session, state, NOW)
    for partner in scheduler.partners(session, state, NOW, next(a for a in feasible if a.candidate.item_id == 'item0')):
        assert partner.action.gain - partner.alone_gain > 0


def test_equal_marginal_rates_go_to_the_attached_unit_due_first():
    reducer, candidates, state, scheduler, _ = stacked(rule='positive')
    units = [next(c.unit_id for c in candidates if c.item_id == item) for item in ('item0', 'item1')]
    due = {u: reducer.predictor.due_at_ms(state.model, u, scheduler.retention_target) for u in units}
    assert len(set(due.values())) == 2
    earlier = min(due, key=due.get)
    disagreeing = 0
    for i in range(16):
        session = scheduler.start(state, session_id=f'plan-{i}', now_ms=NOW, budget_seconds=105., format_scope='type_form')
        _, feasible, _ = scheduler.feasible(session, state, NOW)
        anchor = next(a for a in feasible if a.candidate.item_id == 'item2')
        tied = [p._replace(action=p.action.model_copy(update={'gain': .05}), alone_gain=.01)
                for p in scheduler.partners(session, state, NOW, anchor)]
        assert len({p.action.cost_seconds for p in tied}) == 1
        with mock.patch.object(scheduler, 'partners', return_value=tied):
            chosen = scheduler._attach(session, state, NOW, anchor, None, [])
        assert chosen.candidate.attached.unit_id == earlier
        disagreeing += min(due, key=lambda u: _hash(session.id, u)) != earlier
    assert disagreeing  # some sessions' hash alone would pick the other unit


def test_a_unit_only_in_attached_slots_is_reported_as_without_an_anchor():
    reducer, candidates = fixture(3, shared_lemmas=True, stacked=True)
    only_attached = next(c.unit_id for c in candidates if c.item_id == 'item1')
    planner = StackingScheduler(reducer, [c for c in candidates if c.unit_id != only_attached])
    state = initial(reducer.predictor)
    session = planner.start(state, session_id='plan', now_ms=NOW, budget_seconds=105., format_scope='type_form')
    assert f'{only_attached}:no_one_slot_anchor' in reasons_of(planner.choose(session, state, NOW))


# Caps and accounting

def test_a_composite_counts_a_slot_for_each_unit_and_one_task_for_the_lemma():
    reducer, candidates, state, scheduler, session = stacked(3, warm=lambda i: i == 0, rule='positive', budget=600.)
    selection = scheduler.choose(session, state, NOW)
    assert selection.action.candidate.attached is not None
    done = scheduler.complete(selection.session, selection, ended_at_ms=NOW + 65_000, actual_active_seconds=selection.action.cost_seconds,
                              known_cost=True)
    by_unit, by_lemma = scheduler._constraint_index(done)
    assert sorted(by_unit) == sorted(selection.action.candidate.unit_ids) and all(len(v) == 1 for v in by_unit.values())
    assert list(by_lemma.values()) == [1]
    # The attached unit is held to the repeat spacing like the anchor.
    assert scheduler._unit_constraint(done, selection.action.candidate.attached.unit_id, done.completed[-1].ended_at_ms + 1) is not None


def test_mixed_review_and_introduction_split_the_new_dose_and_release_the_reviewed_unit():
    reducer, candidates, state, scheduler, session = stacked(3, warm=lambda i: i == 0, rule='positive', budget=600.)
    selection = scheduler.choose(session, state, NOW)
    action = selection.action
    assert (action.action_kind, action.attached.action_kind) == ('review', 'introduction')
    assert estimated_new_seconds(action) == action.attached.cost_seconds == scheduler.alpha * 60.
    done = scheduler.complete(selection.session, selection, ended_at_ms=NOW + round(action.cost_seconds * 1000),
                              actual_active_seconds=action.cost_seconds, known_cost=True)
    assert done.new_spent_seconds == pytest.approx(action.attached.cost_seconds)
    assert action.candidate.unit_id not in done.remaining_reservations
    assert Session.model_validate_json(done.model_dump_json()) == done
    # An actual duration scales the new share, not the whole action.
    longer = scheduler.complete(selection.session, selection, ended_at_ms=NOW + 200_000, actual_active_seconds=2 * action.cost_seconds)
    assert longer.new_spent_seconds == pytest.approx(2 * action.attached.cost_seconds)


def test_two_reviews_release_both_reservations():
    reducer, candidates, state, scheduler, session = stacked(3, warm=lambda i: True)
    selection = scheduler.choose(session, state, NOW)
    action = selection.action
    assert action.candidate.attached is not None and action.attached.action_kind == 'review'
    done = scheduler.complete(selection.session, selection, ended_at_ms=NOW + round(action.cost_seconds * 1000),
                              actual_active_seconds=action.cost_seconds, known_cost=True)
    assert not set(action.candidate.unit_ids) & set(done.remaining_reservations)
    assert done.new_spent_seconds == 0.


# The format ladder

def with_choices(candidates):
    return [*candidates, *(c.model_copy(update={'format': 'multiple_choice', 'choice_count': 4, 'certified_distractors': True})
                           for c in candidates if c.attached is None)]


@pytest.mark.parametrize('streak, recall, expected', [(2, .7, 'type_form'), (2, .69, 'multiple_choice'), (1, .95, 'multiple_choice'),
                                                      (0, .95, 'multiple_choice'), (9, .95, 'type_form'), (9, .3, 'multiple_choice')])
def test_the_ladder_types_after_two_successes_at_seventy_percent_recall(streak, recall, expected):
    reducer, candidates = fixture(1)
    state = initial(reducer.predictor)
    unit = candidates[0].unit_id
    scheduler = StackingScheduler(reducer, with_choices(candidates), streaks={unit: streak})
    with mock.patch.object(type(reducer.predictor), 'probability', return_value=recall):
        chosen, _ = scheduler._formats(state, None, NOW, {unit}, 'auto')
    assert [c.format for c in chosen] == [expected]


def test_a_unit_with_no_choice_candidate_is_typed_whatever_the_ladder_says():
    reducer, candidates = fixture(1)
    scheduler = StackingScheduler(reducer, candidates)
    chosen, reasons = scheduler._formats(initial(reducer.predictor), None, NOW, {candidates[0].unit_id}, 'auto')
    assert [c.format for c in chosen] == ['type_form'] and 'item0:bank_constrained_typing' in reasons


def test_a_fixed_format_scope_overrides_the_ladder():
    reducer, candidates = fixture(1)
    unit = candidates[0].unit_id
    scheduler = StackingScheduler(reducer, with_choices(candidates), streaks={unit: 5})
    for scope in ('type_form', 'multiple_choice'):
        chosen, _ = scheduler._formats(initial(reducer.predictor), None, NOW, {unit}, scope)
        assert [c.format for c in chosen] == [scope]


# Ranking

def feasible_action(candidate, *, gain=.1, cost=30., due=100):
    return FeasibleAction.model_construct(candidate=candidate, cost_seconds=cost, action_kind='review', due_at_ms=due, was_due=True, gain=gain)


def test_ties_fall_through_recency_of_skill_then_surface_then_the_hash():
    reducer, candidates = fixture(4)
    scheduler = StackingScheduler(reducer, candidates)
    session = scheduler.start(initial(reducer.predictor), session_id='plan', now_ms=NOW, budget_seconds=600.)
    actions = [feasible_action(c) for c in candidates]
    facts = {c.item_id: [(f'skill{i % 2}', f'surface{i // 2}')] for i, c in enumerate(candidates)}
    served = ({'skill0': 7, 'skill1': 3}, {'surface0': 1, 'surface1': 5})
    with mock.patch.object(scheduler, '_slot_facts', side_effect=lambda c: facts[c.item_id]), \
            mock.patch.object(scheduler, '_served', return_value=served):
        order = [a.candidate.item_id for a in sorted(actions, key=lambda a: scheduler._rank_key(session, a))]
        # skill1 was served earlier than skill0; within a skill the earlier-served surface comes first.
        by_skill = [facts[i][0][0] for i in order]
        assert by_skill == ['skill1', 'skill1', 'skill0', 'skill0']
        assert [facts[i][0][1] for i in order] == ['surface0', 'surface1', 'surface0', 'surface1']
    # Higher gain per second outranks everything; an earlier due time outranks service recency.
    assert min([feasible_action(candidates[0], gain=.1), feasible_action(candidates[1], gain=.2)], key=lambda a: scheduler._rank_key(session, a)
               ).candidate is candidates[1]
    assert min([feasible_action(candidates[0], due=200), feasible_action(candidates[1], due=100)], key=lambda a: scheduler._rank_key(session, a)
               ).candidate is candidates[1]


def test_the_final_tie_is_a_hash_of_session_and_unit_not_alphabetical():
    reducer, candidates = fixture(6)
    scheduler = StackingScheduler(reducer, candidates)
    for session_id in ('plan', 'other', 'third'):
        session = scheduler.start(initial(reducer.predictor), session_id=session_id, now_ms=NOW, budget_seconds=600.)
        actions = [feasible_action(c) for c in candidates]
        ranked = [a.candidate.unit_id for a in sorted(actions, key=lambda a: scheduler._rank_key(session, a))]
        assert ranked == sorted((c.unit_id for c in candidates), key=lambda u: _hash(session_id, u))
    # The order of one session is not the alphabetical one.
    assert ranked != sorted(ranked)


def test_a_weighted_one_slot_gain_is_the_weight_times_the_v1_gain():
    reducer, candidates, state, scheduler, session = stacked()
    item = candidates[0]
    v1 = expected_gain(reducer, state, item, NOW, 35., session.horizon_at_ms)
    for weight in (.5, 1.):
        scheduler.weights[item.unit_id] = weight
        assert scheduler._gain(state, item, NOW, 35., session.horizon_at_ms) == pytest.approx(weight * v1, abs=1e-15)


# The joint kernel

def test_joint_branch_probabilities_sum_to_one_and_follow_the_slot_probabilities():
    reducer, candidates, state, *_ = stacked()
    item = next(c for c in candidates if c.item_id == 'stack2-0')
    branches = outcome_branches(reducer, state, item, NOW, NOW + 50_000, 'kernel')
    assert len(branches) == 4 and sum(b.probability for b in branches) == pytest.approx(1.)
    odds = {item.unit_id: .8, item.attached.unit_id: .6}
    with mock.patch('delearn.learning.forecast.slot_probability', side_effect=lambda r, c, unit, *rest: odds[unit]):
        branches = outcome_branches(reducer, state, item, NOW, NOW + 50_000, 'kernel')
    # Order: anchor failed/attached failed, failed/succeeded, succeeded/failed, succeeded/succeeded.
    assert [b.probability for b in branches] == pytest.approx([.08, .12, .32, .48])


def test_one_slot_branches_are_the_failure_and_the_success_of_the_v1_events():
    reducer, candidates, state, *_ = stacked()
    item = candidates[0]
    failure, success = outcome_branches(reducer, state, item, NOW, NOW + 35_000, 'kernel')
    assert failure.probability + success.probability == pytest.approx(1.)
    assert [a.outcome for a in failure.events[0].event.atoms] == ['failure']
    assert success.events[0].event.atoms[0].outcome == 'success'


def test_a_failed_anchor_gives_a_dependent_slot_only_neutral_evidence():
    reducer, candidates, state, *_ = stacked()
    task = reducer.tasks[('stack0-1', 1)]
    dependent = task.model_copy(update={'slots': [task.slots[0], task.slots[1].model_copy(update={'depends_on': 'a'})]})
    planner = Reducer(reducer.predictor, list(reducer.keys.values()), [dependent])
    item = next(c for c in candidates if c.item_id == 'stack0-1')
    failed_failed, failed_succeeded, *_ = outcome_branches(planner, state, item, NOW, NOW + 50_000, 'kernel')
    for branch in (failed_failed, failed_succeeded):
        attached = [a for a in branch.events[0].event.atoms if a.unit_id == item.attached.unit_id]
        assert attached and {a.outcome for a in attached} == {'neutral'}


def test_the_restricted_context_predicts_like_the_full_checkpoint():
    reducer, candidates, state, scheduler, session = stacked()
    item = next(c for c in candidates if c.item_id == 'stack2-0')
    cut = restricted_context(reducer, state, item.unit_ids, NOW)
    assert len(cut.model.units) < len(state.model.units)
    for unit in item.unit_ids:
        assert reducer.predictor.probability(cut.model, unit, session.horizon_at_ms) == reducer.predictor.probability(
            state.model, unit, session.horizon_at_ms)
    branches = outcome_branches(reducer, state, item, NOW, NOW + 50_000, 'kernel')
    for full, small in zip(branches, outcome_branches(reducer, cut, item, NOW, NOW + 50_000, 'kernel')):
        after_full, after_small = state, cut
        for a, b in zip(full.events, small.events):
            after_full, after_small = reducer.advance(after_full, a), reducer.advance(after_small, b)
        for unit in item.unit_ids:
            assert (reducer.predictor.probability(after_small.model, unit, session.horizon_at_ms)
                    == pytest.approx(reducer.predictor.probability(after_full.model, unit, session.horizon_at_ms), abs=1e-15))


def test_the_composite_gain_follows_the_attached_units_state_and_is_never_stale():
    reducer, candidates, state, scheduler, session = stacked()
    item = next(c for c in candidates if c.item_id == 'stack2-0')
    weights = {u: .5 for u in item.unit_ids}
    horizon = session.horizon_at_ms
    first = weighted_gain(reducer, state, item, NOW, 50., horizon, weights)
    # Only the attached unit's own history changes.
    changed, _ = binary_events(reducer, state, next(c for c in candidates if c.unit_id == item.attached.unit_id and c.attached is None),
                               False, NOW - 1000, 'attached-only')
    second = weighted_gain(reducer, changed, item, NOW, 50., horizon, weights)
    assert second != pytest.approx(first, abs=1e-9)
    assert second == pytest.approx(brute_gain(reducer, changed, item, NOW, 50., horizon, weights), abs=1e-12)
    # Repeated calls at another time and another cost give the values of a fresh computation.
    for now, cost in ((NOW, 50.), (NOW + 3600_000, 50.), (NOW, 80.), (NOW + 10_000, 20.)):
        assert weighted_gain(reducer, state, item, now, cost, horizon, weights) == pytest.approx(
            brute_gain(reducer, state, item, now, cost, horizon, weights), abs=1e-12)


# Serialization and the oracle

def test_v1_records_carry_no_planner_v2_fields():
    reducer, candidates, state, scheduler, session = stacked()
    v1 = Scheduler(reducer, [c for c in candidates if c.attached is None])
    start = v1.start(state, session_id='plan', now_ms=NOW, budget_seconds=105., format_scope='type_form')
    selection = v1.choose(start, state, NOW)
    assert 'policy_version' not in selection.decision.model_dump(mode='json')
    assert 'attached' not in selection.action.model_dump(mode='json') and 'attached' not in selection.action.candidate.model_dump(mode='json')
    done = v1.complete(selection.session, selection, ended_at_ms=NOW + 35_000, actual_active_seconds=35., known_cost=True)
    assert 'attached' not in done.completed[0].model_dump(mode='json')
    planned = scheduler.choose(session, state, NOW)
    assert planned.decision.policy_version == 'direct_gain_v2'
    assert 'attached' in planned.action.candidate.model_dump(mode='json')


def test_the_oracle_is_never_worse_than_the_greedy_planner():
    for report in oracle_check_v2(5, max_actions=2)['adaptive_comparisons']:
        assert report['absolute_gap'] >= -1e-12 and report['optimal_value'] >= report['greedy_value'] - 1e-12
        assert report['greedy_attach_rate'] is None or 0 <= report['greedy_attach_rate'] <= 1
