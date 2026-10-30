"""Planner v2, the rules that need no learner state: target weights, the attachment verdict and the ladder streaks."""
import pytest

from delearn.domain.kinds import KINDS_V1, KINDS_V2
from delearn.domain.task import task_from_bank
from delearn.learning.forecast import Candidate, binary_events
from delearn.learning.probes import fixture
from delearn.learning.stacking import partner_verdict, unit_streaks, unit_weights
from delearn.learning.state import initial
from tests.slot_support import entries, pick, reducer_for, slot_of, task_of

WEIGHTS = {'translate_uk_de': 1., 'translate_de_uk': 1., 'noun_gender': 1., 'praeteritum_strong': .5, 'praesens_form': .5,
           'partizip_ii': .5, 'perfekt_aux': .5, 'passive_aux': .5, 'prep_case': .5}


def test_every_slot_kind_has_the_declared_weight():
    assert {k.kind for k in KINDS_V2.slot_kinds} == set(WEIGHTS)
    for registry in (KINDS_V1, KINDS_V2):
        assert all(k.target_weight == WEIGHTS[k.kind] and 0 < k.target_weight <= 1 for k in registry.slot_kinds)


def candidate_of(entry, **changes):
    return Candidate.from_task(task_from_bank(entry.item, entry.exercise)).model_copy(update=changes)


def test_unit_weights_follow_the_slot_kinds_of_candidates_and_tasks():
    gender, case = pick('noun_gender'), pick('prep_case')
    ids = gender.item.answer_key.target_units[0].unit_id, case.item.answer_key.target_units[0].unit_id
    candidates = [candidate_of(gender), candidate_of(case)]
    reducer = reducer_for(keys=[gender.item.answer_key, case.item.answer_key])
    assert unit_weights(reducer, candidates) == {ids[0]: 1., ids[1]: .5}
    # A bank that is not ready still fixes the weight.
    assert unit_weights(reducer, [candidate_of(gender, ready=False)]) == {ids[0]: 1.}
    # A task slot counts like a candidate.
    task = task_of(slot_of(gender, 'a', typing=True), slot_of(case, 'b', typing=True))
    assert unit_weights(reducer_for([task]), []) == {ids[0]: 1., ids[1]: .5}


def test_the_shipped_banks_give_every_unit_a_single_weight():
    keys = [e.item.answer_key for e in entries()]
    weights = unit_weights(reducer_for(keys=keys), [candidate_of(e) for e in entries()])
    assert len(keys) > 500 and set(weights.values()) == {.5, 1.}


def test_a_unit_with_slot_kinds_of_different_weights_fails_fast():
    gender, case = pick('noun_gender'), pick('prep_case')
    candidates = [candidate_of(gender), candidate_of(case).model_copy(update={'unit_id': candidate_of(gender).unit_id})]
    with pytest.raises(ValueError, match='different weights'):
        unit_weights(reducer_for(keys=[gender.item.answer_key, case.item.answer_key]), candidates)


def test_a_candidate_without_a_frozen_key_fails_fast():
    gender, other = pick('noun_gender'), pick('prep_case')
    with pytest.raises(ValueError, match='no frozen key'):
        unit_weights(reducer_for(keys=[other.item.answer_key]), [candidate_of(gender)])


def test_rate_gate_refuses_an_attachment_that_lowers_the_rate():
    # Anchor .20 in 10 s; the attachment adds .001 for 20 s more, and another review would give .19 in 10 s.
    assert partner_verdict('rate', .201, 30., .20, 10.) == 'rate_gate'
    assert .201 / 30 < .19 / 10
    # The ablation rule has no gate and accepts it: the rejected behaviour it exists to measure.
    assert partner_verdict('positive', .201, 30., .20, 10.) == 'attach'
    # An attachment that keeps the rate passes the gate.
    assert partner_verdict('rate', .25, 12., .20, 10.) == 'attach'
    assert partner_verdict('rate', .30, 14., .20, 10.) == 'attach'


def test_marginal_gain_must_be_positive_even_when_the_rate_gate_passes():
    # A negative anchor-alone gain lets a partner that lowers the pair's value pass the rate gate alone.
    joint, cost, alone, alone_cost = -.06, 15., -.05, 10.
    assert joint / cost >= alone / alone_cost
    for rule in ('rate', 'positive'):
        assert partner_verdict(rule, joint, cost, alone, alone_cost) == 'no_marginal_gain'
    assert partner_verdict('rate', .0, 15., .0, 10.) == 'no_marginal_gain'


def events_of(reducer, candidates, steps):
    """Journal events for (candidate index, success) steps, one answer each, in order."""
    state, events = initial(reducer.predictor), []
    for i, (index, success) in enumerate(steps):
        state, pair = binary_events(reducer, state, candidates[index], success, 1000 * (i + 1), f'answer-{i}')
        events.extend(e.event for e in pair)
    return events


def test_streaks_count_successes_since_the_last_failure_in_journal_order():
    reducer, candidates = fixture(3)
    units = [c.unit_id for c in candidates]
    events = events_of(reducer, candidates, [(0, True), (0, True), (1, False), (1, True), (0, False), (0, True), (2, True), (2, True), (2, True)])
    assert unit_streaks(events) == {units[0]: 1, units[1]: 1, units[2]: 3}
    assert unit_streaks([]) == {}


def test_a_voided_answer_contributes_nothing_whichever_of_its_events_is_named():
    reducer, candidates = fixture(2)
    unit = candidates[0].unit_id
    events = events_of(reducer, candidates, [(0, True), (0, True), (0, False)])
    scored, feedback = events[4], events[5]
    assert scored.kind == 'answer_scored' and feedback.kind == 'feedback_received'
    assert unit_streaks(events) == {unit: 0}
    for named in (scored, feedback):
        void = scored.model_copy(update={'kind': 'evidence_voided', 'event_id': 'void-' + named.event_id, 'sequence': 7,
                                         'atoms': [], 'exposure_unit_ids': [], 'supersedes_event_id': named.event_id})
        assert unit_streaks([*events, void]) == {unit: 2}


def test_neutral_outcomes_are_skipped_and_a_dont_know_resets():
    reducer, candidates = fixture(2)
    unit = candidates[0].unit_id
    events = events_of(reducer, candidates, [(0, True), (0, True)])
    neutral = events[2].model_copy(update={'atoms': [a.model_copy(update={'outcome': 'neutral', 'weight': 0.}) for a in events[2].atoms]})
    assert unit_streaks([*events[:2], neutral]) == {unit: 1}
    # The binary failure of v1 is an explicit don't know and ends the streak like any failure.
    failure = events_of(reducer, candidates, [(0, False)])
    assert failure[0].atoms[0].reason_code == 'explicit_dont_know'
    assert unit_streaks([*events[:4], *failure]) == {unit: 0}
