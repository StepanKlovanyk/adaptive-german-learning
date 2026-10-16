"""Pure replay, credit and clock controls on authored mathematical fixtures."""
import math

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from delearn.domain.contracts import EvidenceAtom, LearningEvent
from delearn.domain.replay import event_hash
from delearn.knowledge.pfa import BETA, DAY_MS, masses, observation_loss, priors, propensity, update
from delearn.learning.forecast import binary_events, expected_gain, sealed_event
from delearn.learning.predictor import Calibration, FrozenHLR, UnitEncoding
from delearn.learning.probes import fixture, replay_check
from delearn.learning.state import EffectiveEvent, initial, projections, snapshot
from delearn.repro import digest

pytestmark = pytest.mark.property


def replace_event(envelope, **changes):
    event = LearningEvent(**{**envelope.event.model_dump(), **changes, 'event_sha256': '0' * 64})
    return EffectiveEvent(event=LearningEvent(**{**event.model_dump(), 'event_sha256': event_hash(event)}),
                          effective_at_ms=envelope.effective_at_ms)


def test_predictor_and_checkpoint_reject_mismatched_artifacts_and_clocks():
    reducer, items = fixture(2)
    state, _ = binary_events(reducer, initial(reducer.predictor), items[0], True, 1000, 'clock')
    with pytest.raises(ValueError, match='future exposure'):
        type(state)(**{**state.model_dump(), 'effective_at_ms': 999})
    with pytest.raises(ValueError, match='outside'):
        reducer.predictor.probability(state.model, 'unknown-unit', 1000)
    other = state.model.model_copy(update={'model_artifact_sha256': digest('different')})
    with pytest.raises(ValueError, match='another predictor'):
        reducer.predictor.probability(other, items[0].unit_id, 1000)
    with pytest.raises(ValueError, match='another predictor'):
        snapshot(state.model_copy(update={'model': other}), reducer.predictor, items[0].unit_id, 1000)


def test_replay_online_agree_tightly():
    result = replay_check(200, 2718)
    assert result['maximum_absolute_difference'] <= 1e-10
    assert result['byte_identical'] and result['duplicate_delivery_idempotent']


@pytest.mark.parametrize('success', [False, True])
@pytest.mark.parametrize('format,choices,weight', [('type_form', 0, 1.), ('multiple_choice', 2, .5), ('multiple_choice', 4, .75)])
def test_feature_projection_dedup_feedback_and_incidental_neutral(success, format, choices, weight):
    reducer, items = fixture(2)
    item = items[0].model_copy(update={'format': format, 'choice_count': choices, 'certified_distractors': choices > 0})
    state = initial(reducer.predictor)
    result, pair = binary_events(reducer, state, item, success, 1000, 'answer')
    projected = projections(pair[0].event, reducer.keys[(item.item_id, 1)])
    unit = next(u for u in result.model.units if u.unit_id == item.unit_id)
    assert unit.weighted_successes == (weight if success else 0.)
    assert unit.weighted_failures == (0. if success else 1.)
    assert result.model.pending_feedback_answer_ids == []
    skill = next(s for s in result.model.skills if s.skill == item.target_skill)
    assert skill.success_mass == (weight if success else 0.)
    assert skill.failure_mass == 0.
    assert len([p for p in projected if p.namespace == 'unit']) == 1
    assert len([p for p in projected if p.namespace == 'skill']) == int(success)
    assert len([p for p in projected if p.namespace == 'lemma']) == 1
    assert len([p for p in projected if p.namespace == 'morph']) == (3 if success else 0)
    assert all(s.success_mass == s.failure_mass == 0 for s in result.model.skills if s.skill != item.target_skill)
    assert reducer.advance(result, pair[-1]) == result
    after_score = reducer.advance(state, pair[0])
    assert after_score.model.aggregate_history == result.model.aggregate_history
    assert after_score.model.skills == result.model.skills
    assert reducer.replay(pair) == result
    assert pair[0] == EffectiveEvent.model_validate_json(pair[0].model_dump_json())


def test_failure_waits_for_feedback_and_sibling_clock_does_not_move():
    reducer, items = fixture(3, shared_lemmas=True)
    state, _ = binary_events(reducer, initial(reducer.predictor), items[1], True, 1000, 'sibling')
    sibling = next(u for u in state.model.units if u.unit_id == items[1].unit_id)
    result, pair = binary_events(reducer, state, items[0], False, 2000, 'target')
    middle = reducer.advance(state, pair[0])
    target = next(u for u in middle.model.units if u.unit_id == items[0].unit_id)
    assert target.last_exposure_at_ms is None and not target.introduced
    assert middle.model.pending_feedback_answer_ids == ['target']
    sibling_after = next(u for u in result.model.units if u.unit_id == items[1].unit_id)
    assert sibling_after.last_exposure_at_ms == sibling.last_exposure_at_ms
    assert sibling_after.feature_vector_sha256 != sibling.feature_vector_sha256
    assert reducer.predictor.half_life(result.model, sibling.unit_id)[0] != sibling.half_life_days
    assert sibling_after.feature_vector_sha256 == '0' * 64


def test_prediction_cursor_same_time_is_frozen_and_queries_are_read_only():
    reducer, items = fixture(2)
    state = initial(reducer.predictor)
    before = state.model_dump_json()
    first = snapshot(state, reducer.predictor, items[0].unit_id, 1000)
    assert state.model_dump_json() == before
    state, _ = binary_events(reducer, state, items[0], True, 1000, 'same-time')
    second = snapshot(state, reducer.predictor, items[0].unit_id, 1000)
    assert first.prediction_last_event_sequence == 0 and first.recall_probability == 0.
    assert second.prediction_last_event_sequence == 2 and second.recall_probability == 1.
    assert first.prediction_event_prefix_sha256 != second.prediction_event_prefix_sha256
    assert first.prediction_at_ms == second.prediction_at_ms
    with pytest.raises(ValueError, match='predates'):
        snapshot(state, reducer.predictor, items[0].unit_id, 999)
    with pytest.raises(ValueError, match='future exposure'):
        reducer.predictor.probability(state.model, items[0].unit_id, 999)


def test_two_open_predictions_do_not_acquire_later_submissions():
    reducer, items = fixture(2)
    state = initial(reducer.predictor)
    opened_first = snapshot(state, reducer.predictor, items[0].unit_id, 1000)
    opened_second = snapshot(state, reducer.predictor, items[1].unit_id, 2000)
    state, _ = binary_events(reducer, state, items[1], True, 3000, 'second-submitted-first')
    state, _ = binary_events(reducer, state, items[0], True, 4000, 'first-submitted-second')
    assert opened_first.prediction_last_event_sequence == opened_second.prediction_last_event_sequence == 0
    assert state.model.last_event_sequence == 4


def test_effective_time_is_separate_and_backdating_requires_replay():
    reducer, items = fixture(2)
    state, events = binary_events(reducer, initial(reducer.predictor), items[0], True, 1000, 'earlier')
    _, later = binary_events(reducer, state, items[1], True, 2000, 'later')
    backdated = replace_event(later[0], occurred_at_ms=500)
    backdated = EffectiveEvent(event=backdated.event, effective_at_ms=2000)
    result = reducer.advance(state, backdated)
    assert next(u for u in result.model.units if u.unit_id == items[1].unit_id).last_exposure_at_ms == 2000
    with pytest.raises(ValueError, match='Out-of-order'):
        reducer.advance(state, EffectiveEvent(event=backdated.event, effective_at_ms=500))
    assert reducer.replay([*events, backdated]) == result


def test_duplicate_outcomes_and_acknowledgements_rejected():
    reducer, items = fixture(2)
    state, events = binary_events(reducer, initial(reducer.predictor), items[0], True, 1000, 'unique')
    duplicate_answer = replace_event(events[0], event_id='different', sequence=3,
                                    previous_event_sha256=state.model.event_prefix_sha256)
    with pytest.raises(ValueError, match='already been scored'):
        reducer.advance(state, duplicate_answer)
    duplicate_ack = replace_event(events[1], event_id='different-ack', sequence=3,
                                 previous_event_sha256=state.model.event_prefix_sha256)
    with pytest.raises(ValueError, match='unacknowledged'):
        reducer.advance(state, duplicate_ack)
    changed = replace_event(events[1], recorded_at_ms=1001)
    with pytest.raises(ValueError, match='Conflicting duplicate'):
        reducer.advance(state, changed)


def test_projection_conflicting_weight_rejected_transactionally():
    reducer, items = fixture(2)
    state = initial(reducer.predictor)
    _, events = binary_events(reducer, state, items[0], True, 1000, 'conflict')
    atoms = events[0].event.atoms.copy()
    atoms[-1] = EvidenceAtom(**{**atoms[-1].model_dump(), 'weight': .5})
    event = replace_event(events[0], atoms=atoms)
    before = state.model_dump_json()
    with pytest.raises(ValueError, match='Conflicting outcome or weight'):
        reducer.advance(state, event)
    assert state.model_dump_json() == before


def test_certain_failure_credits_only_named_expected_tag():
    reducer, items = fixture(2)
    state = initial(reducer.predictor)
    _, pair = binary_events(reducer, state, items[0], True, 1000, 'wrong-person')
    unit, skill = pair[0].event.atoms[:2]
    skill = EvidenceAtom(**{**skill.model_dump(), 'assessed_feature_names': ['person'], 'outcome': 'failure'})
    event = replace_event(pair[0], atoms=[EvidenceAtom(**{**unit.model_dump(), 'outcome': 'failure'}), skill], exposure_unit_ids=[])
    result = reducer.advance(state, event)
    assert [(h.key, h.failures) for h in result.model.aggregate_history if h.namespace == 'morph'] == [('person:3', 1.)]
    assert next(s for s in result.model.skills if s.skill == items[0].target_skill).failure_mass == 1.


def test_unknown_is_neutral_not_explicit_failure():
    reducer, items = fixture(2)
    state = initial(reducer.predictor)
    failed, pair = binary_events(reducer, state, items[0], False, 1000, 'unknown')
    unit = pair[0].event.atoms[0]
    event = replace_event(pair[0], atoms=[EvidenceAtom(**{**unit.model_dump(), 'outcome': 'neutral', 'weight': 0., 'reason_code': 'unknown'})])
    neutral = reducer.advance(state, event)
    assert neutral.model.aggregate_history == []
    assert all(u.weighted_failures == 0 for u in neutral.model.units)
    assert failed.model.aggregate_history != neutral.model.aggregate_history


def test_voiding_rebuilds_counts_skills_and_exposures():
    reducer, items = fixture(2)
    state, events = binary_events(reducer, initial(reducer.predictor), items[0], True, 1000, 'void-me')
    void = replace_event(events[-1], event_id='void', sequence=3, kind='evidence_voided',
                         exposure_unit_ids=[], supersedes_event_id=events[0].event.event_id,
                         previous_event_sha256=state.model.event_prefix_sha256)
    with pytest.raises(ValueError, match='complete replay'):
        reducer.advance(state, void)
    rebuilt = reducer.replay([*events, void])
    assert rebuilt.model.aggregate_history == []
    assert all(not u.introduced and u.weighted_successes == 0 for u in rebuilt.model.units)
    assert rebuilt.model.last_event_sequence == 3
    assert rebuilt.voided_event_ids == [events[0].event.event_id]


def test_exact_exponential_skill_decay_and_no_query_clock_advance():
    skill = priors()[0]
    observed = update(skill, 0, 'failure', 1.)
    before = observed.model_dump_json()
    assert masses(observed, 30 * DAY_MS) == pytest.approx((0., .5))
    assert propensity(observed, 30 * DAY_MS) > propensity(observed, 0)
    assert observed.model_dump_json() == before
    assert propensity(skill, 0) == pytest.approx(.6)
    with pytest.raises(ValueError):
        masses(update(skill, 1000, 'success', 1.), 999)


@pytest.mark.parametrize('choices', [2, 4])
def test_mc_current_observations_keep_unit_fitting_weight(choices):
    # .6 successes: success-dependent history credit must NOT reweight the loss.
    labels = np.array([1.] * 6 + [0.] * 4)
    histories = np.zeros((10, 2))
    fitted = minimize_scalar(lambda b: observation_loss(np.array([b, 0., 0.]), histories, labels)[0],
                             bounds=(-5, 5), method='bounded')
    assert 1 / (1 + math.exp(-fitted.x)) == pytest.approx(.6, abs=1e-6)
    assert 1 - 1 / choices < 1
    assert observation_loss(np.array([BETA, 0., 0.]), histories, labels)[1][0] == pytest.approx(0., abs=1e-12)


@pytest.mark.parametrize('calibration', [Calibration(), Calibration(kind='power', parameter=2.),
                                          Calibration(kind='logit_temperature', parameter=1.5)])
def test_due_formula_and_optional_monotone_map(calibration):
    reducer, items = fixture(2)
    source = reducer.predictor
    predictor = FrozenHLR(source.names, source.coefficients, list(source.encodings.values()),
                          model_sha256=digest('calibration control'), calibration=calibration)
    reducer = type(reducer)(predictor, list(reducer.keys.values()))
    state, _ = binary_events(reducer, initial(predictor), items[0], True, 1000, 'due')
    unit = items[0].unit_id
    h, _ = predictor.half_life(state.model, unit)
    due = predictor.due_at_ms(state.model, unit)
    assert due == 1000 - h * math.log2(calibration.inverse(.9)) * DAY_MS
    assert predictor.probability(state.model, unit, round(due)) == pytest.approx(.9, abs=1e-8)
    assert [calibration.apply(p) for p in (0., .1, .5, .9, 1.)] == sorted(calibration.apply(p) for p in (0., .1, .5, .9, 1.))


def test_frozen_sparse_features_explicit_mapping_and_oov():
    reducer, items = fixture(2)
    encoding = reducer.predictor.encodings[items[0].unit_id]
    encoding = UnitEncoding(**{**encoding.model_dump(), 'tags': {'person:3': 'person:p3'}, 'lexeme_key': 'de:unseen'})
    predictor = FrozenHLR(('bias', 'unit_success', 'unit_failure', 'morph_history_success|person:p3',
                           'morph_history_success|case:dat', 'lexeme|de:known'), (0., 1., 0., 1., 5., 10.),
                          [encoding], model_sha256=digest('oov-control'))
    state = initial(predictor)
    assert predictor.features(state.model, items[0].unit_id) == (1., 1., 1., 1., 0., 0.)


def test_expected_gain_enumerates_branches_not_mean_counts():
    reducer, items = fixture(2)
    state, _ = binary_events(reducer, initial(reducer.predictor), items[0], True, 1000, 'warm')
    now, horizon = DAY_MS, 8 * DAY_MS
    before = state.model_dump_json()
    p = reducer.predictor.probability(state.model, items[0].unit_id, now)
    values = []
    for success in (False, True):
        branch, _ = binary_events(reducer, state, items[0], success, now + 35_000, f'branch-{success}')
        values.append(reducer.predictor.probability(branch.model, items[0].unit_id, horizon))
    expected = (1 - p) * values[0] + p * values[1] - reducer.predictor.probability(state.model, items[0].unit_id, horizon)
    assert expected_gain(reducer, state, items[0], now, 35., horizon) == pytest.approx(expected, abs=1e-15)
    assert state.model_dump_json() == before
