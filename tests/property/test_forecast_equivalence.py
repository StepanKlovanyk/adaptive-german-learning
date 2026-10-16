"""Memoized pure-kernel forecasts equal authenticated ordinary event branches."""
import random

import pytest

from delearn.knowledge.pfa import DAY_MS
from delearn.learning.forecast import binary_events, branch_probability, expected_gain
from delearn.learning.predictor import Calibration, FrozenHLR
from delearn.learning.probes import fixture
from delearn.learning.state import Reducer, initial


@pytest.mark.parametrize('calibration', [Calibration(), Calibration(kind='power', parameter=1.7),
                                         Calibration(kind='logit_temperature', parameter=2.5)])
@pytest.mark.parametrize('shared', [False, True])
def test_forecast_matches_full_authenticated_branches(calibration, shared):
    reducer, items = fixture(6, shared_lemmas=shared)
    base = reducer.predictor
    predictor = FrozenHLR(base.names, base.coefficients, list(base.encodings.values()), model_sha256='1'*64, calibration=calibration)
    reducer = Reducer(predictor, list(reducer.keys.values()))
    checkpoint = initial(reducer.predictor)
    randomizer = random.Random(2718)
    for i in range(45):
        now = (i+1)*100_000
        item = items[randomizer.randrange(len(items))]
        if i % 3:
            item = item.model_copy(update={'format': 'multiple_choice', 'choice_count': 3, 'certified_distractors': True})
        before = checkpoint.model_dump_json()
        for offset, cost in ((0, 35.), (7100, 60.)):
            at = now+offset
            horizon = at+7*DAY_MS+600_000
            base = reducer.predictor.probability(checkpoint.model, item.unit_id, horizon)
            p = branch_probability(reducer, checkpoint, item, at)
            values = []
            for success in (False, True):
                branch, _ = binary_events(reducer, checkpoint, item, success, at+round(cost*1000),
                                          f'reference-{i}-{offset}-{success}')
                values.append(reducer.predictor.probability(branch.model, item.unit_id, horizon))
            expected = (1-p)*values[0]+p*values[1]-base
            assert expected_gain(reducer, checkpoint, item, at, cost, horizon) == expected
            assert expected_gain(reducer, checkpoint, item, at, cost, horizon) == expected
        assert checkpoint.model_dump_json() == before
        checkpoint, _ = binary_events(reducer, checkpoint, item, bool(i % 4), now+80_000, f'observed-{i}')
    assert len(reducer.forecast_half_lives) <= 8192


def test_cached_format_scope_is_bounded_and_returns_unshared_lists():
    from delearn.learning.policy import Scheduler
    reducer, items = fixture(6)
    scheduler = Scheduler(reducer, items)
    checkpoint = initial(reducer.predictor)
    for mask in range(1, 64):
        scope = {item.unit_id for i, item in enumerate(items) if mask & (1 << i)}
        chosen, reasons = scheduler._formats(checkpoint, None, DAY_MS, scope, 'type_form')
        expected = sorted((c.unit_id, c.target_skill) for c in items if c.unit_id in scope)
        assert [(c.unit_id, c.target_skill) for c in chosen] == expected
        expected_reasons = [f'{c.item_id}:outside_scope' for c in items if c.unit_id not in scope]
        assert reasons == expected_reasons
        chosen.clear()
        reasons.append('external-change')
        again, same_reasons = scheduler._formats(checkpoint, None, DAY_MS, scope, 'type_form')
        assert [(c.unit_id, c.target_skill) for c in again] == expected
        assert same_reasons == expected_reasons
        assert len(scheduler._format_cache) <= 32


def test_internal_scheduler_records_match_fresh_strict_validation():
    from delearn.learning.policy import FeasibleAction, Scheduler, Session, Selection
    reducer, items = fixture(12, shared_lemmas=True)
    checkpoint = initial(reducer.predictor)
    scheduler = Scheduler(reducer, items)
    for day in range(6):
        now = (day+1)*DAY_MS
        session = scheduler.start(checkpoint, session_id=f'validated-{day}', now_ms=now, budget_seconds=180.)
        for action_number in range(8):
            updated, feasible, _ = scheduler.feasible(session, checkpoint, now)
            assert Session.model_validate_json(updated.model_dump_json()) == updated
            for action in feasible:
                assert FeasibleAction.model_validate_json(action.model_dump_json()) == action
            selected = scheduler.choose(session, checkpoint, now)
            assert Selection.model_validate_json(selected.model_dump_json()) == selected
            if selected.action is None:
                break
            now += round(selected.action.cost_seconds*1000)
            checkpoint, _ = binary_events(reducer, checkpoint, selected.action.candidate, bool(action_number % 2), now,
                                           f'validated-{day}-{action_number}')
            session = scheduler.complete(selected.session, selected, ended_at_ms=now,
                                         actual_active_seconds=selected.action.cost_seconds, known_cost=True)
            assert Session.model_validate_json(session.model_dump_json()) == session
