"""Sign-bounded half-life regression: bounds from feature names, the bounded fit, and the property it buys."""
import random

import numpy as np
import polars as pl
import pytest
from scipy import sparse

from delearn.experiments.optimization import optimize
from delearn.knowledge.fitting import make_start_plan
from delearn.knowledge.history import sign_bounds
from delearn.knowledge.hlr import predict_z
from delearn.learning.forecast import outcome_branches
from delearn.learning.predictor import FrozenHLR
from delearn.learning.probes import fixture
from delearn.learning.state import Reducer, initial
from delearn.repro import config, digest

pytestmark = pytest.mark.unit

HEAD = ['bias', 'unit_success', 'unit_failure', 'lemma_success', 'lemma_failure']
MORPH = ['morph_history_success|person:p3', 'morph_history_failure|person:p3',
         'morph_history_success|number:sg', 'morph_history_failure|number:sg',
         'morph_history_success|tense:pri', 'morph_history_failure|tense:pri']
# Scheduler-split coefficients of the unconstrained history model: one more success shortens the half-life.
UNCONSTRAINED = (9.50, .3476, -.7573, -.8659, -.7597)
DAY = 86_400_000


def test_bounds_follow_the_feature_names():
    names = HEAD + MORPH + ['lexeme|de:x', 'lemma_indicator|a', 'morph_indicator|case:nom']
    bounds = sign_bounds(names)
    expected = {'bias': (-20, 20), 'unit_success': (0, 20), 'unit_failure': (-20, 0), 'lemma_success': (0, 20),
                'lemma_failure': (-20, 0), 'lexeme|de:x': (-20, 20), 'lemma_indicator|a': (-20, 20), 'morph_indicator|case:nom': (-20, 20)}
    for name, row in zip(names, bounds):
        if name.startswith('morph_history_success'):
            assert tuple(row) == (0, 20)
        elif name.startswith('morph_history_failure'):
            assert tuple(row) == (-20, 0)
        else:
            assert tuple(row) == expected[name], name


@pytest.mark.parametrize('unknown', ['unit_streak', 'lemma_age', 'morph_history_total|case:nom', 'morph_history'])
def test_a_history_name_without_a_sign_rule_is_rejected(unknown):
    with pytest.raises(ValueError, match='no sign rule'):
        sign_bounds(HEAD + [unknown])


def synthetic():
    """Soft targets from a hidden half-life that falls with the lemma success count, so the free fit gets a negative success weight."""
    rng = np.random.Generator(np.random.PCG64(2718))
    n = 3000
    unit_success, unit_failure = np.sqrt(1 + rng.integers(0, 9, n)), np.sqrt(1 + rng.integers(0, 5, n))
    lemma_success, lemma_failure = np.sqrt(1 + rng.integers(0, 17, n)), np.sqrt(1 + rng.integers(0, 9, n))
    dense = np.column_stack([np.ones(n), unit_success, unit_failure, lemma_success, lemma_failure])
    lag = rng.uniform(.5, 20., n)
    y = predict_z(dense @ np.array([3., .2, -.3, -.5, -.2]), lag)[0]
    weight = np.full(n, 1 / n)
    return sparse.csr_matrix(dense), pl.DataFrame({'delta_days': lag, 'y': y, 'weight': weight}), lag, y, weight


def test_the_bounded_fit_respects_the_sign_where_the_free_fit_does_not():
    x, rows, lag, y, weight = synthetic()
    settings = config()['fit']
    plan = make_start_plan(lag, y, weight, 'log_loss', settings)
    free, free_status = optimize(x, rows, 1e-6, 'log_loss', settings, start_plan=plan)
    bounded, status = optimize(x, rows, 1e-6, 'log_loss', settings, start_plan=plan, bounds=sign_bounds(HEAD))
    assert free[3] < -.2 and free_status['accepted']
    assert status['accepted'] and bounded[3] == 0.
    assert bounded[1] >= 0 and bounded[2] <= 0 and bounded[4] <= 0
    assert status['objective'] >= free_status['objective'] - 1e-9
    assert status['coefficient_bounds'] == free_status['coefficient_bounds'] == [-20, 20]


def test_no_bounds_leave_the_status_unchanged():
    x, rows, lag, y, weight = synthetic()
    settings = config()['fit']
    plan = make_start_plan(lag, y, weight, 'log_loss', settings)
    default = optimize(x, rows, 1e-4, 'log_loss', settings, start_plan=plan)
    box = optimize(x, rows, 1e-4, 'log_loss', settings, start_plan=plan, bounds=np.tile([-20., 20.], (5, 1)))
    assert np.array_equal(default[0], box[0]) and default[1] == box[1]


def test_bounds_must_fit_the_problem_and_the_start():
    x, rows, lag, y, weight = synthetic()
    settings = config()['fit']
    plan = make_start_plan(lag, y, weight, 'log_loss', settings)
    with pytest.raises(ValueError, match='bounds'):
        optimize(x, rows, 1e-6, 'log_loss', settings, start_plan=plan, bounds=sign_bounds(HEAD[:4]))
    excluded = sign_bounds(HEAD)
    excluded[1] = (1., 20.)
    with pytest.raises(ValueError, match='bounds'):
        optimize(x, rows, 1e-6, 'log_loss', settings, start_plan=plan, bounds=excluded)


def half_lives(reducer, state):
    return {u: reducer.predictor.half_life(state.model, u)[0] for u in reducer.predictor.encodings}


def reducer_with(coefficients):
    base, candidates = fixture(6, shared_lemmas=True, stacked=True)
    predictor = FrozenHLR(tuple(HEAD + MORPH), tuple(coefficients), list(base.predictor.encodings.values()),
                          model_sha256=digest(['monotone property control', list(coefficients)]))
    return Reducer(predictor, list(base.keys.values()), list(base.tasks.values())), candidates


def random_coefficients(rng):
    bounds = sign_bounds(HEAD + MORPH)
    values = [rng.uniform(max(lo, -2.), min(hi, 2.)) for lo, hi in bounds]
    values[0] = rng.uniform(-1., 3.)
    return values


def history(reducer, candidates, rng):
    state = initial(reducer.predictor)
    for step in range(rng.randint(0, 14)):
        item = rng.choice(candidates)
        branches = outcome_branches(reducer, state, item, step * 1000, step * 1000 + 500, f'history-{step}')
        for event in rng.choice(branches).events:
            state = reducer.advance(state, event)
    return state


def test_a_success_never_shortens_and_a_failure_never_lengthens_the_half_life():
    rng = random.Random(31415)
    checked = 0
    for case in range(80):
        reducer, candidates = reducer_with(random_coefficients(rng))
        state = history(reducer, candidates, rng)
        before = half_lives(reducer, state)
        for item in rng.sample(candidates, 6):
            branches = outcome_branches(reducer, state, item, 20_000, 20_500, f'probe-{case}-{item.identity}')
            for branch, direction in ((branches[0], -1), (branches[-1], 1)):  # every slot wrong, every slot right
                after = state
                for event in branch.events:
                    after = reducer.advance(after, event)
                for unit, h in half_lives(reducer, after).items():
                    assert direction * (h - before[unit]) >= -1e-12 * before[unit], (unit, direction)
                    checked += 1
    assert checked > 5000


def test_the_unconstrained_coefficients_break_the_property():
    reducer, candidates = reducer_with([*UNCONSTRAINED, *[0.] * len(MORPH)])
    state = initial(reducer.predictor)
    item = next(c for c in candidates if c.attached is None)
    before = reducer.predictor.half_life(state.model, item.unit_id)[0]
    success = outcome_branches(reducer, state, item, 0, 500, 'break')[1]
    for event in success.events:
        state = reducer.advance(state, event)
    assert reducer.predictor.half_life(state.model, item.unit_id)[0] < before
