"""Scheduling intervention contracts, paired inference and hidden-state controls."""
from __future__ import annotations

from dataclasses import asdict
import inspect
import math

import numpy as np
import pytest

from delearn.learning.forecast import binary_events, expected_gain
from delearn.learning.probes import fixture
from delearn.learning.state import initial
from delearn.repro import canonical
from delearn.simulation.artifacts import development_scenario, registration
from delearn.simulation.catalog import DAY_MS, ORIGIN_MS
from delearn.simulation.fitting import partition
from delearn.simulation.inference import paired, power_report, resamples, select_interval
from delearn.simulation.learner import Learner
from delearn.simulation.policies import Baseline, ObservationPredictor
from delearn.simulation.randomness import duration, normal, uniform
from delearn.simulation.runner import simulate_policy, write_gzip


def small(policy='proposed', days=3, budget=120, cold=False):
    reducer, candidates = fixture(4, shared_lemmas=True)
    units = list(reducer.predictor.encodings)
    warm = [] if cold else [dict(unit_id=units[0], end_ms=ORIGIN_MS-DAY_MS, success=False),
                            dict(unit_id=units[0], end_ms=ORIGIN_MS-DAY_MS+1000, success=True)]
    scenario = {**registration()['scenarios'][0], 'budget': budget}
    return simulate_policy(records=[], encodings=list(reducer.predictor.encodings.values()), keys=list(reducer.keys.values()),
            candidates=candidates, predictor=reducer.predictor, coefficients=(-1., 1.3, -.25), order=units, warm=warm,
            learner_id=0, scenario=scenario, policy=policy, interval=3., days=days)


def test_disjoint_fit_users():
    users = [f'user-{i}' for i in range(100)]
    result = partition(users)
    simulator = set(sum(result['simulator'], []))
    scheduler = set(sum(result['scheduler'], []))
    assert not simulator & scheduler
    assert simulator | scheduler == set(users)
    for train, validation in result.values():
        assert len(train) == 40 and len(validation) == 10
        assert not set(train) & set(validation)
    assert result == partition(list(reversed(users)))


def test_simulator_truth_inaccessible():
    from delearn.simulation import policies
    from delearn.learning import policy
    for module in (policies, policy):
        source = inspect.getsource(module)
        assert 'simulation.learner' not in source
        assert 'true_probability' not in source
        assert 'Learner(' not in source
    assert list(inspect.signature(Baseline.choose).parameters) == ['self', 'session', 'checkpoint', 'now_ms', 'known_costs']


def test_prescribed_seed_namespaces():
    import hashlib
    protocol = registration()
    assert protocol['fit_seed'] == 1729
    assert protocol['bootstrap_seed'] == 860281
    assert protocol['scenarios'][0]['seed'] == protocol['scheduler_seed_namespace'] == 20261016
    labels = [('catalog', protocol['catalog_seed']), ('pilot', protocol['pilot_seed'])]
    labels.extend((s['name'], s['seed']) for s in protocol['scenarios'][1:])
    for label, seed in labels:
        assert seed == int.from_bytes(hashlib.sha256(f'20261016:{label}'.encode()).digest()[:4], 'big')


def test_engineering_panel_does_not_open_registered_encounters():
    protocol = registration()
    reserved = {s['seed'] for s in protocol['scenarios']} | {protocol['pilot_seed']}
    for original in protocol['scenarios']:
        scenario = development_scenario(original['name'])
        assert scenario == development_scenario(original['name'])
        assert scenario['name'].startswith('engineering_')
        assert scenario['seed'] not in reserved
    assert protocol == registration()


def test_empty_policy_panel_rejected_before_opening_inputs(tmp_path):
    from delearn.simulation.runner import run_panel
    with pytest.raises(ValueError, match='Invalid learner panel'):
        run_panel(tmp_path, tmp_path/'missing-fit', tmp_path/'missing-catalog', registration()['scenarios'][0],
                  [0], interval=1., policies=[])


def test_crn_key_stability():
    a = uniform(3, 2, 'unit', 1, 'response')
    _ = uniform(3, 2, 'other', 50, 'duration')
    assert a == uniform(3, 2, 'unit', 1, 'response')
    assert a != uniform(3, 2, 'unit', 2, 'response')
    assert a != uniform(3, 2, 'unit', 1, 'duration')


def test_uniform_rounding_keeps_open_interval(monkeypatch):
    import hashlib
    class MaximumDigest:
        def digest(self):
            return b'\xff'*32
    monkeypatch.setattr(hashlib, 'sha256', lambda _: MaximumDigest())
    assert 0 < uniform(1, 0, 'unit', 1, 'response') < 1


def test_cost_draw_not_retried_until_fit():
    draw = duration(5, 1, 'unit', 4, True, True)
    assert draw == duration(5, 1, 'unit', 4, True, True)
    assert 5 <= draw <= 180
    assert duration(5, 1, 'unit', 4, True, False) == 35
    assert duration(5, 1, 'unit', 4, False, False) == 60


def test_lognormal_multiplier_moments():
    factors = np.array([math.exp(.3*normal(5, i, 'learner', 0, 'half_life_multiplier')) for i in range(20000)])
    assert abs(np.mean(factors)-math.exp(.045)) < .012
    assert abs(np.median(factors)-1) < .01


def test_multiplier_before_clip_and_not_compounded_and_initial_state():
    h = Learner(['unit'], (20., 0., 0.), multiplier=.001)
    assert h.units['unit'].half_life == pytest.approx(274.)  # multiplier before clip still exceeds upper bound
    h = Learner(['unit'], (2., 0., 0.), multiplier=2.)
    assert h.units['unit'].half_life == pytest.approx(8.)
    for i in range(10):
        h.observe('unit', False, i)
        assert h.units['unit'].half_life == pytest.approx(8.)


def test_power_curve_half_life_identity_and_read_only_probe():
    learner = Learner(['unit'], (1., 0., 0.), curve='power')
    learner.observe('unit', False, 0)
    before = canonical(asdict(learner.units['unit']))
    assert learner.probability('unit', 2*DAY_MS) == pytest.approx(.5)
    assert learner.probability('unit', 0) == 1.
    learner.probe(90*DAY_MS)
    assert before == canonical(asdict(learner.units['unit']))


def test_warmup_replay_boxes():
    reducer, items = fixture(1)
    obs = ObservationPredictor(reducer.predictor, 'leitner', 3.)
    unit = items[0].unit_id
    obs.observe(unit, False, 1000)
    assert obs.boxes[unit] == 0 and obs.next_due[unit] == 1000+DAY_MS
    obs.observe(unit, True, 2000)
    assert obs.boxes[unit] == 1 and obs.next_due[unit] == 2000+2*DAY_MS
    obs.observe(unit, True, 3000)
    assert obs.boxes[unit] == 2
    obs.observe(unit, False, 4000)
    assert obs.boxes[unit] == 0


def test_fixed_interval_pilot_ties():
    assert select_interval({1.: 5., 3.: 5., 7.: 4., 14.: 3.}) == 1.
    with pytest.raises(ValueError):
        select_interval({1.: 5.})


def test_baseline_no_due_action():
    daily, actions, probes, endpoint, _ = small(policy='fixed', days=1, budget=35.)
    assert not actions and daily[0]['unused_seconds'] == 35


def test_common_catalog_new_order():
    _, actions, _, _, _ = small(policy='fixed', days=1, budget=120., cold=True)
    reducer, candidates = fixture(4, shared_lemmas=True)
    assert [a['unit_id'] for a in actions] == list(reducer.predictor.encodings)[:2]


def test_endpoint_order_and_zero_budget():
    daily, actions, probes, endpoint, _ = small(days=3, budget=0.)
    assert not actions and len(daily) == 3 and [p['day'] for p in probes] == [0, 1, 2, 3]
    assert endpoint['day'] == 3 and endpoint['introduced'] == 1
    assert endpoint['retained'] == daily[-1]['retained']


def test_identical_policy_trajectory_equality():
    a, b = small(), small()
    for i in (0, 1, 2, 4):
        left = a[i].model_dump(mode='json') if i == 4 else a[i]
        right = b[i].model_dump(mode='json') if i == 4 else b[i]
        assert canonical(left) == canonical(right)


def test_forecast_context_matches_full_reducer_and_no_fabricated_skill_failure():
    reducer, items = fixture(6, shared_lemmas=True)
    checkpoint = initial(reducer.predictor)
    for i in range(8):
        checkpoint, _ = binary_events(reducer, checkpoint, items[i % 6], bool(i % 2), 1000*i, f'warm-{i}')
    before = checkpoint.model_dump_json()
    now, end, horizon = DAY_MS, DAY_MS+35000, 8*DAY_MS
    item = items[0]
    probability = reducer.predictor.probability(checkpoint.model, item.unit_id, now)
    values = []
    for success in (False, True):
        branch, events = binary_events(reducer, checkpoint, item, success, end, 'direct-control-'+str(success))
        if not success:
            assert all(a.skill is None for a in events[0].event.atoms)
        values.append(reducer.predictor.probability(branch.model, item.unit_id, horizon))
    base = reducer.predictor.probability(checkpoint.model, item.unit_id, horizon)
    reference = (1-probability)*values[0]+probability*values[1]-base
    assert expected_gain(reducer, checkpoint, item, now, 35., horizon) == pytest.approx(reference, abs=1e-15)
    assert checkpoint.model_dump_json() == before


def test_policy_due_sets_induce_different_new_dose():
    due = small(policy='leitner', days=4, budget=35.)[0]
    fixed = small(policy='fixed', days=4, budget=35.)[0]
    assert [d['new_cap_seconds'] for d in due] != [d['new_cap_seconds'] for d in fixed]


def test_power_report_requires_paired_variance():
    with pytest.raises(ValueError):
        power_report([1.], [1.], [1.])
    report = power_report([1., 2., 4.], [1., 2., 4.], [0., 0., 1.])
    assert report['contrasts']['proposed-minus-leitner']['approximate_directional_power_one_item'] is None
    assert report['before_main_output_access']


def test_identical_policy_null_and_covariance_and_family_quantiles():
    values = np.array([1., 2., 4., 9.])
    report, draws = paired(values, values, resamples(4))
    assert np.all(draws == 0)
    assert report['mean_difference'] == report['ci95_low'] == report['ci95_high'] == 0
    assert report['outcome_correlation'] == 1.
    assert report['outcome_covariance'] > 0
    assert not report['adjusted_directional_improvement']
    report, draws = paired(values, np.zeros(4), resamples(4))
    assert report['family_ci97_5_low'] == np.quantile(draws, .0125)
    assert report['family_ci97_5_high'] == np.quantile(draws, .9875)


def test_registered_contrast_family_complete_and_all_scenarios_reported():
    r = registration()
    assert r['confirmatory_contrasts'] == [['proposed', 'leitner'], ['proposed', 'fixed']]
    assert r['family_quantiles'] == [.0125, .9875]
    assert {s['name'] for s in r['scenarios']} == {'primary_nested_family', 'budget_300', 'budget_1200', 'all_cold',
        'power_curve', 'half_life_multiplier', 'variable_duration', 'missed_practice'}
    assert r['scenarios'][-1]['missed_days'] == list(range(31, 38))


def test_deterministic_gzip(tmp_path):
    write_gzip(tmp_path/'a.gz', {'b': [1, 2]})
    write_gzip(tmp_path/'b.gz', {'b': [1, 2]})
    assert (tmp_path/'a.gz').read_bytes() == (tmp_path/'b.gz').read_bytes()
