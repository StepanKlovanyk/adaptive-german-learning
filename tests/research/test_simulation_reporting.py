"""Saved-only reporting and pre-output pilot gates on authored numeric controls."""
from __future__ import annotations
import math

import polars as pl
import pytest

from delearn.learning.forecast import binary_events
from delearn.learning.probes import fixture
from delearn.learning.state import initial
from delearn.repro import digest, load_json, save_json, sha256
from delearn.simulation.artifacts import registration, require_registration, verify
from delearn.simulation.inference import secondary_probes, summarize
from delearn.simulation.plots import figures, sensitivity_figure
from delearn.simulation.workflow import registered


def authored_endpoints():
    return pl.DataFrame([dict(learner=i, policy=p, scenario='primary_nested_family', day=90,
        retained=float(10+i+delta), introduced=20, above_target=4, total_failures=3, backlog=2,
        total_used=500., total_unused=100., review_seconds=400., new_seconds=100., actions=15,
        time_violations=0, anti_loop_violations=0)
        for i in range(4) for p, delta in (('proposed', 2), ('leitner', 1), ('fixed', 0))])


def test_saved_reporting_family_and_figures(tmp_path):
    save_json(tmp_path/'resolved.json', dict(simulator_model_sha256='a'*64, scheduler_model_sha256='b'*64,
              model_relation='authored control', scheduler_calibration='identity'))
    result = summarize(tmp_path, authored_endpoints())
    assert len(result['policy_results']) == 3
    assert len(result['contrasts']) == 3
    assert [r['confirmatory_eligible'] for r in result['contrasts']] == [True, True, False]
    assert result['contrasts'][0]['mean_difference'] == 1.
    assert result['contrasts'][2]['adjusted_directional_improvement'] is None
    first = (tmp_path/'T14_e4_paired.csv').read_bytes()
    summarize(tmp_path, authored_endpoints())
    assert first == (tmp_path/'T14_e4_paired.csv').read_bytes()
    pl.DataFrame([dict(learner=i, policy=p, day=d, retained=float(i+d),
                      new_seconds=60., review_seconds=500., unused_seconds=40., budget_seconds=600.)
                  for i in range(4) for p in ('proposed', 'leitner', 'fixed') for d in (1, 2, 3)]).write_parquet(tmp_path/'trajectories.parquet')
    figures(tmp_path)
    assert (tmp_path/'figures/F11_e4_retained_over_time.svg').exists()
    assert len(load_json(tmp_path/'figures/F11_e4_retained_over_time.json')['series']) == 3
    child = tmp_path/'sensitivity-control'
    child.mkdir()
    save_json(child/'metrics.json', result)
    sensitivity_figure(tmp_path)
    assert (tmp_path/'F13_e4_sensitivity.svg').exists()


def test_secondary_probe_clocks_and_cumulative_ledgers(tmp_path):
    save_json(tmp_path/'resolved.json', dict(simulator_model_sha256='a'*64, scheduler_model_sha256='b'*64,
              model_relation='authored control', scheduler_calibration='identity'))
    summarize(tmp_path, authored_endpoints())
    daily = pl.DataFrame([dict(learner=i, policy=p, day=day, retained=float(i+day), introduced=20,
                              above_target=2, total_failures=day, backlog=1, total_review_seconds=float(4*day),
                              total_new_seconds=float(day), unused_seconds=1., action_count=1)
                         for i in range(4) for p in ('proposed', 'leitner', 'fixed') for day in range(1, 91)])
    daily.write_parquet(tmp_path/'trajectories.parquet')
    result = secondary_probes(tmp_path)
    assert len(result) == 6
    row = next(r for r in result if r['policy'] == 'proposed' and r['day'] == 30)
    assert row['retained_mean'] == 31.5
    assert row['total_used'] == 150.
    assert row['total_unused'] == row['actions'] == 30.
    assert load_json(tmp_path/'secondary_probes.json')['inference'] == 'exploratory'
    assert pl.read_csv(tmp_path/'T13_e4_primary.csv').height == 9


def test_registration_mismatch_blocks_scientific_dependencies(tmp_path):
    save_json(tmp_path/'preregistration.json', registration())
    require_registration(tmp_path)
    save_json(tmp_path/'preregistration.json', {**registration(), 'fit_seed': 0})
    with pytest.raises(ValueError, match='preregistration differs'):
        require_registration(tmp_path)


def test_artifact_verification_requires_exact_inventory(tmp_path):
    for name in ('preregistration.json', 'environment.json', 'source_inventory.json'):
        save_json(tmp_path/name, {})
    save_json(tmp_path/'manifest.json', {'status': 'completed'})
    save_json(tmp_path/'artifact_index.json', {'files': {
        p.name: {'sha256': sha256(p), 'bytes': p.stat().st_size} for p in tmp_path.iterdir()}})
    assert verify(tmp_path)['status'] == 'completed'
    save_json(tmp_path/'unindexed.json', {})
    with pytest.raises(ValueError, match='inventory'):
        verify(tmp_path)


def test_missing_pilot_blocks_before_main_outputs(tmp_path):
    destination = tmp_path/'main'
    destination.mkdir()
    with pytest.raises(FileNotFoundError):
        registered(destination, tmp_path/'fit', tmp_path/'catalog', tmp_path/'missing-pilot', sensitivity=False)
    assert not list(destination.iterdir())


def test_numeric_half_life_cache_matches_dense_feature_reference():
    reducer, items = fixture(8, shared_lemmas=True)
    checkpoint = initial(reducer.predictor)
    for i in range(16):
        checkpoint, _ = binary_events(reducer, checkpoint, items[i % 8], bool(i % 3), i*1000, f'cache-{i}')
        for item in items:
            features = reducer.predictor.features(checkpoint.model, item.unit_id)
            z = math.fsum(c*x for c, x in zip(reducer.predictor.coefficients, features, strict=True))
            expected = (2**min(math.log2(274), max(math.log2(15/1440), z)), digest(features))
            assert reducer.predictor.half_life(checkpoint.model, item.unit_id) == expected
            assert reducer.predictor.half_life(checkpoint.model, item.unit_id) == expected
    assert len(reducer.predictor._half_lives) <= 16384


def test_concurrent_bounded_snapshot_indexes():
    from concurrent.futures import ThreadPoolExecutor
    reducer, items = fixture(4)
    checkpoint = initial(reducer.predictor)
    states = []
    for i in range(24):
        checkpoint, _ = binary_events(reducer, checkpoint, items[i % 4], bool(i % 3), i*1000, f'indexed-{i}')
        states.append(checkpoint.model)
    queries = [(state, item.unit_id) for state in states for item in items]*3
    expected = [reducer.predictor.half_life(state, unit) for state, unit in queries]
    with ThreadPoolExecutor(max_workers=4) as pool:
        actual = list(pool.map(lambda pair: reducer.predictor.half_life(*pair), queries))
    assert actual == expected
    assert len(reducer.predictor._state_views) <= 8


def test_incremental_checkpoint_matches_fresh_strict_validation():
    from delearn.learning.state import Checkpoint
    reducer, items = fixture(4, shared_lemmas=True)
    checkpoint = initial(reducer.predictor)
    for i in range(50):
        before = checkpoint.model_dump_json()
        previous = checkpoint
        checkpoint, _ = binary_events(reducer, checkpoint, items[i % 4], bool(i % 3), i*1000, f'validated-{i}')
        assert previous.model_dump_json() == before
        assert Checkpoint.model_validate_json(checkpoint.model_dump_json()) == checkpoint
