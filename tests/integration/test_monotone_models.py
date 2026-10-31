"""The sign-bounded model on the simulation and application paths: loading, setup and the unchanged defaults."""
from pathlib import Path

import numpy as np
import pytest

from delearn.api.models import PredictorConfig
from delearn.app_setup.model import DEFAULT_TEMPERATURE, setup_model
from delearn.experiments.controls import synthetic_recovery
from delearn.learning.predictor import FrozenHLR
from delearn.learning.probes import fixture
from delearn.repro import config, load_json, save_json, sha256
from delearn.simulation.catalog import load_predictor
from tests.e2e.support import bundle
from tests.unit.test_learning_predictor import artifact

pytestmark = pytest.mark.integration
TEMPERATURE = 1.7


@pytest.fixture(scope='module')
def fitted():
    return synthetic_recovery(config()['fit'])


def simulation_fit(tmp_path, fitted, *, role='scheduler', family='hlr_history_monotone', coefficients=None):
    directory = tmp_path / 'fit' / role
    directory.mkdir(parents=True)
    values = np.array(fitted['fitted_coefficients'] if coefficients is None else coefficients, dtype=np.float64)
    np.save(directory / 'coefficients.npy', values, allow_pickle=False)
    save_json(directory / 'model.json', {
        'schema': 'simulation-hlr-v1', 'family': family, 'role': role, 'feature_names': ['bias', 'unit_success', 'unit_failure'],
        'coefficients_sha256': sha256(directory / 'coefficients.npy'), 'optimizer': fitted['optimizer'], 'selected_on_validation': True})
    return tmp_path / 'fit'


def encodings():
    return list(fixture(2)[0].predictor.encodings.values())


def test_load_predictor_accepts_the_monotone_scheduler(tmp_path, fitted):
    predictor = load_predictor(simulation_fit(tmp_path, fitted), 'scheduler', encodings(), monotone=True)
    assert predictor.coefficients == tuple(fitted['fitted_coefficients'])


def test_the_default_path_refuses_the_monotone_scheduler(tmp_path, fitted):
    with pytest.raises(ValueError, match='role and fitted feature family differ'):
        load_predictor(simulation_fit(tmp_path, fitted), 'scheduler', encodings())


@pytest.mark.parametrize('role,family', [('simulator', 'hlr_history_monotone'), ('scheduler', 'hlr_counts'), ('scheduler', 'hlr_lex')])
def test_load_predictor_rejects_a_family_that_does_not_fit_the_role(tmp_path, fitted, role, family):
    with pytest.raises(ValueError, match='role and fitted feature family differ'):
        load_predictor(simulation_fit(tmp_path, fitted, role=role, family=family), role, encodings())


@pytest.mark.parametrize('coefficients', [[4.5, -.1, -.2], [4.5, .3, .1]])
def test_load_predictor_rejects_monotone_coefficients_with_a_wrong_sign(tmp_path, fitted, coefficients):
    with pytest.raises(ValueError, match='sign bounds'):
        load_predictor(simulation_fit(tmp_path, fitted, coefficients=coefficients), 'scheduler', encodings(), monotone=True)
    # The unconstrained family keeps accepting what it was fitted to.
    load_predictor(simulation_fit(tmp_path / 'free', fitted, family='hlr_history', coefficients=coefficients), 'scheduler', encodings())


@pytest.fixture
def monotone_inputs(tmp_path, fitted):
    directory = artifact(tmp_path, fitted)
    raw = load_json(directory / 'model.json')
    raw['model_id'] = 'hlr_history_monotone'
    save_json(directory / 'model.json', raw)
    bank = tmp_path / 'bank.json'
    bank.write_text(bundle()[0].model_dump_json(), encoding='utf-8')
    temperature = tmp_path / 'temperature.json'
    save_json(temperature, {'fits': [{'model': 'hlr_history_monotone', 'method': 'temperature', 'temperature': TEMPERATURE,
                                      'parameter': 1 / TEMPERATURE, 'optimizer_success': True, 'training_users': 40,
                                      'training_rows': 900, 'model_sha256': sha256(directory / 'model.json')}]})
    return directory, temperature, bank


def test_setup_installs_the_monotone_pair_with_its_own_temperature(tmp_path, monotone_inputs, monkeypatch):
    directory, temperature, bank = monotone_inputs
    output = tmp_path / 'installed'
    result = setup_model(directory, temperature, bank, output)
    cfg = PredictorConfig.model_validate_json((output / 'predictor.json').read_text())
    assert result['model_id'] == cfg.model_id == 'hlr_history_monotone'
    assert result['temperature'] == cfg.calibration.parameter == TEMPERATURE != DEFAULT_TEMPERATURE
    predictor = FrozenHLR.load(output, cfg.encodings, expected_sha256=cfg.model_sha256, calibration=cfg.calibration)
    assert result['predictor_artifact_sha256'] == predictor.artifact_sha256
    monkeypatch.setenv('APP_PREDICTOR_CONFIG', str(output / 'predictor.json'))
    monkeypatch.setenv('APP_DB', str(tmp_path / 'app.sqlite'))
    monkeypatch.setenv('APP_SECRET', 'x' * 32)
    from delearn.api.http import from_environment
    assert from_environment() is not None


def test_setup_rejects_a_temperature_fitted_for_another_model(tmp_path, monotone_inputs):
    directory, temperature, bank = monotone_inputs
    raw = load_json(temperature)
    raw['fits'][0]['model_sha256'] = '0' * 64
    save_json(temperature, raw)
    with pytest.raises(ValueError, match='does not belong'):
        setup_model(directory, temperature, bank, tmp_path / 'installed')
    assert not (tmp_path / 'installed').exists()


def test_setup_rejects_a_monotone_model_with_a_wrong_sign(tmp_path, monotone_inputs):
    directory, temperature, bank = monotone_inputs
    coefficients = np.load(directory / 'coefficients.npy')
    coefficients[1] = -.1
    np.save(directory / 'coefficients.npy', coefficients, allow_pickle=False)
    raw = load_json(directory / 'model.json')
    raw['coefficients_sha256'] = sha256(directory / 'coefficients.npy')
    save_json(directory / 'model.json', raw)
    mapped = load_json(temperature)
    mapped['fits'][0]['model_sha256'] = sha256(directory / 'model.json')
    save_json(temperature, mapped)
    with pytest.raises(ValueError, match='sign bounds'):
        setup_model(directory, temperature, bank, tmp_path / 'installed')


def test_the_serving_load_rejects_a_monotone_model_with_a_wrong_sign(monotone_inputs):
    directory, _, _ = monotone_inputs
    coefficients = np.load(directory / 'coefficients.npy')
    coefficients[1] = -.1
    np.save(directory / 'coefficients.npy', coefficients, allow_pickle=False)
    raw = load_json(directory / 'model.json')
    raw['coefficients_sha256'] = sha256(directory / 'coefficients.npy')
    save_json(directory / 'model.json', raw)
    with pytest.raises(ValueError, match='sign bounds'):
        FrozenHLR.load(directory, encodings(), expected_sha256=sha256(directory / 'model.json'))


def test_the_frozen_pair_is_still_checked_against_the_frozen_default(tmp_path, monotone_inputs):
    directory, temperature, bank = monotone_inputs
    raw = load_json(directory / 'model.json')
    raw['model_id'] = 'hlr_history'
    save_json(directory / 'model.json', raw)
    with pytest.raises(ValueError, match='Expected exactly one'):
        setup_model(directory, temperature, bank, tmp_path / 'installed')


def test_the_scheduler_model_option_is_exploratory_and_defaults_to_none(monkeypatch, tmp_path):
    from delearn.simulation import __main__ as cli
    calls = {}
    monkeypatch.setattr('delearn.simulation.artifacts.create', lambda run, operation: tmp_path / run)
    monkeypatch.setattr('delearn.simulation.stacked.run_stacked', lambda *a, **k: calls.update(stacked=k))
    monkeypatch.setattr('delearn.simulation.runner.run_panel', lambda *a, **k: calls.update(panel=k))
    base = ['--fit-dir', 'fit', '--catalog-dir', 'catalog', '--learners', '2', '--run', 'r']
    for extra in ([], ['--scheduler-fit-dir', 'mono']):
        monkeypatch.setattr('sys.argv', ['simulation', 'stacked', *base, '--days', '2', *extra])
        cli.main()
        monkeypatch.setattr('sys.argv', ['simulation', 'panel', *base, *extra])
        cli.main()
        expected = None if not extra else Path('mono')
        assert calls['stacked']['scheduler_fit_dir'] == calls['panel']['scheduler_fit_dir'] == expected
    for registered in ('pilot', 'run', 'sensitivity', 'rerun'):
        monkeypatch.setattr('sys.argv', ['simulation', registered, '--scheduler-fit-dir', 'mono'])
        with pytest.raises(SystemExit):
            cli.main()
