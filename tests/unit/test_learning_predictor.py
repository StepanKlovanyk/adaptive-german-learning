"""Portable accepted-artifact loading and rejection of changed frozen bytes."""
from types import SimpleNamespace

import numpy as np
import pytest

from delearn.experiments.controls import synthetic_recovery
from delearn.experiments.fit import model_artifact
from delearn.learning.predictor import Calibration, FrozenHLR
from delearn.learning.probes import fixture
from delearn.learning.state import initial
from delearn.repro import config, load_json, save_json, sha256

pytestmark = pytest.mark.unit


@pytest.fixture(scope='module')
def fitted_control():
    return synthetic_recovery(config()['fit'])


def artifact(tmp_path, fitted_control):
    data = tmp_path / 'data'
    (data / 'train').mkdir(parents=True)
    for name in ('vocabulary.json', 'users.parquet', 'train/rows.parquet'):
        (data / name).write_bytes(b'authored mathematical fixture, not research data')
    run = SimpleNamespace(path=tmp_path / 'run', run_id='authored-fit', cfg=config())
    directory = run.path / 'models/hlr_counts'
    model_artifact(run, directory, 'hlr_counts', np.array(fitted_control['fitted_coefficients'], dtype=np.float64),
                   np.array([0, 1, 2], dtype=np.int32), {'names': ['bias', 'unit_success', 'unit_failure']},
                   data, .01, 'log_loss', fitted_control['optimizer'], True)
    return directory


def test_load_actual_serialized_accepted_model_and_optional_map(tmp_path, fitted_control):
    directory = artifact(tmp_path, fitted_control)
    reducer, _ = fixture(2)
    encodings = list(reducer.predictor.encodings.values())
    loaded = FrozenHLR.load(directory, encodings, expected_sha256=sha256(directory / 'model.json'))
    calibrated = FrozenHLR.load(directory, encodings, expected_sha256=sha256(directory / 'model.json'),
                                calibration=Calibration(kind='power', parameter=2.))
    assert loaded.coefficients == tuple(fitted_control['fitted_coefficients'])
    assert loaded.artifact_sha256 != calibrated.artifact_sha256
    assert loaded.half_life(initial(loaded).model, encodings[0].unit.unit_id)[0] > 0


@pytest.mark.parametrize('changed', ['model.json', 'coefficients.npy', 'feature_indices.npy'])
def test_changed_frozen_files_rejected(tmp_path, fitted_control, changed):
    directory = artifact(tmp_path, fitted_control)
    expected = sha256(directory / 'model.json')
    (directory / changed).write_bytes((directory / changed).read_bytes() + b'changed')
    reducer, _ = fixture(2)
    with pytest.raises(ValueError, match='changed|hash mismatch'):
        FrozenHLR.load(directory, list(reducer.predictor.encodings.values()), expected_sha256=expected)


def test_unaccepted_model_not_loaded(tmp_path, fitted_control):
    directory = artifact(tmp_path, fitted_control)
    body = load_json(directory / 'model.json')
    body['optimizer']['accepted'] = False
    save_json(directory / 'model.json', body)
    reducer, _ = fixture(2)
    with pytest.raises(ValueError, match='accepted HLR'):
        FrozenHLR.load(directory, list(reducer.predictor.encodings.values()), expected_sha256=sha256(directory / 'model.json'))
