"""Freeze rejection and independent validation verification on authored artifacts."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from delearn.experiments.controls import arithmetic_controls, synthetic_recovery
from delearn.experiments.fit import model_artifact
from delearn.experiments.metrics import paired_user_resamples, trial_auc
from delearn.experiments.verification import verify_freeze
from delearn.knowledge.artifacts import ModelArtifact
from delearn.repro import config, save_json, sha256


def test_literal_trial_auc_and_exact_identical_prediction_interval():
    checks = arithmetic_controls()
    assert checks["auc_difference"] <= 1e-12
    assert checks["identical_prediction_ci"] == [[0., 0.], [0., 0.]]
    assert trial_auc(np.array([.5]), np.array([0]), np.array([2])) is None
    assert trial_auc(np.array([.5]), np.array([2]), np.array([2])) == .5
    differences = np.arange(30, dtype=np.float64).reshape(10, 3) / 100
    a = paired_user_resamples(differences, 860281, 5000)
    b = paired_user_resamples(differences, 860281, 5000)
    np.testing.assert_array_equal(a, b)
    assert np.allclose(a[:, 1] - a[:, 0], .01)


def test_known_parameter_synthetic_prediction_recovery():
    report = synthetic_recovery(config()["fit"])
    assert report["validation_prediction_mae"] < .002
    assert report["optimizer"]["success"]


def test_strict_parameter_artifact_rejects_unknown_fields_and_baseline_tuning(tmp_path):
    data = tmp_path / "data"
    (data / "train").mkdir(parents=True)
    for name in ("vocabulary.json", "users.parquet", "train/rows.parquet"):
        (data / name).write_bytes(b"authored fixture, not research data")
    run = SimpleNamespace(path=tmp_path / "run", run_id="authored-fit", cfg=config())
    status = {"success": True, "status": "analytic", "iterations": 0, "parameter": .5}
    result = model_artifact(run, run.path / "models/constant", "constant", np.array([.5]), np.empty(0, dtype=np.int32), {"names": []}, data, None, "log_loss", status, True)
    assert ModelArtifact.model_validate_json((run.path / "models/constant/model.json").read_text()).coefficient_count == 1
    with pytest.raises(ValidationError):
        ModelArtifact.model_validate_json(__import__("json").dumps({**result, "unregistered_field": True}))
    with pytest.raises(ValidationError):
        ModelArtifact.model_validate_json(__import__("json").dumps({**result, "regularization": .01}))


@pytest.mark.parametrize("mutation", ["absent_kind", "missing_model", "missing_file", "changed_bytes", "test_opened", "test_prediction_count", "blocked"])
def test_freeze_rejects_incomplete_or_changed_artifacts(tmp_path, monkeypatch, mutation):
    import delearn.experiments.verification as verification
    monkeypatch.setattr(verification, "ROOT", tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    blob = tmp_path / "frozen.txt"
    blob.write_bytes(b"authored frozen bytes")
    record = {"path": "frozen.txt", "sha256": sha256(blob), "bytes": blob.stat().st_size}
    kinds = ["data", "reference_code", "features", "split", "environment", "fitted_models", "protocol", "configuration"]
    protocol = {"models": ["constant"], "sensitivity_models": [], "freeze_contract": {"required_before_first_test_score": kinds}}
    freeze = {k: [record] for k in kinds if k != "fitted_models"}
    files = []
    for name in ("model.json", "coefficients.npy", "feature_indices.npy"):
        path = tmp_path / name
        path.write_bytes(b"authored artifact")
        files.append({"path": name, "sha256": sha256(path), "bytes": path.stat().st_size})
    freeze.update({"fitted_models": {"constant": files}, "code": [record], "sensitivity_mask": [record], "test_scores_opened": False, "test_prediction_count": 0, "ready_for_independent_review": True})
    save_json(run / "freeze.json", freeze)
    assert verify_freeze(run, protocol)["test_scores_opened"] is False
    broken = deepcopy(freeze)
    if mutation == "absent_kind":
        del broken["features"]
    elif mutation == "missing_model":
        broken["fitted_models"] = {}
    elif mutation == "missing_file":
        blob.unlink()
    elif mutation == "changed_bytes":
        blob.write_bytes(b"modified bytes")
    elif mutation == "test_opened":
        broken["test_scores_opened"] = True
    elif mutation == "test_prediction_count":
        broken["test_prediction_count"] = 1
    else:
        broken["ready_for_independent_review"] = False
    save_json(run / "freeze.json", broken)
    if mutation == "blocked":
        assert verify_freeze(run, protocol, allow_blocked=True)["ready_for_independent_review"] is False
    with pytest.raises((ValueError, FileNotFoundError)):
        verify_freeze(run, protocol)
