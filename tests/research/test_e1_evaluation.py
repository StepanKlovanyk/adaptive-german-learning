"""Authored E1 decision, paired inference, independent arithmetic and IO checks."""
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from delearn.cli import parser
from delearn.experiments.evaluate import classify, load_frozen_model, test_predictions as predict_test
from delearn.experiments.evaluation_metrics import auc_bootstrap, calibration, contrasts, development_stress, resample_counts, score_models
from delearn.experiments.evaluation_provenance import authenticate_freeze, git_bytes, portable
from delearn.experiments.independent_evaluation import recompute
from delearn.experiments.metrics import paired_user_resamples, trial_auc
from delearn.repro import ROOT, Run, save_json, sha256


CHECKS = {key: True for key in ("causality", "user_isolation", "row_counts", "ci_reproducibility", "independent_metrics", "numerical")}


def comparison(constant=(-.2, -.1), leitner=(-.2, -.1), primary=(-.02, -.01)):
    return {key: {"estimate": sum(ci) / 2, "ci95": list(ci)} for key, ci in (("hlr_lex - constant", constant), ("hlr_lex - leitner", leitner), ("hlr_history - hlr_lex", primary))}


@pytest.mark.parametrize("bounds,expected,worse", [((-.02, -.01), "B", False), ((-.01, .01), "C", False), ((-.01, 0.), "C", False), ((0., .01), "C", False), ((.01, .02), "C", True)])
def test_primary_strict_boundary_and_worse(bounds, expected, worse):
    result = classify(CHECKS, comparison(primary=bounds))
    assert result["classification"] == expected
    assert (result["reason"] == "the extension is worse") is worse
    assert result["practical_reference"] == .002


@pytest.mark.parametrize("which", ["constant", "leitner"])
@pytest.mark.parametrize("bounds", [(-.1, 0.), (-.1, .1), (.1, .2)])
def test_both_guardrail_contrasts_required_and_zero_fails(which, bounds):
    assert classify(CHECKS, comparison(**{which: bounds}))["classification"] == "D"


@pytest.mark.parametrize("key", list(CHECKS))
def test_invalidity_precedes_guardrail_and_primary(key):
    checks = {**CHECKS, key: False}
    # No contrasts needed at all when invalidity has already been established.
    assert classify(checks, {})["classification"] == "A"
    assert classify(checks, comparison(constant=(1., 2.)))["classification"] == "A"


def test_missing_check_is_invalid():
    assert classify({}, {})["classification"] == "A"


def authored():
    rows = pl.DataFrame({"user_id": ["b", "a", "a", "c", "c", "c"], "session_seen": [2, 1, 3, 1, 2, 1], "session_correct": [1, 1, 1, 0, 1, 1]})
    rows = rows.with_columns((pl.col("session_correct") / pl.col("session_seen")).alias("y"))
    return rows, {"constant": np.full(6, .7), "hlr_lex": np.array([.55, .8, .6, .2, .5, .7]), "hlr_history": np.array([.5, .85, .5, .1, .5, .8])}


def test_metric_direction_pairing_and_separate_scalar_implementation():
    rows, probabilities = authored()
    models = list(probabilities)
    pairs = [(b, a) for a, b in combinations(models, 2)]
    metrics, losses, users = score_models(rows, probabilities, 860281, 5000, [j / 10 for j in range(11)])
    report, differences, bootstrap = contrasts(losses, pairs, 860281, 5000)
    saved = rows.with_columns([pl.Series(m, p) for m, p in probabilities.items()])
    other = recompute(saved, models, pairs, 860281, 5000)
    assert users.tolist() == other["users"]
    np.testing.assert_allclose(np.column_stack([losses[m] for m in models]), other["per_user_losses"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(bootstrap, other["bootstrap"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.array([report[a + " - " + b]["ci95"] for a, b in pairs]), other["ci95"], atol=1e-12, rtol=0)
    primary = report["hlr_history - hlr_lex"]
    assert primary["estimate"] < 0 and primary["ci95"][1] < 0
    assert metrics["constant"]["trial_weighted_auc"] == {"estimate": .5, "ci95": [.5, .5]}
    counts = resample_counts(3, 860281, 5000)
    np.testing.assert_allclose(counts @ differences / 3, bootstrap, atol=1e-12, rtol=0)
    reversed_report, _, reversed_draws = contrasts(losses, [("hlr_lex", "hlr_history")], 860281, 5000)
    np.testing.assert_allclose(reversed_draws[:, 0], -bootstrap[:, -1], atol=1e-12, rtol=0)
    assert reversed_report["hlr_lex - hlr_history"]["ci95"][0] > 0


def test_auc_cluster_sufficient_statistics_match_literal_resampling():
    p = np.array([.1, .5, .5, .8])
    a, b, user = np.array([1, 2, 0, 1]), np.array([2, 0, 1, 2]), np.array([0, 1, 1, 2])
    counts = resample_counts(3, 17, 100)
    result = auc_bootstrap(p, a, b, user, counts)
    expected = [trial_auc(p, a * c[user], b * c[user]) for c in counts]
    np.testing.assert_allclose(result, expected, atol=1e-12, rtol=0)


def test_no_silent_undefined_auc_replicate_drop():
    rows = pl.DataFrame({"user_id": ["a", "b"], "session_seen": [1, 1], "session_correct": [1, 0], "y": [1., 0.]})
    metrics, _, _ = score_models(rows, {"constant": np.array([.5, .5])}, 17, 100, [0., .5, 1.])
    auc = metrics["constant"]["trial_weighted_auc"]
    assert auc["ci95"] is None and auc["undefined_replicates"] > 0


def test_calibration_empty_bins_and_one_in_last_bin():
    result = calibration(np.array([0., 1.]), np.array([0., 1.]), np.array([0, 1]), [0., .1, .5, 1.])
    assert result["ece"] == 0 and result["ci95"] is None
    assert result["bins"][1]["empty"]
    assert result["bins"][-1]["row_count"] == 1


def test_bootstrap_rare_user_null_is_a_limitation_not_a_new_veto():
    report = development_stress()
    rare = report["rare_user_null"]
    assert rare["population_mean"] == 0.
    assert rare["no_rare_panel_ci95"][0] > 0
    assert rare["one_rare_panel_ci95"][0] < 0 < rare["one_rare_panel_ci95"][1]
    assert .36 < rare["probability_no_rare_user"] < .38
    assert report["changes_decision"] is False and report["test_rows_used"] == 0


def test_identical_prediction_ci_and_reproducibility():
    values = np.zeros((5, 2))
    a = paired_user_resamples(values, 860281, 5000)
    assert not a.any()
    np.testing.assert_array_equal(a, paired_user_resamples(values, 860281, 5000))


def test_independent_check_detects_changed_prediction():
    rows, probabilities = authored()
    models = list(probabilities)
    table = rows.with_columns([pl.Series(m, p) for m, p in probabilities.items()])
    original = recompute(table, models, [("hlr_history", "hlr_lex")], 17, 20)
    altered = table.with_columns((pl.col("hlr_history") * .9).alias("hlr_history"))
    changed = recompute(altered, models, [("hlr_history", "hlr_lex")], 17, 20)
    assert np.max(np.abs(original["ci95"] - changed["ci95"])) > 1e-12


def test_evaluator_refuses_hash_mismatch_before_loading(tmp_path):
    fit = tmp_path / "runs" / "authored-fit"
    fit.mkdir(parents=True)
    blob = tmp_path / "runs" / "authored-blob"
    blob.write_bytes(b"frozen")
    record = {"path": "runs/authored-blob", "bytes": blob.stat().st_size, "sha256": sha256(blob)}
    families = ("data", "reference_code", "features", "split", "environment", "protocol", "configuration", "code", "acceptance_controls", "reporting", "sensitivity_mask")
    freeze = {k: [record] for k in families}
    freeze.update({"run_id": fit.name, "test_scores_opened": False, "test_prediction_count": 0, "ready_for_independent_review": True, "fitted_models": {}})
    save_json(fit / "freeze.json", freeze)
    blob.write_bytes(b"broken")
    with pytest.raises(ValueError, match="hash mismatch"):
        authenticate_freeze(fit, tmp_path / "runs", tmp_path / "unused", "HEAD")


def test_frozen_model_loads_strict_serialized_datetime(tmp_path):
    from delearn.experiments.fit import model_artifact
    from delearn.repro import config

    data = tmp_path / "prepared"
    (data / "train").mkdir(parents=True)
    for name in ("vocabulary.json", "users.parquet", "train/rows.parquet"):
        (data / name).write_bytes(b"authored provenance")
    run = SimpleNamespace(path=tmp_path / "fit", run_id="authored-fit", cfg=config())
    directory = run.path / "models" / "constant"
    coefficients = np.array([.7], dtype=np.float64)
    indices = np.empty(0, dtype=np.int32)
    model_artifact(run, directory, "constant", coefficients, indices, {"names": []}, data, None, "log_loss", {"success": True, "status": "analytic", "iterations": 0, "parameter": .7}, True)
    before = {p.name: sha256(p) for p in directory.iterdir()}
    artifact, actual_coefficients, actual_indices = load_frozen_model(directory)
    assert artifact.created_at.tzinfo is not None
    np.testing.assert_array_equal(actual_coefficients, coefficients)
    np.testing.assert_array_equal(actual_indices, indices)
    assert before == {p.name: sha256(p) for p in directory.iterdir()}


def test_refusal_to_overwrite_run(tmp_path, monkeypatch):
    import delearn.repro as repro
    monkeypatch.setattr(repro, "ROOT", tmp_path)
    existing = tmp_path / "runs" / "authored-result"
    existing.mkdir(parents=True)
    marker = existing / "keep.txt"
    marker.write_bytes(b"unchanged")
    with pytest.raises(FileExistsError):
        Run("authored-result", "e1-test", [])
    assert marker.read_bytes() == b"unchanged"


@pytest.mark.parametrize("name", ["../bad", "/absolute", "drive:file", "folder\\file"])
def test_provenance_refuses_nonportable_paths(name):
    with pytest.raises(ValueError):
        portable(name)


def test_git_source_binding_rejects_wrong_hash():
    with pytest.raises(ValueError, match="Historical source"):
        git_bytes("HEAD", "pyproject.toml", "0" * 64)


def test_test_predictor_and_cli_do_not_enable_fit_test_loading():
    args = parser().parse_args(["e1", "evaluate", "--fit-run", "authored-fit", "--raw-file", "source.gz", "--fit-source", "HEAD", "--fit-check-run", "authored-check", "--run", "authored-result"])
    assert args.operation == "evaluate"
    rows = pl.DataFrame({"split": ["test", "test"]})
    np.testing.assert_array_equal(predict_test("constant", np.array([.6]), None, None, rows), [.6, .6])
    with pytest.raises(ValueError, match="test partition"):
        predict_test("constant", np.array([.6]), None, None, rows.with_columns(pl.lit("validation").alias("split")))
    from delearn.experiments.features import load_feature_split
    with pytest.raises(PermissionError):
        load_feature_split(ROOT, "test")
