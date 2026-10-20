"""Numerical and provenance contracts for saved-representation comparisons."""
from copy import deepcopy
import hashlib
import json
import math

import numpy as np
import pytest
from scipy.interpolate import BSpline
from scipy.special import expit

from experiments.supplementary import representation as analysis


def test_spline_matches_independent_api_and_clipped_endpoints():
    days = np.r_[0, np.asarray(analysis.BREAK_MINUTES[1:]) / 1440,
                 np.geomspace(1e-9, 274, 301), 275, 1000]
    breaks = np.log1p(analysis.BREAK_MINUTES)
    knots = np.r_[np.repeat(breaks[0], 4), breaks[1:-1], np.repeat(breaks[-1], 4)]
    x = np.clip(np.log1p(days * 1440), breaks[0], breaks[-1])
    expected = BSpline.design_matrix(x, knots, 3).toarray()[:, 1:]
    actual = analysis.spline(days)
    np.testing.assert_allclose(actual, expected, atol=3e-16, rtol=0)
    assert np.all(actual[0] == 0)
    np.testing.assert_array_equal(actual[-1], actual[-2])
    assert actual[-1, -1] == 1
    with pytest.raises(ValueError, match="nonnegative"):
        analysis.spline(np.array([-1.]))
    with pytest.raises(ValueError, match="finite"):
        analysis.spline(np.array([np.nan]))


def test_user_weighting_and_soft_targets_do_not_expand_attempts():
    users = np.array(["long"] * 10 + ["short"])
    target = np.array([.2] * 10 + [.9])
    weights = analysis.user_weights(users)
    assert weights[:10].sum() == pytest.approx(.5)
    assert weights[-1] == .5
    assert np.dot(weights, target) == pytest.approx(.55)
    p = np.full((len(target), 1), .7)
    vectors = analysis.metric_vectors(target, p, users)
    assert vectors["log_loss"].mean() == pytest.approx(analysis.scalar_ce(.55, .7), abs=1e-15)
    assert vectors["mae"].mean() == pytest.approx(.35)
    assert vectors["brier"].mean() == pytest.approx((.5 ** 2 + .2 ** 2) / 2)
    assert vectors["log_loss"].mean() != pytest.approx(np.mean([analysis.scalar_ce(y, .7) for y in target]))


def test_scalar_loss_clips_both_endpoints():
    assert analysis.scalar_ce(1, 0) == pytest.approx(-math.log(analysis.EPS))
    assert analysis.scalar_ce(0, 1) == pytest.approx(-math.log(analysis.EPS))
    assert math.isfinite(analysis.scalar_ce(.3, 0))


def receipt_fixture():
    users = np.array([f"group-{i:02d}" for i in range(24)])
    validation = np.arange(24) < 20
    folds = analysis.assign_folds(users, validation, "synthetic-folds|")
    bindings = {role: hashlib.sha256(role.encode()).hexdigest()
                for role in ["parameters", "row_order", "saved_predictions"]}
    records = []
    for stage, training, evaluation, _ in analysis.stage_masks(validation, folds):
        for model in analysis.MODELS[3:]:
            records.append({"stage": stage, "model": model, "train_rows": int(training.sum()),
                            "evaluation_rows": int(evaluation.sum()), "user_overlap": 0})
    receipt = {
        "inputs": {key: {"sha256": digest, "bytes": 17} for key, digest in bindings.items()},
        "bootstrap": {"generator": "PCG64", "seed": analysis.SEED, "replicates": analysis.REPS,
                      "conditional": True, "order": "ascending row-order user_hash"},
        "authentication": {"rows": len(users), "group_bijection": len(users)},
        "fit_verification": {"records": records}, "replay_max_abs_error": 1e-15,
    }
    return receipt, bindings, validation, folds, users


def test_provenance_binds_parameter_bytes_and_split_training_membership():
    receipt, bindings, validation, folds, users = receipt_fixture()
    analysis.validate_provenance(receipt, bindings, validation, folds, users)
    wrong = {**bindings, "parameters": "0" * 64}
    with pytest.raises(ValueError, match="bindings"):
        analysis.validate_provenance(receipt, wrong, validation, folds, users)
    changed = deepcopy(receipt)
    changed["fit_verification"]["records"][0]["train_rows"] += 1
    with pytest.raises(ValueError, match="split alignment"):
        analysis.validate_provenance(changed, bindings, validation, folds, users)
    changed = deepcopy(receipt)
    changed["fit_verification"]["records"][0]["user_overlap"] = 1
    with pytest.raises(ValueError, match="split alignment"):
        analysis.validate_provenance(changed, bindings, validation, folds, users)
    changed = deepcopy(receipt)
    changed["bootstrap"]["seed"] += 1
    with pytest.raises(ValueError, match="bootstrap"):
        analysis.validate_provenance(changed, bindings, validation, folds, users)
    overlapping = users.copy()
    overlapping[-1] = overlapping[0]
    changed = deepcopy(receipt)
    changed["authentication"]["group_bijection"] -= 1
    with pytest.raises(ValueError, match="overlap"):
        analysis.validate_provenance(changed, bindings, validation, folds, overlapping)


def test_provenance_hash_checked_before_reading_or_scoring(tmp_path, monkeypatch):
    path = tmp_path / "parameters.json"
    path.write_text("{}", encoding="utf-8")
    digest = hashlib.sha256(b"{}").hexdigest()
    assert analysis.authenticate(path, digest, "parameters")["sha256"] == digest
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        analysis.authenticate(path, "0" * 64, "parameters")
    args = analysis.parser().parse_args([
        "--original-runs", str(tmp_path), "--out", str(tmp_path / "out.json"),
        *[part for role in ["parameters", "row-order", "saved-predictions", "provenance"]
          for part in ["--" + role, str(path), "--" + role + "-sha256", "0" * 64]],
    ])
    monkeypatch.setattr(analysis, "source_tables", lambda *a: pytest.fail("Source data read before SHA check"))
    monkeypatch.setattr(analysis, "reconstruct", lambda *a: pytest.fail("Parameters used before SHA check"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        analysis.execute(args)
    assert not args.out.exists()


def test_saved_prediction_agreement_checks_values_and_orders(tmp_path):
    path = tmp_path / "predictions.npz"
    p = np.linspace(.1, .9, 5 * len(analysis.MODELS)).reshape(5, -1)

    def save(values=p, names=analysis.MODELS, rows=np.arange(5)):
        np.savez(path, predictions=values, models=np.array(names), trace_row_id=rows)

    save()
    assert analysis.saved_prediction_agreement(path, p) == 0
    changed = p.copy()
    changed[3, 8] += 1e-7
    save(values=changed)
    with pytest.raises(ValueError, match="reconstruction mismatch"):
        analysis.saved_prediction_agreement(path, p)
    save(names=list(reversed(analysis.MODELS)))
    with pytest.raises(ValueError, match="model order"):
        analysis.saved_prediction_agreement(path, p)
    save(rows=np.arange(5)[::-1])
    with pytest.raises(ValueError, match="row order"):
        analysis.saved_prediction_agreement(path, p)


def test_independent_smooth_objective_and_bounds():
    p = np.linspace(.1, .9, 17)
    target = np.full(len(p), .75)
    weights = np.full(len(p), 1 / len(p))
    age = analysis.spline(np.linspace(0, 300, len(p)))
    theta = [math.log(3), 0., 0.]
    entropy = analysis.scalar_ce(.75, .75)
    record = {"kind": "smooth", "model": "beta_history", "theta": theta,
              "objective": entropy, "constant_objective": entropy,
              "projected_gradient_inf": 0., "optimizer_success": True, "accepted": True}
    forecast, check = analysis.verify_parameter_record(record, "beta_history", p, p, target, weights, age, age)
    np.testing.assert_allclose(forecast, .75, atol=1e-15)
    assert check["convex_box_kkt_verified"]
    changed = {**record, "theta": [math.log(3), -.01, 0.]}
    with pytest.raises(ValueError, match="bounds"):
        analysis.verify_parameter_record(changed, "beta_history", p, p, target, weights, age, age)
    with pytest.raises(ValueError, match="objective mismatch"):
        analysis.verify_parameter_record({**record, "objective": entropy + .001}, "beta_history",
                                         p, p, target, weights, age, age)


def test_temperature_specialized_fit_and_constant_are_verified():
    p = np.linspace(.05, .95, 51)
    target = expit(.7 * np.log(p / (1 - p)))
    weights = np.full(len(p), 1 / len(p))
    objective = float(np.dot(weights, -target * np.log(target) - (1 - target) * np.log1p(-target)))
    record = {"kind": "temperature", "log_inverse_temperature": math.log(.7), "objective": objective}
    age = analysis.spline(np.ones(len(p)))
    forecast, check = analysis.verify_parameter_record(record, "temperature_history", p, p, target, weights, age, age)
    np.testing.assert_allclose(forecast, target, atol=2e-16)
    assert abs(check["independent_minimum_objective_gap"]) < 1e-10
    constant = {"kind": "constant", "mean": float(np.dot(weights, target))}
    forecast, _ = analysis.verify_parameter_record(constant, "fit_constant", p, p, target, weights, age, age)
    np.testing.assert_allclose(forecast, .5, atol=1e-15)
    with pytest.raises(ValueError, match="training users"):
        analysis.verify_parameter_record({**constant, "mean": .4}, "fit_constant", p, p, target, weights, age, age)


def test_pava_merges_ties_and_retains_constant_block_endpoints():
    p = np.array([.2, .2, .4, .6, .8])
    y = np.array([0., 1., .2, .9, .9])
    x, fitted = analysis.pava(p, y, np.array([1., 3., 1., 1., 1.]) / 7)
    np.testing.assert_allclose(x, [.2, .4, .6, .8])
    np.testing.assert_allclose(fitted, [.64, .64, .9, .9])
    reduced_x, reduced_y = analysis.isotonic_knots(x, fitted)
    query = np.linspace(0, 1, 101)
    np.testing.assert_array_equal(np.interp(query, reduced_x, reduced_y), np.interp(query, x, fitted))
    np.testing.assert_array_equal(analysis.isotonic_knots(np.array([.2]), np.array([.3]))[1], [.3])


def test_paired_bootstrap_uses_one_draw_matrix_for_all_metrics_and_fixed_seed():
    vector = np.arange(12., dtype=float).reshape(4, 3)
    vectors = {"a": vector, "b": vector * 2}
    result = analysis.bootstrap_vectors(vectors, seed=analysis.SEED, replicates=37)
    indices = np.random.Generator(np.random.PCG64(240219)).integers(0, 4, (37, 4))
    expected = vector[indices].mean(axis=1)
    np.testing.assert_array_equal(result["a"], expected)
    np.testing.assert_array_equal(result["b"], result["a"] * 2)
    np.testing.assert_array_equal(result["a"], analysis.bootstrap_vectors(vectors, replicates=37)["a"])
    assert not np.array_equal(result["a"], analysis.bootstrap_vectors(vectors, seed=analysis.SEED + 1, replicates=37)["a"])
    assert analysis.quantile(result["a"][:, 0], .025) == pytest.approx(np.quantile(expected[:, 0], .025, method="linear"))


def test_negative_control_seed_and_lag_bins():
    p = np.linspace(.01, .99, 70)
    days = np.repeat([0, 1 / 1440, 1 / 24, 1, 7, 30, 31], 10)
    first = analysis.shuffled(p, days, 981723)
    np.testing.assert_array_equal(first, analysis.shuffled(p, days, 981723))
    assert not np.array_equal(first, analysis.shuffled(p, days, 981724))
    for start in range(0, 70, 10):
        np.testing.assert_array_equal(np.sort(first[start:start + 10]), p[start:start + 10])


def test_fold_assignment_is_order_invariant_and_has_no_test_folds():
    users = np.array([f"group-{i:02d}" for i in range(24)])
    validation = np.arange(24) < 20
    folds = analysis.assign_folds(users, validation, "synthetic-folds|")
    assert np.bincount(folds[validation]).tolist() == [2] * 10
    assert np.all(folds[~validation] == -1)
    np.testing.assert_array_equal(analysis.assign_folds(users[::-1], validation[::-1], "synthetic-folds|")[::-1], folds)


def test_json_nonfinite_input_and_output_overwrite_are_rejected(tmp_path):
    path = tmp_path / "receipt.json"
    path.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="Nonfinite"):
        analysis.read_json(path)
    with pytest.raises(ValueError, match="overwrite"):
        analysis.execute(type("Args", (), {"out": path})())
