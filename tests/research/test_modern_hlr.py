"""Modern objective, sparse derivatives, curve identities and validation selection."""
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from scipy import sparse

from delearn.experiments.checks import numerical_checks
from delearn.experiments.fit import optimize, predictions, save_predictions, select_regularization
from delearn.experiments.verification import independent_validation
from delearn.knowledge.hlr import EPS, H_MAX, H_MIN, Z_MAX, Z_MIN, Objective, predict_z, retention, row_loss_gradient
from delearn.repro import config


def test_curve_identities_gradients_and_endpoint_checks():
    result = numerical_checks()
    assert result["curve_max_absolute_error"] <= 1e-12
    assert result["gradient_cases_per_loss"] >= 100
    assert max(result["gradient_relative_errors"].values()) < 1e-5
    assert result["sparse_gradient_relative_error"] < 1e-5


@pytest.mark.parametrize("loss", ["log_loss", "squared"])
def test_every_one_of_120_nonsaturated_scalar_gradients(loss):
    rng = np.random.default_rng(1729)
    for _ in range(120):
        z = rng.uniform(-3, 3, 1)
        delta = np.exp2(z) * rng.uniform(.2, 3, 1)
        y = rng.uniform(.05, .95, 1)
        values, analytic = row_loss_gradient(z, delta, y, loss)
        plus = row_loss_gradient(z + 1e-6, delta, y, loss)[0]
        minus = row_loss_gradient(z - 1e-6, delta, y, loss)[0]
        finite = (plus - minus) / 2e-6
        assert abs(analytic[0] - finite[0]) / max(1e-10, abs(analytic[0]) + abs(finite[0])) < 1e-5
        assert np.isfinite(values).all()


def test_data_gradient_zero_at_zero_lag_and_active_clips():
    z = np.array([0., Z_MIN, Z_MAX, Z_MIN - 1, Z_MAX + 1, 0., 0.])
    delta = np.array([0., 1., 1., 1., 1., 1e9, 1e-14])
    for loss in ("log_loss", "squared"):
        value, gradient = row_loss_gradient(z, delta, np.array([0., 1., 0., 1., 0., 1., .5]), loss)
        assert np.isfinite(value).all()
        np.testing.assert_array_equal(gradient, np.zeros(7))
    p, h, raw = predict_z(np.array([Z_MIN - 1, Z_MAX + 1, 0.]), np.array([0., 0., 0.]))
    np.testing.assert_allclose(h, [H_MIN, H_MAX, 1], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(raw, [1., 1., 1.])
    np.testing.assert_array_equal(p, np.full(3, 1 - EPS))
    with pytest.raises(ValueError):
        retention(np.array([-1.]), np.array([1.]))


def test_sparse_equal_user_objective_regularizes_nonbias_only():
    x = sparse.csr_matrix(np.ones((3, 2), dtype=np.float64))
    weights = np.array([.25, .25, .5])
    theta = np.array([.3, -.2])
    a = Objective(x, np.ones(3), np.array([1., 1., 0.]), weights, 0., batch_rows=1)
    b = Objective(x, np.ones(3), np.array([1., 1., 0.]), weights, .1, batch_rows=2)
    va, ga = a(theta)
    vb, gb = b(theta)
    assert vb - va == pytest.approx(.1 / 2 * theta[1] ** 2, abs=1e-15)
    assert gb[0] == pytest.approx(ga[0], abs=1e-15)
    assert gb[1] - ga[1] == pytest.approx(.1 * theta[1], abs=1e-15)
    with pytest.raises(ValueError):
        Objective(x, np.ones(3), np.ones(3), np.ones(3), 0.)


def test_validation_tie_prefers_stronger_regularization():
    candidates = [{"regularization": 1e-6, "selection_loss": .3}, {"regularization": 1e-4, "selection_loss": .3000004}, {"regularization": .01, "selection_loss": .3000009}, {"regularization": 1., "selection_loss": .300002}]
    assert select_regularization(candidates)["regularization"] == .01
    with pytest.raises(ValueError):
        select_regularization([])


def test_development_optimizer_and_saved_validation_recomputation(tmp_path):
    x = sparse.csr_matrix(np.array([[1., 1., 1.], [1., 2., 1.], [1., 2., 2.]], dtype=np.float64))
    rows = pl.DataFrame({"source_row_id": [0, 1, 2], "user_id": ["one", "one", "two"], "timestamp": [100, 200, 300], "lexeme_id": ["authored"] * 3, "lemma_id": ["authored"] * 3, "split": ["validation"] * 3, "y": [.5, 1., 0.], "session_seen": [2, 1, 1], "session_correct": [1, 1, 0], "weight": [.25, .25, .5], "delta_days": [1., 2., 3.], "history_age_days": [0., 1., 0.], "oov": [False] * 3, "missing_surface": [False] * 3, "unknown_lemma": [False] * 3, "missing_pos": [False] * 3})
    theta, status = optimize(x, rows, .01, "log_loss", config()["fit"])
    assert status["success"]
    assert status["iterations"] <= 5000
    assert status["options"]["maxiter"] == 5000
    run = SimpleNamespace(run_id="authored-development")
    metrics = save_predictions(tmp_path / "validation.parquet", run, "hlr_counts", theta, x, rows, ["authored"] * 3, "log_loss")
    checked = independent_validation(tmp_path / "validation.parquet", {"one", "two"}, [0, 1, 2])
    assert checked["validation_log_loss"] == pytest.approx(metrics["validation_log_loss"], abs=1e-12)
    assert checked["validation_squared_loss"] == pytest.approx(metrics["validation_squared_loss"], abs=1e-12)
    # Analytic baseline means must not be estimated using these validation labels.
    p, h, raw = predictions("constant", np.array([.4]), None, rows)
    np.testing.assert_array_equal(p, np.full(3, .4))
    assert h is None
