"""The clipped-objective counterexample must fail acceptance, not just a solver."""
import numpy as np
import polars as pl
import pytest
from scipy import sparse

from delearn.experiments.fit import optimize
from delearn.knowledge.fitting import STARTS, accept_fit, acceptance_controls, make_start_plan, single_start
from delearn.knowledge.hlr import Objective
from delearn.repro import ROOT, config, load_json


def test_hlr_plateau_recovery():
    settings = config()["fit"]
    x, delta, y, weights = sparse.csr_matrix([[1.]], dtype=np.float64), np.array([30.]), np.array([.5]), np.array([1.])
    objective = Objective(x, delta, y, weights, 1e-6)
    plan = make_start_plan(delta, y, weights, "log_loss", settings)
    theta, literal = single_start(objective, x, delta, weights, np.zeros(1), "zero", settings)
    assert literal["success"] and literal["iterations"] == 0
    assert literal["objective"] == pytest.approx(6.907755778982387, abs=1e-10)
    accepted, reasons = accept_fit(literal, plan["reference_objective"], True, settings)
    assert not accepted
    assert any("intercept-only" in reason for reason in reasons)
    assert literal["saturation"]["probability_lower"] == {"rows": 1, "fraction": 1., "user_weight": 1.}
    rows = pl.DataFrame({"delta_days": delta, "y": y, "weight": weights, "split": ["train"]})
    fitted, status = optimize(x, rows, 1e-6, "log_loss", settings)
    assert status["accepted"]
    assert abs(status["objective"] - .6931471805599453) < 1e-3
    assert abs(2 ** fitted[0] - 30) < .01
    assert [s["initialization"] for s in status["starts"]] == list(STARTS)
    assert len(status["starts"]) == 3
    assert all(s["options"]["maxiter"] == 5000 for s in status["starts"])
    assert status["saturation"]["probability_lower"]["rows"] == 0


@pytest.mark.parametrize("loss", ["log_loss", "squared"])
def test_identifiable_coefficient_recovery(loss):
    report = acceptance_controls(config()["fit"])
    case = report["controls"][loss]["identifiable"]
    assert report["passed"]
    assert case["design_rank"] == len(case["known_coefficients"]) == 3
    assert case["maximum_coefficient_error"] < .01
    assert report["controls"][loss]["plateau"]["passed"]


def test_failed_recovery_control_cannot_be_waived_by_solver_success():
    accepted, reasons = accept_fit({"success": True, "objective": .7}, .7, False, config()["fit"])
    assert not accepted and any("control failed" in reason for reason in reasons)


def test_training_signature_rejects_foreign_or_changed_start_plan():
    settings = config()["fit"]
    rows = pl.DataFrame({"delta_days": [30.], "y": [.5], "weight": [1.]})
    plan = make_start_plan(rows["delta_days"].to_numpy(), rows["y"].to_numpy(), rows["weight"].to_numpy(), "log_loss", settings)
    with pytest.raises(ValueError, match="does not belong"):
        optimize(sparse.csr_matrix([[1.]], dtype=np.float64), rows.with_columns(pl.lit(.8).alias("y")), 1e-6, "log_loss", settings, start_plan=plan)
    with pytest.raises(PermissionError):
        optimize(sparse.csr_matrix([[1.]], dtype=np.float64), rows.with_columns(pl.lit("test").alias("split")), 1e-6, "log_loss", settings)


def test_plateau_amendment_is_registered_without_changing_estimand():
    protocol = load_json(ROOT / "experiments/e1/protocol.json")
    amendment = protocol["optimizer_amendments"][0]
    assert amendment["approved_by"] == "maintainer"
    assert amendment["starts"] == config()["fit"]["starts"] == list(STARTS)
    assert protocol["fit"]["probability_clip"] == [1e-6, 1 - 1e-6]
    assert protocol["fit"]["max_iterations"] == 5000
    assert protocol["fit"]["lambda_grid"] == [1e-6, 1e-4, .01, 1.]
    assert protocol["split"]["expected_users"] == [11506, 1438, 1439]
    assert protocol["primary_contrast"]["metric"] == "user_macro_log_loss"
