"""Training-only deterministic multistart fitting of the literal clipped objective."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json

import numpy as np
from scipy import sparse
from scipy.optimize import minimize, minimize_scalar

from delearn.knowledge.hlr import EPS, Z_MAX, Z_MIN, Objective, predict_z, row_loss_gradient
from delearn.repro import digest

STARTS = ("zero", "training_positive_median_lag", "training_intercept_search")


def training_signature(delta, y, weights) -> str:
    result = hashlib.sha256()
    for value in (delta, y, weights):
        result.update(np.asarray(value, dtype="<f8").tobytes())
    return result.hexdigest()


def make_start_plan(delta, y, weights, loss: str, settings: dict) -> dict:
    if list(STARTS) != settings["starts"] or len(delta) == 0 or delta.shape != y.shape or y.shape != weights.shape:
        raise ValueError("Unregistered starts or invalid training problem")
    # Validate the same objective boundary before performing the scalar search.
    Objective(sparse.csr_matrix(np.ones((len(y), 1))), delta, y, weights, 0., loss, settings["batch_rows"])
    search = settings["intercept_search"]
    evaluations = 0

    def value(z):
        nonlocal evaluations
        evaluations += 1
        losses = row_loss_gradient(np.full_like(delta, z, dtype=np.float64), delta, y, loss)[0]
        return float(np.dot(weights, losses))

    grid = np.linspace(Z_MIN, Z_MAX, search["grid_points"])
    values = [value(z) for z in grid]
    candidates = [(values[i], float(z)) for i, z in enumerate(grid)]
    refinements = []
    for i in range(1, len(grid) - 1):
        if values[i] <= values[i - 1] and values[i] <= values[i + 1] and (values[i] < values[i - 1] or values[i] < values[i + 1]):
            fit = minimize_scalar(value, bounds=(grid[i - 1], grid[i + 1]), method="bounded", options={"xatol": search["xatol"], "maxiter": search["maxiter"]})
            candidates.append((float(fit.fun), float(fit.x)))
            refinements.append({"success": bool(fit.success), "evaluations": int(fit.nfev), "intercept": float(fit.x), "loss": float(fit.fun)})
    candidates.append((value(0.), 0.))
    reference, optimum = min(candidates, key=lambda pair: (pair[0], pair[1]))
    positive = delta[delta > 0]
    median = float(np.median(positive)) if len(positive) else None
    margin = settings["start_interior_margin"]
    lower, upper = Z_MIN + margin, Z_MAX - margin
    median_z = float(np.clip(np.log2(median), lower, upper)) if median is not None else 0.
    optimum_z = float(np.clip(optimum, lower, upper))
    return {"loss": loss, "training_signature": training_signature(delta, y, weights), "rows": len(y), "reference_objective": reference, "reference_intercept": optimum, "positive_lag_count": len(positive), "positive_median_lag_days": median, "all_zero_lag_policy": "use canonical one-day start; half-life is unidentifiable", "initial_intercepts": {"zero": 0., "training_positive_median_lag": median_z, "training_intercept_search": optimum_z}, "search": {**search, "evaluations": evaluations, "refinements": refinements}, "selection_data": "training only; no validation or test access"}


def saturation(z, delta, weights) -> dict:
    _, _, raw = predict_z(z, delta)
    masks = {"probability_lower": raw <= EPS, "probability_upper": raw >= 1 - EPS, "half_life_lower": z <= Z_MIN, "half_life_upper": z >= Z_MAX, "zero_lag": delta == 0}
    return {name: {"rows": int(mask.sum()), "fraction": float(mask.mean()), "user_weight": float(np.sum(weights[mask]))} for name, mask in masks.items()}


def single_start(objective: Objective, x, delta, weights, initial: np.ndarray, name: str, settings: dict, bounds: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    options = {"maxiter": settings["max_iterations"], "maxfun": 15000, "ftol": settings["ftol"], "gtol": settings["gtol"], "maxls": settings["maxls"], "maxcor": settings["maxcor"]}
    initial_value = objective(initial)[0]
    if bounds is None:
        lower, upper, box = -20., 20., [(-20., 20.)] * x.shape[1]
    else:
        if bounds.shape != (x.shape[1], 2) or np.any(bounds[:, 0] > bounds[:, 1]) or np.any(initial < bounds[:, 0]) or np.any(initial > bounds[:, 1]):
            raise ValueError("Coefficient bounds do not fit the problem or exclude the start")
        lower, upper, box = bounds[:, 0], bounds[:, 1], [(float(a), float(b)) for a, b in bounds]
    result = minimize(objective, initial, jac=True, method="L-BFGS-B", bounds=box, options=options)
    value, gradient = objective(result.x)
    projected = gradient.copy()
    projected[(result.x <= lower) & (gradient > 0)] = 0
    projected[(result.x >= upper) & (gradient < 0)] = 0
    penalty = objective.regularization / 2 * float(np.dot(result.x[1:], result.x[1:]))
    status = {"success": bool(result.success), "status": int(result.status), "message": str(result.message), "iterations": int(result.nit), "function_evaluations": int(result.nfev), "objective": value, "data_loss": value - penalty, "regularization_penalty": penalty, "gradient_l2": float(np.linalg.norm(gradient)), "projected_gradient_inf": float(np.max(np.abs(projected))), "options": options, "coefficient_bounds": [-20, 20], "initialization": name, "initial_intercept": float(initial[0]), "initial_objective": initial_value, "loss": objective.loss, "saturation": saturation(np.asarray(x @ result.x), delta, weights)}
    return result.x, status


def accept_fit(status: dict, reference: float, controls_passed: bool, settings: dict) -> tuple[bool, list[str]]:
    reasons = []
    if not status["success"]:
        reasons.append("selected start did not converge")
    if not controls_passed:
        reasons.append("plateau or identifiable-data recovery control failed")
    if not np.isfinite(status["objective"]) or status["objective"] > reference + settings["acceptance"]["reference_objective_tolerance"]:
        reasons.append("training objective is worse than the known intercept-only reference")
    return not reasons, reasons


def _run_starts(x, delta, y, weights, regularization, loss, settings, plan, bounds=None):
    if plan["loss"] != loss or plan["training_signature"] != training_signature(delta, y, weights):
        raise ValueError("Start plan does not belong to these training targets, lags and weights")
    objective = Objective(x, delta, y, weights, regularization, loss, settings["batch_rows"])
    records, coefficients = [], []
    for name in STARTS:
        initial = np.zeros(x.shape[1], dtype=np.float64)
        initial[0] = plan["initial_intercepts"][name]
        theta, status = single_start(objective, x, delta, weights, initial, name, settings, bounds)
        records.append({**status, "coefficients": theta.tolist()})
        coefficients.append(theta)
    selected = min(range(len(records)), key=lambda i: (records[i]["objective"], i))
    return coefficients[selected], records, selected


@lru_cache(maxsize=8)
def _acceptance_controls(serialized_settings: str) -> dict:
    settings = json.loads(serialized_settings)
    report = {}
    for loss in ("log_loss", "squared"):
        x = sparse.csr_matrix(np.ones((1, 1), dtype=np.float64))
        delta, y, weights = np.array([30.]), np.array([.5]), np.array([1.])
        plan = make_start_plan(delta, y, weights, loss, settings)
        _, records, selected = _run_starts(x, delta, y, weights, 1e-6, loss, settings, plan)
        literal_accepted, reasons = accept_fit(records[0], plan["reference_objective"], True, settings)
        recovered = records[selected]["objective"]
        optimum = float(np.log(2)) if loss == "log_loss" else 0.
        plateau_passed = not literal_accepted and records[0]["success"] and records[0]["iterations"] == 0 and abs(recovered - optimum) < settings["acceptance"]["plateau_loss_tolerance"]
        rng = np.random.Generator(np.random.PCG64(31415))
        dense = np.column_stack([np.ones(2048), np.sqrt(1 + rng.integers(0, 17, 2048)), np.sqrt(1 + rng.integers(0, 9, 2048))])
        true = np.array([4.5, .3, -.2])
        lag = rng.uniform(10., 80., 2048)
        target = predict_z(dense @ true, lag)[0]
        sx = sparse.csr_matrix(dense, dtype=np.float64)
        sw = np.full(2048, 1 / 2048)
        sp = make_start_plan(lag, target, sw, loss, settings)
        fitted, synthetic_records, si = _run_starts(sx, lag, target, sw, 1e-6, loss, settings, sp)
        coefficient_error = float(np.max(np.abs(fitted - true)))
        synthetic_passed = bool(synthetic_records[si]["success"] and np.linalg.matrix_rank(dense) == 3 and coefficient_error < settings["acceptance"]["identifiable_coefficient_tolerance"])
        report[loss] = {"plateau": {"passed": bool(plateau_passed), "literal_zero_solver_success": records[0]["success"], "literal_zero_iterations": records[0]["iterations"], "literal_zero_loss": records[0]["objective"], "literal_zero_accepted": literal_accepted, "rejection_reasons": reasons, "approved_loss": recovered, "optimum_loss": optimum, "selected_start": STARTS[selected]}, "identifiable": {"passed": synthetic_passed, "seed": 31415, "rows": 2048, "design_rank": 3, "known_coefficients": true.tolist(), "fitted_coefficients": fitted.tolist(), "maximum_coefficient_error": coefficient_error, "tolerance_strict": settings["acceptance"]["identifiable_coefficient_tolerance"]}}
    return {"passed": all(value[k]["passed"] for value in report.values() for k in ("plateau", "identifiable")), "controls": report, "test_rows_used": 0, "solver_success_alone_is_acceptance": False}


def acceptance_controls(settings: dict) -> dict:
    return _acceptance_controls(json.dumps(settings, sort_keys=True))


def multistart_fit(x, delta, y, weights, regularization, loss, settings, plan=None, bounds=None):
    controls = acceptance_controls(settings)
    plan = make_start_plan(delta, y, weights, loss, settings) if plan is None else plan
    theta, records, selected = _run_starts(x, delta, y, weights, regularization, loss, settings, plan, bounds)
    accepted, reasons = accept_fit(records[selected], plan["reference_objective"], controls["passed"], settings)
    status = {key: value for key, value in records[selected].items() if key != "coefficients"}
    status.update({"accepted": accepted, "acceptance_reasons": reasons, "acceptance_controls_sha256": digest(controls), "training_reference_objective": plan["reference_objective"], "selected_start": STARTS[selected], "start_selection": "lowest penalized training objective; exact ties prefer registered start order", "starts": records, "total_iterations": sum(r["iterations"] for r in records), "total_function_evaluations": sum(r["function_evaluations"] for r in records), "initialization": "deterministic multistart"})
    return theta, status
