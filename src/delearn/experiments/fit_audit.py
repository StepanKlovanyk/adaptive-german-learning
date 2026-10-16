"""Independent full-training checks of recorded starts and clipping diagnostics."""
import math

import numpy as np

from delearn.repro import digest


def audit_training_fit(status, x, rows, regularization, loss, settings, plan, controls) -> dict:
    delta, y, weights = (rows[c].to_numpy() for c in ("delta_days", "y", "weight"))
    if status["acceptance_controls_sha256"] != digest(controls) or not controls["passed"]:
        raise ValueError("Fit acceptance controls are missing, changed or failed")
    if [r["initialization"] for r in status["starts"]] != settings["starts"]:
        raise ValueError("Start budget changed")
    expected_options = {"maxiter": settings["max_iterations"], "maxfun": 15000, "ftol": settings["ftol"], "gtol": settings["gtol"], "maxls": settings["maxls"], "maxcor": settings["maxcor"]}
    lower_z, upper_z = math.log2(15 / 1440), math.log2(274.)
    max_objective_error, max_mass_error, max_gradient_error = 0., 0., 0.
    values = []
    for record in status["starts"]:
        theta = np.asarray(record["coefficients"], dtype=np.float64)
        if theta.shape != (x.shape[1],) or not np.isfinite(theta).all() or np.any(np.abs(theta) > 20) or record["options"] != expected_options:
            raise ValueError("Start coefficients or numerical budget differ")
        if record["initial_intercept"] != plan["initial_intercepts"][record["initialization"]]:
            raise ValueError("Start did not use its registered training-only intercept")
        z = np.asarray(x @ theta)
        h = np.exp2(np.minimum(np.maximum(z, lower_z), upper_z))
        a = math.log(2) * delta / h
        raw = np.exp(-a)
        p = np.minimum(np.maximum(raw, 1e-6), 1 - 1e-6)
        losses = -y * np.log(p) - (1 - y) * np.log1p(-p) if loss == "log_loss" else (y - p) ** 2
        penalty = regularization / 2 * float(np.sum(theta[1:] ** 2))
        objective = float(np.sum(weights * losses)) + penalty
        error = max(abs(objective - record["objective"]), abs(float(np.sum(weights * losses)) - record["data_loss"]), abs(penalty - record["regularization_penalty"]))
        max_objective_error = max(max_objective_error, error)
        if error > 1e-12:
            raise ValueError("Independently recomputed training objective differs")
        values.append(objective)
        active = (z > lower_z) & (z < upper_z) & (raw > 1e-6) & (raw < 1 - 1e-6) & (delta > 0)
        derivative = np.zeros(len(delta), dtype=np.float64)
        if loss == "log_loss":
            derivative[active] = math.log(2) * a[active] * (p[active] - y[active]) / -np.expm1(-a[active])
        else:
            derivative[active] = 2 * (p[active] - y[active]) * math.log(2) * a[active] * raw[active]
        gradient = np.asarray(x.T @ (weights * derivative)).ravel()
        gradient[1:] += regularization * theta[1:]
        gradient_error = abs(float(np.linalg.norm(gradient)) - record["gradient_l2"])
        max_gradient_error = max(max_gradient_error, gradient_error)
        if gradient_error > 1e-10:
            raise ValueError("Independently recomputed training gradient norm differs")
        masks = {"probability_lower": raw <= 1e-6, "probability_upper": raw >= 1 - 1e-6, "half_life_lower": z <= lower_z, "half_life_upper": z >= upper_z, "zero_lag": delta == 0}
        for name, mask in masks.items():
            saved = record["saturation"][name]
            error = max(abs(float(np.mean(mask)) - saved["fraction"]), abs(float(np.sum(weights[mask])) - saved["user_weight"]))
            max_mass_error = max(max_mass_error, error)
            if int(mask.sum()) != saved["rows"] or error > 1e-12:
                raise ValueError("Independent saturation counts/fractions/user weights differ")
    selected = min(range(len(status["starts"])), key=lambda i: (status["starts"][i]["objective"], i))
    chosen = status["starts"][selected]
    if status["selected_start"] != chosen["initialization"] or abs(status["objective"] - min(values)) > 1e-12 or status["success"] != chosen["success"] or status["saturation"] != chosen["saturation"]:
        raise ValueError("Start was not selected solely by training objective")
    accepted = bool(chosen["success"] and controls["passed"] and chosen["objective"] <= plan["reference_objective"] + settings["acceptance"]["reference_objective_tolerance"])
    if status["accepted"] != accepted or status["training_reference_objective"] != plan["reference_objective"]:
        raise ValueError("Fit acceptance gate differs from the registered rule")
    return {"starts": len(status["starts"]), "accepted": accepted, "maximum_objective_error": max_objective_error, "maximum_saturation_mass_error": max_mass_error, "maximum_gradient_norm_error": max_gradient_error}
