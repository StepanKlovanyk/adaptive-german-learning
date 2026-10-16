"""Registered maps and scoring for the exploratory post hoc calibration analysis."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

from delearn.experiments.evaluation_metrics import calibration, interval
from delearn.experiments.metrics import paired_user_resamples
from delearn.repro import ROOT, load_json, sha256

PROTOCOL = ROOT / "experiments/e1/calibration_protocol.json"
PROTOCOL_SHA256 = "1b0543628e3a6b169e777969808854824d54551aa253ea43c2b98e37ee49b38b"
EPS = 1e-6


def checked_protocol(path: Path = PROTOCOL) -> dict:
    if sha256(path) != PROTOCOL_SHA256:
        raise ValueError("Registered calibration protocol hash mismatch; an amendment is required")
    return load_json(path)


def assign_folds(users: np.ndarray, protocol: dict) -> np.ndarray:
    spec = protocol["validation_cv"]
    ordered = sorted(set(users.tolist()), key=lambda u: (hashlib.sha256((spec["seed_namespace"] + u).encode("utf-8")).hexdigest(), u))
    mapping = {user: rank % spec["folds"] for rank, user in enumerate(ordered)}
    return np.array([mapping[u] for u in users], dtype=np.int64)


def apply_map(p: np.ndarray, method: str, parameter: float) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    if not np.isfinite(p).all() or not np.isfinite(parameter) or parameter <= 0:
        raise ValueError("Calibration needs finite probabilities and a positive parameter")
    if method == "temperature":
        result = expit(parameter * logit(p))
    elif method == "half_life_power":
        result = np.exp(parameter * np.log(p))
    else:
        raise ValueError("Unregistered calibrator")
    return np.clip(result, EPS, 1 - EPS)


def fit_map(p: np.ndarray, target: np.ndarray, users: np.ndarray, method: str, protocol: dict) -> dict:
    if method not in protocol["calibrators"]["candidates"]:
        raise ValueError("Unregistered calibrator")
    if not len(p) or p.shape != target.shape or p.shape != users.shape or not np.isfinite(target).all() or np.any((target < 0) | (target > 1)):
        raise ValueError("Invalid calibration fitting data")
    labels, codes, counts = np.unique(users, return_inverse=True, return_counts=True)
    weights = 1 / (len(labels) * counts[codes])

    def objective(log_parameter):
        mapped = apply_map(p, method, float(np.exp(log_parameter)))
        return float(np.dot(weights, -target * np.log(mapped) - (1 - target) * np.log1p(-mapped)))

    spec = protocol["calibrators"]["numerics"]
    lower, upper = spec["log_parameter_bounds"]
    solution = minimize_scalar(objective, bounds=(lower, upper), method="bounded", options={"xatol": 1e-12, "maxiter": 1000})
    if not solution.success or not np.isfinite(solution.fun):
        raise ValueError("Calibration optimizer failed")
    candidates = [0., float(lower), float(upper), float(solution.x)]
    values = [objective(x) for x in candidates]
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite calibration objective")
    selected = min(range(len(values)), key=lambda i: (values[i], i))
    log_parameter = candidates[selected]
    parameter = float(np.exp(log_parameter))
    return {"analysis": "post hoc calibration analysis", "exploratory": True, "method": method, "parameter": parameter, "temperature": 1 / parameter if method == "temperature" else None, "log_parameter": log_parameter, "at_boundary": log_parameter in (lower, upper), "training_objective": values[selected], "optimizer_success": True, "function_evaluations": int(solution.nfev), "training_users": len(labels), "training_rows": len(p)}


def cross_validated(table: pl.DataFrame, protocol: dict) -> tuple[pl.DataFrame, list[dict]]:
    users, target = table["user_id"].to_numpy(), table["target"].to_numpy()
    folds = assign_folds(users, protocol)
    result, fits = table.with_columns(pl.Series("validation_fold", folds)), []
    for method in protocol["calibrators"]["candidates"]:
        for model in protocol["models"]:
            p = table["raw__" + model].to_numpy()
            output = np.full(len(p), np.nan)
            for fold in range(protocol["validation_cv"]["folds"]):
                held_out = folds == fold
                if not held_out.any() or not (~held_out).any():
                    raise ValueError("Empty calibration fold")
                fit = fit_map(p[~held_out], target[~held_out], users[~held_out], method, protocol)
                fits.append({**fit, "model": model, "held_out_fold": fold})
                output[held_out] = apply_map(p[held_out], method, fit["parameter"])
            if not np.isfinite(output).all():
                raise ValueError("Incomplete out-of-fold predictions")
            result = result.with_columns(pl.Series(method + "__" + model, output))
    return result, fits


def score_schema(protocol: dict) -> tuple[list[str], list[tuple[str, str]]]:
    names = ["raw__" + m for m in protocol["models"]]
    pairs = []
    for method in protocol["calibrators"]["candidates"]:
        for model in protocol["models"]:
            name = method + "__" + model
            names.append(name)
            pairs.extend([(name, "raw__constant"), (name, "raw__" + model)])
        pairs.append((method + "__hlr_history", method + "__hlr_lex"))
    # The constant model has identical comparison denominators; retain one key.
    return names, list(dict.fromkeys(pairs))


def score(table: pl.DataFrame, protocol: dict) -> tuple[dict, dict[str, np.ndarray]]:
    names, pairs = score_schema(protocol)
    users, codes, counts = np.unique(table["user_id"].to_numpy(), return_inverse=True, return_counts=True)
    y = table["target"].to_numpy()
    means, descriptive = [], {}
    for name in names:
        p = table[name].to_numpy()
        values = np.column_stack([-y * np.log(p) - (1 - y) * np.log1p(-p), np.abs(y - p)])
        means.append(np.column_stack([np.bincount(codes, weights=values[:, j]) / counts for j in range(2)]))
        descriptive[name] = calibration(y, p, codes, [i / 10 for i in range(11)])
    levels = np.stack(means, axis=1)  # user, model, metric
    differences = np.stack([levels[:, names.index(a)] - levels[:, names.index(b)] for a, b in pairs], axis=1)
    combined = np.concatenate([levels, differences], axis=1).reshape(len(users), -1)
    spec = protocol["bootstrap"]
    draws = paired_user_resamples(combined, spec["seed"], spec["resamples"]).reshape(spec["resamples"], len(names) + len(pairs), 2)
    points = combined.mean(axis=0).reshape(len(names) + len(pairs), 2)
    models, comparisons = {}, {}
    for i, name in enumerate(names):
        models[name] = {metric: interval(points[i, j], draws[:, i, j]) for j, metric in enumerate(("log_loss", "mae"))}
        models[name]["ece_descriptive"] = descriptive[name]
    for k, (a, b) in enumerate(pairs):
        i = len(names) + k
        comparisons[a + " - " + b] = {metric: interval(points[i, j], draws[:, i, j]) for j, metric in enumerate(("log_loss", "mae"))}
    arrays = {"users": users.astype(str), "levels": levels, "differences": differences, "bootstrap": draws, "points": points, "ci95": np.quantile(draws, [.025, .975], axis=0, method="linear")}
    return {"analysis": "post hoc calibration analysis", "exploratory": True, "users": len(users), "rows": len(y), "models": models, "contrasts": comparisons, "bootstrap": spec, "decision_language": protocol["decision_language"]}, arrays
