"""Replay a bounded exploratory comparison of frozen recall representations.

Run ``python -m experiments.supplementary.representation --help``. All data
locations and SHA-256 anchors are explicit CLI inputs. The provenance input is
an authenticated retained numerical-verification receipt, with ``inputs``
(digest/byte-count objects), ``bootstrap`` settings, ``authentication`` counts,
``fit_verification.records`` and ``replay_max_abs_error``. Its input labels are
opaque: they are never treated as paths or retained in the output. The receipt
must bind the parameter, row-order and saved-prediction bytes and all 121
training/evaluation stage counts. Original-source joins, folds and numerical
fit diagnostics are verified again here, rather than trusted from the receipt.
No supplied Python is imported, no original model is fitted, and no learner
identifiers or row-level predictions are written to the aggregate report.

These exposed validation/test outcomes support conditional predictive
comparisons only. They cannot establish a causal history effect, first-attempt
recall accuracy, instructional benefit, or a fresh confirmatory result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
from typing import Any

# Set before importing NumPy/SciPy in the standalone reproducibility command.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import polars as pl
import scipy
from scipy.optimize import minimize_scalar
from scipy.special import expit

EPS = 1e-6
RIDGE = 1e-6
SEED = 240219
REPS = 5000
PROTOCOL_SHA256 = "1b0543628e3a6b169e777969808854824d54551aa253ea43c2b98e37ee49b38b"
MODELS = [
    "original_constant", "raw_history", "raw_lex", "fit_constant",
    "temperature_history", "temperature_lex", "platt_history", "beta_history",
    "beta_lex", "isotonic_history", "lag_only", "beta_lag_history",
    "beta_lag_lex", "shuffled_beta_lag_history",
]
PRIMARY = [
    ("beta_lag_history", "lag_only"),
    ("beta_lag_history", "beta_history"),
    ("beta_lag_history", "beta_lag_lex"),
]
BREAK_MINUTES = [0, 1, 60, 1440, 10080, 43200, 394560]
METHOD = {
    "input_output_clip": [EPS, 1 - EPS],
    "weighting": "equal users; equal rows within each user; no session-size weights",
    "target": "session_correct / session_seen",
    "spline": {"break_minutes": BREAK_MINUTES, "degree": 3, "omit_first_basis": True},
    "ridge_nonintercept": RIDGE,
    "coefficient_bounds": [-30.0, 30.0],
    "nonnegative_coordinates": "Platt slope; both beta coordinates",
    "temperature_log_inverse_bounds": [-6.0, 6.0],
    "negative_control_seed": 981723,
    "negative_control_bins_days": [0, 1 / 1440, 1 / 24, 1, 7, 30],
    "bootstrap": {"generator": "PCG64", "seed": SEED, "replicates": REPS,
                  "user_order": "ascending row-order user_hash", "quantile": "linear"},
    "primary_family_size": 3,
    "primary_validation_upper_bound_below": -0.002,
    "conditional_fixed_fit_intervals": True,
}


def require(condition: bool, message: str) -> None:
    """Boundary/invariant checks remain active under Python's optimization flag."""
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    def reject_constant(value: str) -> None:
        raise ValueError("Nonfinite JSON number: " + value)
    value = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject_constant)
    require(isinstance(value, dict), "Expected a JSON object")
    return value


def authenticate(path: Path, expected: str, role: str) -> dict[str, Any]:
    require(isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected) is not None,
            "Invalid SHA-256 anchor for " + role)
    actual = sha256(path)
    require(actual == expected, "SHA-256 mismatch for " + role)
    return {"sha256": actual, "bytes": Path(path).stat().st_size}


def user_weights(users: np.ndarray) -> np.ndarray:
    users = np.asarray(users)
    require(users.ndim == 1 and len(users) > 0, "Expected a nonempty user vector")
    _, inverse, count = np.unique(users, return_inverse=True, return_counts=True)
    return 1.0 / (len(count) * count[inverse])


def spline(days: np.ndarray) -> np.ndarray:
    """Cubic Cox-de Boor basis on clipped log-minutes, first basis omitted."""
    days = np.asarray(days, dtype=np.float64)
    require(days.ndim == 1 and np.isfinite(days).all() and np.all(days >= 0),
            "Lag must be a finite nonnegative vector")
    breaks = np.log1p(BREAK_MINUTES)
    knots = np.r_[np.repeat(breaks[0], 4), breaks[1:-1], np.repeat(breaks[-1], 4)]
    x = np.clip(np.log1p(days * 1440), breaks[0], breaks[-1])
    basis = ((x[:, None] >= knots[:-1]) & (x[:, None] < knots[1:])).astype(float)
    for degree in range(1, 4):
        width = len(knots) - degree - 1
        following = np.zeros((len(x), width))
        for j in range(width):
            left = knots[j + degree] - knots[j]
            right = knots[j + degree + 1] - knots[j + 1]
            if left:
                following[:, j] += (x - knots[j]) / left * basis[:, j]
            if right:
                following[:, j] += (knots[j + degree + 1] - x) / right * basis[:, j + 1]
        basis = following
    basis[x == breaks[-1], -1] = 1.0
    require(np.all(abs(basis.sum(axis=1) - 1) < 1e-14), "Spline partition of unity failed")
    return basis[:, 1:]


def matrix(name: str, p: np.ndarray, age: np.ndarray) -> np.ndarray:
    require(name in MODELS[6:] and name != "isotonic_history", "Unknown smooth model")
    if name == "lag_only":
        return np.column_stack([np.ones(len(p)), age])
    if name == "platt_history":
        return np.column_stack([np.ones(len(p)), np.log(p) - np.log1p(-p)])
    columns = [np.ones(len(p)), np.log(p), -np.log1p(-p)]
    if "lag" in name:
        columns.extend(age.T)
    return np.column_stack(columns)


def shuffled(p: np.ndarray, days: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed))
    result = p.copy()
    category = np.searchsorted(METHOD["negative_control_bins_days"], days, side="left")
    for group in range(7):
        members = np.flatnonzero(category == group)
        result[members] = p[rng.permutation(members)]
    return result


def scalar_ce(y: float, p: float) -> float:
    q = min(1 - EPS, max(EPS, float(p)))
    return -float(y) * math.log(q) - (1 - float(y)) * math.log1p(-q)


def pava(p: np.ndarray, y: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted PAVA with exact-score tie aggregation, independent of sklearn."""
    order = np.argsort(p, kind="stable")
    px, yy, ww = p[order], y[order], weights[order]
    unique, begin = np.unique(px, return_index=True)
    mass = np.add.reduceat(ww, begin)
    total = np.add.reduceat(ww * yy, begin)
    blocks = []
    for i in range(len(unique)):
        blocks.append([i, i + 1, float(mass[i]), float(total[i])])
        while len(blocks) > 1 and blocks[-2][3] / blocks[-2][2] > blocks[-1][3] / blocks[-1][2]:
            a, b = blocks[-2:]
            blocks[-2:] = [[a[0], b[1], a[2] + b[2], a[3] + b[3]]]
    values = np.empty(len(unique))
    for left, right, weight, target in blocks:
        values[left:right] = np.clip(target / weight, EPS, 1 - EPS)
    return unique, values


def isotonic_knots(knots: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Keep both ends of each constant block, matching piecewise-linear evaluation.
    if len(values) == 1:
        return knots, values
    keep = np.r_[True, (np.diff(values)[:-1] != 0) | (np.diff(values)[1:] != 0), True]
    return knots[keep], values[keep]


def quantile(draws: np.ndarray, probability: float) -> float:
    ordered = sorted(map(float, draws))
    require(len(ordered) > 0 and 0 <= probability <= 1, "Invalid quantile inputs")
    location = (len(ordered) - 1) * probability
    lower, upper = math.floor(location), math.ceil(location)
    return ordered[lower] + (location - lower) * (ordered[upper] - ordered[lower])


def assign_folds(users: np.ndarray, validation: np.ndarray, namespace: str) -> np.ndarray:
    ranked = sorted(set(users[validation]),
                    key=lambda user: (hashlib.sha256((namespace + user).encode()).hexdigest(), user))
    by_user = {user: rank % 10 for rank, user in enumerate(ranked)}
    return np.array([by_user[user] if is_validation else -1
                     for user, is_validation in zip(users, validation)], dtype=np.int64)


def stage_masks(validation: np.ndarray, folds: np.ndarray):
    for fold in range(10):
        yield f"fold_{fold}", validation & (folds != fold), validation & (folds == fold), fold
    yield "all_validation_to_seen_test", validation, ~validation, 10


def panel_signature(mask: np.ndarray, users: np.ndarray) -> dict[str, Any]:
    """No identifiers are retained: bind ordered positions and sorted user groups."""
    population = np.unique(users[mask])
    positions = np.flatnonzero(mask).astype("<u8")
    groups = json.dumps(population.tolist(), ensure_ascii=True, separators=(",", ":")).encode()
    return {"rows": int(mask.sum()), "users": len(population),
            "row_positions_sha256": hashlib.sha256(positions.tobytes()).hexdigest(),
            "groups_sha256": hashlib.sha256(groups).hexdigest()}


def validate_provenance(provenance: dict[str, Any], bindings: dict[str, str],
                        validation: np.ndarray, folds: np.ndarray, users: np.ndarray) -> None:
    digests = provenance_digests(provenance)
    require(all(value in digests for value in bindings.values()), "Parameter provenance input bindings mismatch")
    bootstrap = provenance["bootstrap"]
    require(bootstrap["generator"] == "PCG64" and bootstrap["seed"] == SEED
            and bootstrap["replicates"] == REPS and bootstrap["conditional"] is True
            and "ascending" in bootstrap["order"] and "user_hash" in bootstrap["order"],
            "Parameter provenance bootstrap mismatch")
    require(math.isfinite(provenance["replay_max_abs_error"])
            and 0 <= provenance["replay_max_abs_error"] < 1e-10, "Unverified parameter provenance")
    require(provenance["authentication"]["rows"] == len(users)
            and provenance["authentication"]["group_bijection"] == len(np.unique(users)),
            "Parameter provenance population mismatch")
    records = provenance["fit_verification"]["records"]
    require(len(records) == 121, "Parameter provenance fit count mismatch")
    declared = {(record["stage"], record["model"]): record for record in records}
    require(len(declared) == 121, "Duplicate parameter provenance fit record")
    for name, training, evaluation, _ in stage_masks(validation, folds):
        require(set(users[training]).isdisjoint(set(users[evaluation])), "Calibration user overlap")
        for model in MODELS[3:]:
            require((name, model) in declared, "Missing parameter provenance fit record")
            record = declared[(name, model)]
            require(record["train_rows"] == int(training.sum())
                    and record["evaluation_rows"] == int(evaluation.sum())
                    and record["user_overlap"] == 0, "Parameter provenance split alignment mismatch")


def provenance_digests(provenance: dict[str, Any]) -> set[str]:
    inputs = provenance["inputs"]
    require(isinstance(inputs, dict) and len(inputs) > 0, "Missing parameter provenance input hashes")
    digests = set()
    for entry in inputs.values():
        require(isinstance(entry, dict) and isinstance(entry["sha256"], str)
                and re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) is not None,
                "Invalid parameter provenance input hash")
        require(isinstance(entry["bytes"], int) and entry["bytes"] > 0, "Invalid provenance input size")
        digests.add(entry["sha256"])
    return digests


def source_tables(runs: Path, protocol_path: Path, provenance: dict[str, Any],
                  records: dict[str, Any]) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Authenticate original saved predictions directly, before any scoring."""
    digests = provenance_digests(provenance)

    def anchor(role: str, path: Path, expected: str | None = None) -> None:
        if expected is None:
            expected = sha256(path)
            require(expected in digests, "Source not authenticated by provenance: " + role)
        records[role] = authenticate(path, expected, role)

    anchor("calibration_protocol", protocol_path, PROTOCOL_SHA256)
    protocol = read_json(protocol_path)
    spec = protocol["inputs"]
    fit_root = runs / "e1-fit-cap5000"
    test_root = runs / "e1-test-cap5000-final"
    anchor("fit_freeze", fit_root / "freeze.json", spec["fit_freeze_sha256"])
    anchor("test_result", test_root / "result.json", spec["test_result_sha256"])
    require(read_json(test_root / "result.json")["decision"]["classification"] == "D",
            "Unexpected original classification")
    anchor("test_predictions", test_root / "predictions.parquet", spec["test_predictions_sha256"])
    validation = None
    metadata_names = ["trace_id", "user_id", "split", "delta_days", "y", "session_seen", "session_correct"]
    for model in protocol["models"]:
        path = fit_root / "models" / model / "validation.parquet"
        anchor("validation__" + model, path, spec["validation_predictions_sha256"][model])
        table = pl.read_parquet(path).sort("trace_id")
        metadata = table.select(metadata_names)
        if validation is None:
            validation = metadata
        else:
            require(validation.select(metadata_names).equals(metadata), "Original validation metadata mismatch")
        validation = validation.with_columns(table["p"].alias("p_" + model))
    require(validation is not None, "No validation predictions")
    validation = validation.rename({"trace_id": "source_row_id", "y": "target"})
    test = pl.read_parquet(test_root / "predictions.parquet").sort("source_row_id")
    test = test.select("source_row_id", "user_id", "split", "delta_days", "y", "session_seen",
                       "session_correct", *protocol["models"])
    test = test.rename({"y": "target", **{model: "p_" + model for model in protocol["models"]}})
    own = pl.concat([test, validation])
    require(set(test["split"]) == {"test"} and set(validation["split"]) == {"validation"},
            "Original split labels mismatch")
    feature_root = runs / "e1-german-data-cap5000"
    anchor("feature_manifest", feature_root / "features.json")
    feature_spec = read_json(feature_root / "features.json")
    train_path = feature_root / "train/rows.parquet"
    anchor("training_rows", train_path, feature_spec["files"]["train/rows.parquet"])
    train = pl.read_parquet(train_path, columns=["user_id", "y"])
    train_users = train["user_id"].to_numpy()
    train_y = train["y"].to_numpy()
    require(np.isfinite(train_y).all() and np.all((train_y >= 0) & (train_y <= 1)), "Invalid training targets")
    training_constant = float(np.dot(user_weights(train_users), train_y))
    require(set(train_users).isdisjoint(set(own["user_id"])), "Training/evaluation user overlap")
    require(set(test["user_id"]).isdisjoint(set(validation["user_id"])), "Validation/test user overlap")
    require(np.max(abs(own["p_constant"].to_numpy() - training_constant)) < 1e-13,
            "Original constant does not equal the training equal-user mean")
    for model in ["hlr_history", "hlr_lex"]:
        root = fit_root / "models" / model
        anchor(model + "__metadata", root / "model.json")
        metadata = read_json(root / "model.json")
        for key, filename in [("coefficients_sha256", "coefficients.npy"),
                              ("feature_indices_sha256", "feature_indices.npy")]:
            anchor(model + "__" + filename, root / filename, metadata[key])
    return own, {"training_rows": len(train), "training_users": len(np.unique(train_users)),
                 "original_constant_from_training_rows": training_constant,
                 "fold_namespace": protocol["validation_cv"]["seed_namespace"]}


def validate_rows(own: pl.DataFrame, ordered: pl.DataFrame, namespace: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    require(len(own) == len(ordered) == 284772, "Frozen evaluation row count mismatch")
    require(np.array_equal(ordered["trace_row_id"].to_numpy(), np.arange(len(ordered))),
            "Row-order identifiers must be sequential")
    columns = ["split", "delta_days", "target", "session_seen"] + [c for c in own.columns if c.startswith("p_")]
    for column in columns:
        require(np.array_equal(own[column].to_numpy(), ordered[column].to_numpy()),
                "Saved original prediction agreement failed: " + column)
    groups = pl.DataFrame({"original": own["user_id"], "ordered": ordered["user_hash"]}).unique()
    require(groups["original"].n_unique() == groups["ordered"].n_unique() == len(groups) == 2877,
            "Row-order user grouping is not a bijection")
    y = own["target"].to_numpy()
    seen = own["session_seen"].to_numpy()
    correct = own["session_correct"].to_numpy()
    days = own["delta_days"].to_numpy()
    require(np.isfinite(y).all() and np.all((y >= 0) & (y <= 1)), "Invalid session target")
    require(np.all(seen > 0) and np.all(seen == np.floor(seen)), "Invalid session count")
    require(np.all((correct >= 0) & (correct <= seen)) and np.all(correct == np.floor(correct)),
            "Invalid correct count")
    require(np.array_equal(y, correct / seen), "Target differs from session fraction")
    require(np.isfinite(days).all() and np.all(days >= 0), "Invalid evaluation lag")
    for column in [c for c in own.columns if c.startswith("p_")]:
        p = own[column].to_numpy()
        require(np.isfinite(p).all() and np.all((p >= 0) & (p <= 1)), "Invalid raw prediction")
    validation = own["split"].to_numpy() == "validation"
    folds = assign_folds(own["user_id"].to_numpy(), validation, namespace)
    require(np.array_equal(folds, ordered["validation_fold"].to_numpy()), "Original-user fold reconstruction mismatch")
    for name, mask, expected_rows, expected_users in [
        ("validation", validation, 141861, 1438), ("test", ~validation, 142911, 1439),
    ]:
        require(int(mask.sum()) == expected_rows and len(np.unique(own["user_id"].to_numpy()[mask])) == expected_users,
                "Frozen population mismatch: " + name)
    return validation, folds, {"rows": len(own), "group_bijection": len(groups),
                                "numeric_source_agreement_exact": True,
                                "source_order_and_folds_exact": True,
                                "original_partitions_disjoint": True}


def verify_parameter_record(record: dict[str, Any], model: str, ptrain: np.ndarray,
                            peval: np.ndarray, target: np.ndarray, weights: np.ndarray,
                            age_train: np.ndarray, age_eval: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    mean = float(np.dot(weights, target))
    expected_kind = ("constant" if model == "fit_constant" else "temperature" if model.startswith("temperature")
                     else "isotonic" if model == "isotonic_history" else "smooth")
    require(record["kind"] == expected_kind, "Wrong parameter kind: " + model)
    check: dict[str, Any] = {}
    if expected_kind == "constant":
        require(math.isfinite(record["mean"]) and abs(mean - record["mean"]) < 1e-14,
                "Fitted constant differs from training users")
        forecast = np.full(len(peval), mean)
        check["constant_verified_from_fitting_users"] = True
    elif expected_kind == "temperature":
        log_alpha = record["log_inverse_temperature"]
        require(math.isfinite(log_alpha) and -6 <= log_alpha <= 6, "Invalid temperature parameter")
        logits = np.log(ptrain / (1 - ptrain))

        def criterion(alpha: float) -> float:
            q = np.clip(expit(alpha * logits), EPS, 1 - EPS)
            return float(np.dot(weights, -target * np.log(q) - (1 - target) * np.log1p(-q)))

        fit = minimize_scalar(criterion, bounds=(math.exp(-6), math.exp(6)), method="bounded",
                              options={"xatol": 1e-12})
        alpha = math.exp(log_alpha)
        optimum = min(criterion(fit.x), criterion(math.exp(-6)), criterion(math.exp(6)), criterion(1.0))
        gap = criterion(alpha) - optimum
        require(fit.success and abs(gap) < 1e-10, "Temperature independent optimum mismatch")
        require(math.isfinite(record["objective"]) and abs(criterion(alpha) - record["objective"]) < 1e-10,
                "Temperature objective mismatch")
        check["independent_minimum_objective_gap"] = gap
        forecast = expit(alpha * np.log(peval / (1 - peval)))
    elif expected_kind == "isotonic":
        x, y = np.asarray(record["x"], dtype=float), np.asarray(record["y"], dtype=float)
        require(x.ndim == y.ndim == 1 and len(x) == len(y) and len(x) > 0,
                "Invalid isotonic parameter dimensions")
        require(np.isfinite(x).all() and np.isfinite(y).all() and np.all(np.diff(x) > 0)
                and np.all(np.diff(y) >= 0) and np.all((y >= EPS) & (y <= 1 - EPS)),
                "Invalid isotonic parameter values")
        knots, values = pava(ptrain, target, weights)
        difference = float(np.max(abs(np.interp(knots, x, y) - values)))
        require(difference < 1e-10, "Isotonic PAVA agreement failed")
        knots, values = isotonic_knots(knots, values)
        forecast = np.interp(peval, knots, values)
        require(np.max(abs(forecast - np.interp(peval, x, y))) < 1e-10,
                "Isotonic held-out interpolation mismatch")
        check["pava_training_prediction_max_abs_error"] = difference
    else:
        require(record["model"] == model, "Smooth parameter model mismatch")
        x = matrix(model, ptrain, age_train)
        theta = np.asarray(record["theta"], dtype=float)
        require(theta.shape == (x.shape[1],) and np.isfinite(theta).all(), "Invalid smooth parameter dimensions")
        z = x @ theta
        q = expit(z)
        objective = float(np.dot(weights, np.logaddexp(0, z) - target * z)
                          + RIDGE * np.dot(theta[1:], theta[1:]) / 2)
        gradient = x.T @ (weights * (q - target))
        gradient[1:] += RIDGE * theta[1:]
        lower = np.full(len(theta), -30.0)
        if model == "platt_history":
            lower[1] = 0
        elif model != "lag_only":
            lower[1:3] = 0
        require(np.all(theta >= lower - 1e-12) and np.all(theta <= 30 + 1e-12), "Coefficient bounds failed")
        projected = gradient.copy()
        projected[(theta <= lower + 1e-9) & (projected > 0)] = 0
        projected[(theta >= 30 - 1e-9) & (projected < 0)] = 0
        norm = float(max(abs(projected)))
        start = -mean * math.log(mean) - (1 - mean) * math.log1p(-mean)
        require(abs(objective - record["objective"]) < 1e-12, "Smooth objective mismatch")
        require(abs(start - record["constant_objective"]) < 1e-12, "Constant objective mismatch")
        require(objective <= start + 1e-7 and norm < 1e-5, "Smooth fit optimality failed")
        require(abs(norm - record["projected_gradient_inf"]) < 1e-10, "Projected gradient mismatch")
        require(record["accepted"] is True and (record["optimizer_success"] is True or norm < 1e-5),
                "Saved fit was not accepted")
        check.update(objective=objective, projected_gradient_inf=norm, convex_box_kkt_verified=True)
        forecast = expit(matrix(model, peval, age_eval) @ theta)
    require(np.isfinite(forecast).all(), "Nonfinite calibrated predictions")
    return np.clip(forecast, EPS, 1 - EPS), check


def reconstruct(own: pl.DataFrame, users: np.ndarray, validation: np.ndarray,
                folds: np.ndarray, parameters: dict[str, Any]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    days, target = own["delta_days"].to_numpy(), own["target"].to_numpy()
    ph = np.clip(own["p_hlr_history"].to_numpy(), EPS, 1 - EPS)
    lexical = np.clip(own["p_hlr_lex"].to_numpy(), EPS, 1 - EPS)
    age = spline(days)
    predictions = np.full((len(own), len(MODELS)), np.nan)
    predictions[:, :3] = np.column_stack([own["p_constant"].to_numpy(), ph, lexical])
    require(set(parameters) == {stage for stage, _, _, _ in stage_masks(validation, folds)},
            "Parameter stages mismatch")
    checks = []
    for stage, training, evaluation, index in stage_masks(validation, folds):
        require(set(users[training]).isdisjoint(set(users[evaluation])), "Calibration user overlap")
        require(set(parameters[stage]) == set(MODELS[3:]), "Parameter model set mismatch")
        weights = user_weights(users[training])
        for j, model in enumerate(MODELS[3:], start=3):
            record = parameters[stage][model]
            require(record["train_rows"] == int(training.sum()) and
                    record["train_users"] == len(np.unique(users[training])), "Parameter training population mismatch")
            p = lexical if model.endswith("_lex") else ph
            ptrain, peval = p[training], p[evaluation]
            if model.startswith("shuffled"):
                ptrain = shuffled(ptrain, days[training], 981723 + 2 * index)
                peval = shuffled(peval, days[evaluation], 981724 + 2 * index)
            forecast, check = verify_parameter_record(record, model, ptrain, peval, target[training], weights,
                                                      age[training], age[evaluation])
            predictions[evaluation, j] = forecast
            checks.append({"stage": stage, "model": model, "train_rows": int(training.sum()),
                           "evaluation_rows": int(evaluation.sum()), "user_overlap": 0, **check})
        print(stage + " parameter checks passed", flush=True)
    require(np.isfinite(predictions).all(), "Incomplete prediction reconstruction")
    return predictions, checks


def saved_prediction_agreement(path: Path, predictions: np.ndarray) -> float:
    with np.load(path, allow_pickle=False) as saved:
        require(saved["models"].tolist() == MODELS, "Saved prediction model order mismatch")
        require(np.array_equal(saved["trace_row_id"], np.arange(len(predictions))), "Saved prediction row order mismatch")
        reference = saved["predictions"]
        require(reference.shape == predictions.shape and np.isfinite(reference).all(), "Invalid saved prediction matrix")
        error = float(np.max(abs(predictions - reference)))
    require(error < 1e-10, "Saved prediction reconstruction mismatch")
    return error


def metric_vectors(y: np.ndarray, predictions: np.ndarray, users: np.ndarray) -> dict[str, np.ndarray]:
    population = np.unique(users)
    vectors = {metric: np.empty((len(population), predictions.shape[1])) for metric in ["log_loss", "mae", "brier"]}
    for i, user in enumerate(population):
        rows = np.flatnonzero(users == user)
        for j in range(predictions.shape[1]):
            vectors["log_loss"][i, j] = math.fsum(scalar_ce(y[r], predictions[r, j]) for r in rows) / len(rows)
            vectors["mae"][i, j] = math.fsum(abs(float(y[r]) - float(predictions[r, j])) for r in rows) / len(rows)
            vectors["brier"][i, j] = math.fsum((float(y[r]) - float(predictions[r, j])) ** 2 for r in rows) / len(rows)
    return vectors


def bootstrap_vectors(vectors: dict[str, np.ndarray], seed: int = SEED, replicates: int = REPS) -> dict[str, np.ndarray]:
    first = next(iter(vectors.values()))
    require(first.ndim == 2 and len(first) > 0 and replicates > 0, "Invalid bootstrap population")
    require(all(v.shape == first.shape and np.isfinite(v).all() for v in vectors.values()), "Invalid bootstrap metrics")
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = rng.integers(0, len(first), (replicates, len(first)))
    return {metric: np.column_stack([vector[:, j][draws].mean(axis=1) for j in range(vector.shape[1])])
            for metric, vector in vectors.items()}


def summarize(y: np.ndarray, predictions: np.ndarray, users: np.ndarray) -> dict[str, Any]:
    vectors = metric_vectors(y, predictions, users)
    bootstrap = bootstrap_vectors(vectors)
    population_size = len(np.unique(users))
    levels = {}
    for j, model in enumerate(MODELS):
        levels[model] = {metric: {"estimate": math.fsum(vector[:, j]) / population_size,
                                 "ci95": [quantile(bootstrap[metric][:, j], p) for p in [.025, .975]]}
                         for metric, vector in vectors.items()}
    comparisons = PRIMARY + [(model, "fit_constant") for model in MODELS if model != "fit_constant"]
    comparisons += [("beta_history", "temperature_history"), ("beta_history", "beta_lex"),
                    ("beta_lag_history", "shuffled_beta_lag_history"), ("raw_history", "raw_lex")]
    contrasts = {}
    for left, right in comparisons:
        a, b = MODELS.index(left), MODELS.index(right)
        contrasts[left + " - " + right] = {}
        for metric, vector in vectors.items():
            difference = vector[:, a] - vector[:, b]
            draws = bootstrap[metric][:, a] - bootstrap[metric][:, b]
            entry = {"estimate": math.fsum(difference) / population_size,
                     "ci95": [quantile(draws, p) for p in [.025, .975]]}
            if (left, right) in PRIMARY and metric == "log_loss":
                entry["family_ci"] = [quantile(draws, p) for p in [.05 / 6, 1 - .05 / 6]]
            contrasts[left + " - " + right][metric] = entry
    primary = {left + " - " + right: contrasts[left + " - " + right]["log_loss"]["family_ci"][1] < -.002
               for left, right in PRIMARY}
    clipped = np.clip(predictions, EPS, 1 - EPS)
    row_loss = -y[:, None] * np.log(clipped) - (1 - y[:, None]) * np.log1p(-clipped)
    return {"rows": len(y), "users": population_size, "levels": levels, "contrasts": contrasts,
            "family_practical_gate": primary,
            "row_weighted_log_loss": {model: float(row_loss[:, j].mean()) for j, model in enumerate(MODELS)}}


def execute(args: argparse.Namespace) -> dict[str, Any]:
    require(not args.out.exists(), "Refusing to overwrite an existing output")
    records = {"analysis_code": {"sha256": sha256(Path(__file__)), "bytes": Path(__file__).stat().st_size}}
    bindings = {"parameters": args.parameters_sha256, "row_order": args.row_order_sha256,
                "saved_predictions": args.saved_predictions_sha256}
    for role, path, digest in [("provenance", args.provenance, args.provenance_sha256),
                               ("parameters", args.parameters, args.parameters_sha256),
                               ("row_order", args.row_order, args.row_order_sha256),
                               ("saved_predictions", args.saved_predictions, args.saved_predictions_sha256)]:
        records[role] = authenticate(path, digest, role)
    provenance = read_json(args.provenance)
    require(all(value in provenance_digests(provenance) for value in bindings.values()),
            "Parameter provenance input bindings mismatch")
    own, source_check = source_tables(args.original_runs, args.protocol, provenance, records)
    ordered = pl.read_parquet(args.row_order) if args.row_order.suffix == ".parquet" else pl.read_csv(args.row_order)
    validation, folds, row_check = validate_rows(own, ordered, source_check.pop("fold_namespace"))
    users = ordered["user_hash"].to_numpy()
    validate_provenance(provenance, bindings, validation, folds, users)
    predictions, checks = reconstruct(own, users, validation, folds, read_json(args.parameters))
    replay_error = saved_prediction_agreement(args.saved_predictions, predictions)
    target, days, seen = own["target"].to_numpy(), own["delta_days"].to_numpy(), own["session_seen"].to_numpy()
    splits = {}
    for name, mask in [("validation", validation), ("test", ~validation)]:
        splits[name] = summarize(target[mask], predictions[mask], users[mask])
        splits[name].update(zero_lag_rows=int(np.sum(days[mask] == 0)),
                            lag_above_274_days_rows=int(np.sum(days[mask] > 274)),
                            session_seen_above_one_rows=int(np.sum(seen[mask] > 1)),
                            fractional_target_rows=int(np.sum((target[mask] != 0) & (target[mask] != 1))))
        print(name + " metrics and paired intervals reconstructed", flush=True)
    primary_validation = splits["validation"]["family_practical_gate"]
    test_contrasts = splits["test"]["contrasts"]
    q2 = all(primary_validation[a + " - " + b] for a, b in PRIMARY[:2]) and all(
        test_contrasts[a + " - " + b]["log_loss"]["ci95"][1] <= 0 for a, b in PRIMARY[:2])
    result = {
        "schema_version": "1.0", "analysis": "exploratory_saved_representations",
        "status": "authenticated saved-parameter reconstruction with independent numerical checks",
        "software": {"python": platform.python_version(), "numpy": np.__version__, "polars": pl.__version__, "scipy": scipy.__version__},
        "thread_settings": {name: os.environ[name] for name in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"]},
        "inputs": records, "method": METHOD, "model_order": MODELS,
        "bootstrap": {"generator": "PCG64", "seed": SEED, "replicates": REPS,
                      "order": "ascending row-order user_hash", "conditional": True, "quantile": "linear"},
        "split_signatures": {name: {"training": panel_signature(training, users),
                                    "evaluation": panel_signature(evaluation, users)}
                             for name, training, evaluation, _ in stage_masks(validation, folds)},
        "authentication": {**source_check, **row_check, "parameter_provenance_and_split_alignment_verified": True,
                           "raw_predictions_match_original_saved_outputs": True},
        "replay_max_abs_error": replay_error,
        "fit_verification": {"records": checks, "smooth": 77, "temperature": 22, "isotonic": 11, "constant": 11,
                             "scope": "Saved smooth coefficients checked by objective and projected gradient; temperatures independently optimized; isotonic independently fitted; constants independently computed. No original HLR refit."},
        "splits": splits,
        "decision": {"all_three_primary_family_gates_failed": not any(primary_validation.values()),
                     "history_probability_and_lag_practical_claim": q2,
                     "history_over_lexical_practical_claim": primary_validation["beta_lag_history - beta_lag_lex"],
                     "original_classification": "D unchanged", "new_outcomes": False},
        "limits": [
            "The test outcomes were already exposed. This is an exploratory comparison, not fresh confirmation.",
            "Session fractions do not identify ordered first-attempt recall outcomes.",
            "Intervals condition on frozen fits, folds and empirical users. They omit fitting, original selection and research-choice uncertainty.",
            "Validation-user calibration separation does not undo earlier HLR selection on validation.",
            "Matching a response link and lag does not isolate a causal effect of history or individual morphology features.",
            "Saved-artifact authentication does not rerun original HLR fitting or establish historical execution chronology.",
            "Predictive contrasts establish neither instructional benefit nor a replacement learner model or scheduling policy.",
        ],
    }
    # Detect concurrent input changes before producing a successful report.
    final_records: dict[str, Any] = {}
    for role, path in [("analysis_code", Path(__file__)), ("provenance", args.provenance), ("parameters", args.parameters),
                       ("row_order", args.row_order), ("saved_predictions", args.saved_predictions)]:
        authenticate(path, records[role]["sha256"], role)
    source_tables(args.original_runs, args.protocol, provenance, final_records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--original-runs", type=Path, required=True, help="Original frozen run directory")
    command.add_argument("--protocol", type=Path,
                         default=Path(__file__).resolve().parents[1] / "e1/calibration_protocol.json")
    for name in ["parameters", "row-order", "saved-predictions", "provenance"]:
        command.add_argument("--" + name, type=Path, required=True)
        command.add_argument("--" + name + "-sha256", required=True, help="Trusted lowercase SHA-256 anchor")
    command.add_argument("--out", type=Path, required=True, help="New aggregate JSON output; never overwritten")
    return command


def main() -> None:
    args = parser().parse_args()
    result = execute(args)
    print(json.dumps({"passed": True, "replay_max_abs_error": result["replay_max_abs_error"],
                      "decision": result["decision"]}, indent=2))


if __name__ == "__main__":
    main()
