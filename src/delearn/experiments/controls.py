"""Fixed development sanity controls; their parameters never enter selection."""
from __future__ import annotations

import numpy as np
import polars as pl
from scipy import sparse

from delearn.experiments.optimization import optimize
from delearn.experiments.metrics import paired_user_resamples, trial_auc
from delearn.knowledge.history import family_indices
from delearn.knowledge.hlr import log_losses, predict_z


def arithmetic_controls() -> dict:
    scores = np.array([.2, .7, .7, .9])
    successes, failures = np.array([1, 2, 0, 3]), np.array([3, 1, 2, 0])
    expanded_positive = np.repeat(scores, successes)
    expanded_negative = np.repeat(scores, failures)
    literal = float(np.mean((expanded_positive[:, None] > expanded_negative[None, :]) + .5 * (expanded_positive[:, None] == expanded_negative[None, :])))
    compressed = trial_auc(scores, successes, failures)
    if compressed is None or abs(literal - compressed) > 1e-12:
        raise ValueError("Trial-mass AUC differs from literal binary expansion")
    samples = paired_user_resamples(np.zeros((32, 2)), 860281, 5000)
    interval = np.quantile(samples, [.025, .975], axis=0, method="linear")
    if np.any(samples != 0) or np.any(interval != 0):
        raise ValueError("Identical predictions do not produce an exact zero interval")
    return {"auc_literal": literal, "auc_mass": compressed, "auc_difference": abs(literal - compressed), "identical_prediction_ci": interval.tolist(), "bootstrap_seed": 860281, "bootstrap_resamples": 5000}


def synthetic_recovery(settings: dict) -> dict:
    rng = np.random.Generator(np.random.PCG64(31415))
    x = sparse.csr_matrix(np.column_stack([np.ones(2048), np.sqrt(1 + rng.integers(0, 17, 2048)), np.sqrt(1 + rng.integers(0, 9, 2048))]), dtype=np.float64)
    true = np.array([.2, .5, -.3])
    delta = rng.uniform(.05, 4, 2048)
    y = predict_z(np.asarray(x @ true), delta)[0]
    rows = pl.DataFrame({"delta_days": delta[:1024], "y": y[:1024], "weight": np.full(1024, 1 / 1024)})
    theta, status = optimize(x[:1024], rows, 1e-6, "log_loss", settings)
    p = predict_z(np.asarray(x[1024:] @ theta), delta[1024:])[0]
    error = float(np.mean(np.abs(p - y[1024:])))
    if not status["accepted"] or error >= .002:
        raise ValueError("Known-parameter synthetic predictions were not recovered")
    return {"seed": 31415, "rows": 2048, "training_rows": 1024, "synthetic_validation_rows": 1024, "known_coefficients": true.tolist(), "fitted_coefficients": theta.tolist(), "validation_prediction_mae": error, "prediction_mae_tolerance_strict": .002, "optimizer": status}


def development_controls(train_x, training, validation_x, validation, vocabulary: dict, settings: dict) -> dict:
    def subset(x, rows):
        selected = sorted(rows["user_id"].unique().to_list())[:32]
        positions = np.flatnonzero(rows["user_id"].is_in(selected).to_numpy())
        selected_rows = rows.filter(pl.col("user_id").is_in(selected)).with_columns((1 / (pl.lit(len(selected), dtype=pl.Int64) * pl.len().over("user_id").cast(pl.Int64))).alias("weight"))
        return x[positions], selected_rows
    tx, tr = subset(train_x, training)
    vx, va = subset(validation_x, validation)
    rng = np.random.Generator(np.random.PCG64(2718))
    edges = np.array([1 / 24, 1., 7., 30.])
    shuffled_rows = []
    for rows in (tr, va):
        y = rows["y"].to_numpy().copy()
        strata = np.searchsorted(edges, rows["delta_days"].to_numpy(), side="right")
        for stratum in range(5):
            positions = np.flatnonzero(strata == stratum)
            y[positions] = rng.permutation(y[positions])
        shuffled_rows.append(rows.with_columns(pl.Series("y", y)))
    results = {}
    for label, (train_rows, validation_rows) in {"original": (tr, va), "shuffled": tuple(shuffled_rows)}.items():
        losses = {}
        for model in ("hlr_counts", "hlr_history"):
            indices = family_indices(vocabulary, model)
            theta, status = optimize(tx[:, indices], train_rows, .01, "log_loss", settings)
            if not status["accepted"]:
                raise ValueError("Fixed development control did not converge")
            p = predict_z(np.asarray(vx[:, indices] @ theta), validation_rows["delta_days"].to_numpy())[0]
            losses[model] = log_losses(validation_rows["y"].to_numpy(), p)
        by_user = validation_rows.select("user_id").with_columns(pl.Series("difference", losses["hlr_history"] - losses["hlr_counts"])).group_by("user_id").agg(pl.col("difference").mean()).sort("user_id")
        differences = by_user["difference"].to_numpy()[:, None]
        samples = paired_user_resamples(differences, 860281, 5000)
        interval = np.quantile(samples[:, 0], [.025, .975], method="linear")
        results[label] = {"validation_log_loss": {model: float(np.dot(validation_rows["weight"].to_numpy(), value)) for model, value in losses.items()}, "history_minus_counts": float(differences.mean()), "development_only_interval": interval.tolist(), "users": len(differences)}
    if min(results["shuffled"]["validation_log_loss"].values()) < .05:
        raise ValueError("Near-perfect shuffled-target predictions are a leakage alarm")
    return {"status": "passed", "arithmetic": arithmetic_controls(), "synthetic_recovery": synthetic_recovery(settings), "shuffled_targets": {"seed": 2718, "strata_lower_edges_days": [0., *edges.tolist()], "last_stratum": "30 days and above", "train_users": 32, "validation_users": 32, "regularization_fixed_not_tuned": .01, "results": results, "interpretation": "A development diagnostic, not a test contrast or selection criterion; coarse lag strata can preserve residual association."}, "selection_eligibility": "none: all control coefficients discarded", "test_rows_used": 0}
