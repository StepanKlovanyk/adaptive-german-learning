"""Frozen E1 cluster statistics. Calibration is descriptive, never a veto."""
from __future__ import annotations

import numpy as np
import polars as pl
from scipy import sparse

from delearn.experiments.metrics import paired_user_resamples, trial_auc


def interval(point: float, draws: np.ndarray) -> dict:
    if not np.isfinite(draws).all():
        return {"estimate": point, "ci95": None, "undefined_replicates": int((~np.isfinite(draws)).sum()), "reason": "No support in one or more user resamples; no replicates dropped."}
    return {"estimate": float(point), "ci95": np.quantile(draws, [.025, .975], method="linear").tolist()}


def user_means(users: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels, codes, counts = np.unique(users, return_inverse=True, return_counts=True)
    means = np.column_stack([np.bincount(codes, weights=values[:, j], minlength=len(labels)) / counts for j in range(values.shape[1])])
    return labels, codes, means


def resample_counts(n: int, seed: int, resamples: int) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed))
    return np.stack([np.bincount(rng.integers(0, n, size=n), minlength=n) for _ in range(resamples)])


def auc_bootstrap(p, positive, negative, codes, multiplicity) -> np.ndarray:
    """Exact tied-score user sufficient statistics; no row-level resampling."""
    _, group = np.unique(p, return_inverse=True)
    shape = (multiplicity.shape[1], int(group.max()) + 1)
    a = sparse.csr_matrix((positive.astype(float), (codes, group)), shape=shape)
    b = sparse.csr_matrix((negative.astype(float), (codes, group)), shape=shape)
    result = np.empty(len(multiplicity))
    for start in range(0, len(multiplicity), 16):
        counts = multiplicity[start:start + 16]
        pos, neg = (a.T @ counts.T).T, (b.T @ counts.T).T
        denominator = pos.sum(axis=1) * neg.sum(axis=1)
        numerator = np.sum(pos * (np.cumsum(neg, axis=1) - neg / 2), axis=1)
        result[start:start + len(counts)] = np.divide(numerator, denominator, out=np.full(len(counts), np.nan), where=denominator != 0)
    return result


def calibration(y, p, codes, bins) -> dict:
    counts = np.bincount(codes)
    w = 1 / (len(counts) * counts[codes])
    group = np.minimum(np.searchsorted(bins, p, side="right") - 1, len(bins) - 2)
    rows, ece = [], 0.
    for b in range(len(bins) - 1):
        mask = group == b
        mass = float(w[mask].sum())
        residual = float(np.dot(w[mask], y[mask] - p[mask]) / mass) if mass else None
        ece += mass * abs(residual) if mass else 0.
        rows.append({"lower": bins[b], "upper": bins[b + 1], "row_count": int(mask.sum()), "user_count": int(len(np.unique(codes[mask]))), "user_normalized_row_mass": mass, "empty": not bool(mask.any()), "signed_residual_y_minus_p": residual, "mean_y": float(np.dot(w[mask], y[mask]) / mass) if mass else None, "mean_p": float(np.dot(w[mask], p[mask]) / mass) if mass else None})
    return {"ece": ece, "descriptive_only": True, "ci95": None, "bins": rows}


def score_models(rows: pl.DataFrame, probabilities: dict[str, np.ndarray], seed: int, resamples: int, bins: list[float], *, include_auc: bool = True) -> tuple[dict, dict[str, np.ndarray], np.ndarray]:
    y = rows["y"].to_numpy()
    positive = rows["session_correct"].to_numpy()
    trials = rows["session_seen"].to_numpy()
    users = rows["user_id"].to_numpy()
    labels, codes = np.unique(users, return_inverse=True)
    counts = np.bincount(codes)
    draws = resample_counts(len(labels), seed, resamples)
    result, losses = {}, {}
    for name, p in probabilities.items():
        ll = -y * np.log(p) - (1 - y) * np.log1p(-p)
        additive = np.column_stack([ll, np.abs(y - p), (y - p) ** 2])
        _, _, means = user_means(users, additive)
        losses[name] = means[:, 0]
        sums = means * counts[:, None]
        model = {}
        for j, metric in enumerate(("log_loss", "mae", "soft_target_brier")):
            model["user_macro_" + metric] = interval(means[:, j].mean(), draws @ means[:, j] / len(labels))
            model["row_micro_" + metric] = interval(additive[:, j].mean(), draws @ sums[:, j] / (draws @ counts))
            trial_sums = np.bincount(codes, weights=additive[:, j] * trials, minlength=len(labels))
            trial_counts = np.bincount(codes, weights=trials, minlength=len(labels))
            model["trial_weighted_" + metric] = interval(float(np.dot(additive[:, j], trials) / trials.sum()), (draws @ trial_sums) / (draws @ trial_counts))
        if include_auc:
            for metric, mask in (("trial_weighted_auc", np.ones(len(y), dtype=bool)), ("single_trial_auc", trials == 1)):
                point = trial_auc(p[mask], positive[mask], (trials - positive)[mask])
                model[metric] = {"estimate": None, "ci95": None, "reason": "No support for both classes."} if point is None else interval(point, auc_bootstrap(p[mask], positive[mask], (trials - positive)[mask], codes[mask], draws))
        model["user_weighted_ece"] = calibration(y, p, codes, bins)
        model["support"] = {"users": len(labels), "rows": len(y), "trials": int(trials.sum()), "single_trial_rows": int((trials == 1).sum())}
        result[name] = model
    return result, losses, labels


def influence(values: np.ndarray) -> dict:
    n = len(values)
    magnitude = np.sort(np.abs(values))
    total = magnitude.sum()
    return {"sample_sd": float(np.std(values, ddof=1)) if n > 1 else None, "range": [float(values.min()), float(values.max())], "quantiles": dict(zip(("0", ".01", ".025", ".25", ".5", ".75", ".975", ".99", "1"), np.quantile(values, [0, .01, .025, .25, .5, .75, .975, .99, 1], method="linear").tolist(), strict=True)), "zero_difference_fraction": float(np.mean(values == 0)), "maximum_absolute_leave_one_user_out_mean_change": float(np.max(np.abs(values - values.mean())) / (n - 1)) if n > 1 else None, "top_one_percent_absolute_difference_share": float(magnitude[-max(1, int(np.ceil(n * .01))):].sum() / total) if total else 0.}


def contrasts(losses: dict[str, np.ndarray], pairs: list[tuple[str, str]], seed: int, resamples: int) -> tuple[dict, np.ndarray, np.ndarray]:
    differences = np.column_stack([losses[a] - losses[b] for a, b in pairs])
    draws = paired_user_resamples(differences, seed, resamples)
    report = {}
    for j, (a, b) in enumerate(pairs):
        key = a + " - " + b
        report[key] = {**interval(differences[:, j].mean(), draws[:, j]), "metric": "user_macro_log_loss", "better": "negative", "role": "primary" if (a, b) == ("hlr_history", "hlr_lex") else "guardrail" if a == "hlr_lex" and b in {"constant", "leitner"} else "exploratory", "influence": influence(differences[:, j])}
    return report, differences, draws


def development_stress() -> dict:
    """Pre-result diagnostics only: show why percentile coverage is conditional.

    A rare-user population has difference .001 with mass 1438/1439 and -1.438
    with mass 1/1439, hence exactly zero population mean. A realized panel with
    no rare users has an entirely positive empirical-bootstrap interval.
    This known limitation does not create a new inference veto or estimator.
    """
    n = 1439
    omitted = np.full((n, 1), .001)
    boot = paired_user_resamples(omitted, 860281, 5000)
    rare = np.full((n, 1), .001)
    rare[-1, 0] = -1.438
    supported = paired_user_resamples(rare, 860281, 5000)
    symmetric = np.array([-.01, .01] * 32)[:, None]
    symmetric_boot = paired_user_resamples(symmetric, 860281, 5000)
    return {"test_rows_used": 0, "changes_decision": False, "rare_user_null": {"population_mean": 0., "population_rare_mass": 1 / n, "panel_size": n, "probability_no_rare_user": (1 - 1 / n) ** n, "no_rare_panel_ci95": np.quantile(boot[:, 0], [.025, .975], method="linear").tolist(), "one_rare_panel_ci95": np.quantile(supported[:, 0], [.025, .975], method="linear").tolist(), "interpretation": "A valid population null can be excluded when a rare user type is missing from empirical support; 5000 resamples do not guarantee tail coverage."}, "symmetric_null": {"mean": 0., "ci95": np.quantile(symmetric_boot[:, 0], [.025, .975], method="linear").tolist()}, "identical_prediction_ci": [0., 0.]}


def save_reliability_plot(path, metrics: dict) -> None:
    """Fixed-bin descriptive means; marker area shows user-normalized mass."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = 2
    figure, axes = plt.subplots(int(np.ceil(len(metrics) / columns)), columns, figsize=(10, 3 * int(np.ceil(len(metrics) / columns))), squeeze=False)
    for axis, (name, model) in zip(axes.flat, metrics.items()):
        bins = [b for b in model["user_weighted_ece"]["bins"] if not b["empty"]]
        axis.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1)
        axis.scatter([b["mean_p"] for b in bins], [b["mean_y"] for b in bins], s=[15 + 250 * b["user_normalized_row_mass"] for b in bins])
        axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted recall", ylabel="Observed session fraction", title=name)
    for axis in list(axes.flat)[len(metrics):]:
        axis.set_visible(False)
    figure.suptitle("Descriptive calibration; fixed bins, equal-user row weights")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
