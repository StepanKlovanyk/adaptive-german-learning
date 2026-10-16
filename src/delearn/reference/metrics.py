"""Independent reporting diagnostics; never used to fit the reference model."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, spearmanr


def raw_correlation(x: np.ndarray, y: np.ndarray) -> float:
    a, b = x - np.mean(x), y - np.mean(y)
    denominator = np.sqrt(np.dot(a, a) * np.dot(b, b))
    if not denominator > 0:
        raise ValueError("Correlation requires nonconstant inputs")
    return float(np.dot(a, b) / denominator)


def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    if set(np.unique(labels)) != {0., 1.}:
        raise ValueError("Binary AUC needs both binary classes")
    positive = labels == 1
    n1, n0 = int(positive.sum()), int((~positive).sum())
    return float((rankdata(scores)[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def diagnostics(y: np.ndarray, p: np.ndarray, h: np.ndarray, hh: np.ndarray) -> dict:
    if len(y) == 0 or not all(np.isfinite(a).all() for a in (y, p, h, hh)):
        raise ValueError("Metrics require nonempty finite saved predictions")
    return {"mae": float(np.mean(np.abs(y - p))), "reference_cor_raw_p": raw_correlation(y, p), "reference_cor_raw_h": raw_correlation(h, hh), "diagnostic_spearman_h": float(spearmanr(h, hh).statistic)}


def serialized_diagnostics(y: np.ndarray, p: np.ndarray, h: np.ndarray, hh: np.ndarray) -> dict:
    # Matches the source four-decimal output followed by the published R recipe's
    # round(p) labels. This is not trial-weighted AUC or a modern E1 metric.
    labels = np.rint(y)
    ascending = binary_auc(labels, p)
    forward = np.median(p[labels == 0]) <= np.median(p[labels == 1])
    return {"serialized_mae": float(np.mean(np.abs(y - p))), "r_recipe_session_auc": ascending if forward else 1 - ascending, "r_recipe_direction": "<" if forward else ">", "r_recipe_label_rule": "round(serialized p_recall), ties to even", "serialized_spearman_h": float(spearmanr(h, hh).statistic)}
