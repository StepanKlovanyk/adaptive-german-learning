"""Descriptive validation-only loss attribution; never model selection or inference."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

QUANTILES = (0., .01, .05, .1, .25, .5, .75, .9, .95, .99, 1.)


def _distribution(values, weights) -> dict:
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    positions = np.minimum(np.searchsorted(cumulative, np.asarray(QUANTILES) * cumulative[-1], side="left"), len(order) - 1)
    return {"equal_user_weighted_mean": float(np.dot(weights, values) / weights.sum()), "row_mean": float(np.mean(values)), "weighted_ecdf_quantiles": {str(q): float(values[order[i]]) for q, i in zip(QUANTILES, positions, strict=True)}, "row_quantiles_linear": {str(q): float(v) for q, v in zip(QUANTILES, np.quantile(values, QUANTILES, method="linear"), strict=True)}}


def validation_profile(table: pl.DataFrame, constant: pl.DataFrame) -> dict:
    if table.height == 0 or table["split"].unique().to_list() != ["validation"] or constant["split"].unique().to_list() != ["validation"]:
        raise PermissionError("Loss attribution accepts validation predictions only")
    for column in ("trace_id", "user_id", "y", "weight", "session_seen", "session_correct"):
        if not table[column].equals(constant[column]):
            raise ValueError("Diagnostic prediction identities/targets/weights differ")
    y, p, raw, weights = (table[c].to_numpy() for c in ("y", "p", "retention_raw", "weight"))
    baseline = constant["p"].to_numpy()
    if any(not np.isfinite(a).all() for a in (y, p, raw, weights, baseline)) or np.any(weights <= 0) or not np.isclose(weights.sum(), 1., atol=1e-12, rtol=0) or np.any((y < 0) | (y > 1)) or np.any((p < 1e-6) | (p > 1 - 1e-6)) or np.any((raw < 0) | (raw > 1)) or np.any((baseline < 1e-6) | (baseline > 1 - 1e-6)) or (table["session_seen"] <= 0).any():
        raise ValueError("Diagnostic inputs must preserve finite modern prediction bounds and user weights")
    if not np.array_equal(p, np.clip(raw, 1e-6, 1 - 1e-6)):
        raise ValueError("Stored clipped probabilities disagree with raw retention")
    success_loss = -y * np.log(p)
    failure_loss = -(1 - y) * np.log1p(-p)
    losses = success_loss + failure_loss
    constant_losses = -y * np.log(baseline) - (1 - y) * np.log1p(-baseline)
    total = float(np.dot(weights, losses))
    constant_total = float(np.dot(weights, constant_losses))

    def contribution(mask):
        mass = float(weights[mask].sum())
        loss = float(np.dot(weights[mask], losses[mask]))
        base_loss = float(np.dot(weights[mask], constant_losses[mask]))
        return {"rows": int(mask.sum()), "row_fraction": float(mask.mean()), "user_weight": mass, "mean_p_conditional": float(np.dot(weights[mask], p[mask]) / mass) if mass else None, "observed_recall_conditional": float(np.dot(weights[mask], y[mask]) / mass) if mass else None, "primary_log_loss_contribution": loss, "primary_log_loss_share": loss / total if total else None, "constant_loss_contribution_same_rows": base_loss, "excess_loss_contribution_vs_constant": loss - base_loss, "success_term_contribution": float(np.dot(weights[mask], success_loss[mask])), "failure_term_contribution": float(np.dot(weights[mask], failure_loss[mask]))}

    bands = {"p_below_0_5": contribution(p < .5), "p_0_5_through_0_99": contribution((p >= .5) & (p <= .99)), "p_above_0_99": contribution(p > .99)}
    if abs(sum(v["primary_log_loss_contribution"] for v in bands.values()) - total) > 1e-12:
        raise ValueError("Diagnostic loss partition does not reconstruct primary validation loss")
    lower, upper = raw <= 1e-6, raw >= 1 - 1e-6
    clip = contribution(lower | upper)
    remaining = total - clip["primary_log_loss_contribution"]
    trials = table["session_seen"].to_numpy()
    return {"rows": table.height, "users": table["user_id"].n_unique(), "probabilities": _distribution(p, weights), "observed_session_fractions": _distribution(y, weights), "observed_trial_recall": float(table["session_correct"].sum() / trials.sum()), "trial_weighted_mean_p": float(np.dot(trials, p) / trials.sum()), "all_correct_row_fraction": float(np.mean(y == 1)), "all_correct_user_weight": float(weights[y == 1].sum()), "primary_validation_log_loss": total, "constant_validation_log_loss": constant_total, "excess_log_loss_vs_constant": total - constant_total, "success_term_contribution": float(np.dot(weights, success_loss)), "failure_term_contribution": float(np.dot(weights, failure_loss)), "bands": bands, "literal_probability_clips": {"lower": contribution(lower), "upper": contribution(upper), "union": clip, "non_clipped_loss_contribution": remaining, "non_clipped_contribution_alone_exceeds_full_constant_loss": remaining > constant_total, "interpretation": "Non-clipped contribution is part of the unchanged score, not a rescored model or row exclusion. If it exceeds full constant loss, literal probability-bound rows cannot explain the entire gap."}}


def validation_loss_report(directory: Path, models: list[str]) -> dict:
    constant = pl.read_parquet(directory / "models/constant/validation.parquet")
    reports = {model: validation_profile(pl.read_parquet(directory / "models" / model / "validation.parquet"), constant) for model in models}
    return {"scope": "validation-only descriptive diagnosis; no test access, model change or decision classification", "weighting": "primary equal-user weights; separate row/trial summaries are explicitly labeled", "quantile_method": "weighted inverse empirical CDF, first cumulative mass >= q; row quantiles use linear interpolation", "probability_bands": "p<0.5; 0.5<=p<=0.99; p>0.99", "clip_policy": "literal raw retention <=1e-6 or >=1-1e-6; no new clipping threshold", "selection_eligibility": "none; computed after all selections and refits", "ece_policy": "descriptive only; no percentile-bootstrap population-calibration claim", "models": reports, "test_scores": "not_run", "decision_classification": "not_run"}
