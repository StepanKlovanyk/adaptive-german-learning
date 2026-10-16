"""Second E1 metric/CI implementation; deliberately imports no metric helpers."""
from __future__ import annotations

import math

import numpy as np
import polars as pl


def recompute(table: pl.DataFrame, models: list[str], pairs: list[tuple[str, str]], seed: int, resamples: int) -> dict:
    """Read saved predictions, scalar logarithms, fsum reductions, scalar draws.

    The only common inputs are loaded data and registered constants. Percentiles
    are independently interpolated rather than calling the production helper.
    """
    users = sorted(set(table["user_id"]))
    positions = {u: i for i, u in enumerate(users)}
    by_user = [[] for _ in users]
    for row in table.select("user_id", "session_correct", "session_seen", *models).iter_rows():
        user, correct, seen, *predictions = row
        if seen <= 0 or not 0 <= correct <= seen:
            raise ValueError("Independent target check failed")
        y = correct / seen
        value = []
        for p in predictions:
            if not math.isfinite(p) or not 1e-6 <= p <= 1 - 1e-6:
                raise ValueError("Independent probability check failed")
            value.append(-y * math.log(p) - (1 - y) * math.log1p(-p))
        by_user[positions[user]].append(value)
    means = np.array([[math.fsum(row[j] for row in group) / len(group) for j in range(len(models))] for group in by_user])
    differences = np.array([[row[models.index(a)] - row[models.index(b)] for a, b in pairs] for row in means])
    rng = np.random.Generator(np.random.PCG64(seed))
    boot = np.empty((resamples, len(pairs)))
    for r in range(resamples):
        indices = rng.integers(0, len(users), size=len(users))
        boot[r] = np.add.reduce(differences[indices], axis=0) / len(users)
    intervals = []
    for j in range(len(pairs)):
        ordered = sorted(boot[:, j].tolist())
        endpoints = []
        for q in (.025, .975):
            position = q * (resamples - 1)
            lo = math.floor(position)
            hi = math.ceil(position)
            endpoints.append(ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo))
        intervals.append(endpoints)
    return {"users": users, "per_user_losses": means, "differences": differences, "bootstrap": boot, "ci95": np.array(intervals)}
