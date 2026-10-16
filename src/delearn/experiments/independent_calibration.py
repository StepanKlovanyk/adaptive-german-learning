"""Independent scalar loss/MAE/CI check for the post hoc calibration analysis.

No imports from production calibration or metric modules are permitted here.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import polars as pl


def recompute(path: Path, names: list[str], pairs: list[tuple[str, str]], seed: int, resamples: int) -> dict:
    table = pl.read_parquet(path)
    users = sorted(set(table["user_id"]))
    positions = {u: i for i, u in enumerate(users)}
    grouped = [[] for _ in users]
    for user, y, *probabilities in table.select("user_id", "target", *names).iter_rows():
        if not math.isfinite(y) or not 0 <= y <= 1:
            raise ValueError("Independent target validation failed")
        row = []
        for p in probabilities:
            if not math.isfinite(p) or not 1e-6 <= p <= 1 - 1e-6:
                raise ValueError("Independent probability validation failed")
            row.append((-y * math.log(p) - (1 - y) * math.log1p(-p), abs(y - p)))
        grouped[positions[user]].append(row)
    levels = np.array([[[math.fsum(row[j][metric] for row in group) / len(group) for metric in range(2)] for j in range(len(names))] for group in grouped])
    differences = np.array([[values[names.index(a)] - values[names.index(b)] for a, b in pairs] for values in levels])
    combined = np.concatenate([levels, differences], axis=1)
    points = np.array([[math.fsum(combined[:, j, k]) / len(users) for k in range(2)] for j in range(combined.shape[1])])
    draws = np.empty((resamples, combined.shape[1], 2))
    rng = np.random.Generator(np.random.PCG64(seed))
    for replicate in range(resamples):
        indices = rng.integers(0, len(users), size=len(users))
        draws[replicate] = np.add.reduce(combined[indices], axis=0) / len(users)
    bounds = np.empty((2, combined.shape[1], 2))
    for j in range(combined.shape[1]):
        for k in range(2):
            ordered = sorted(draws[:, j, k].tolist())
            for endpoint, q in enumerate((.025, .975)):
                position = q * (resamples - 1)
                low, high = math.floor(position), math.ceil(position)
                bounds[endpoint, j, k] = ordered[low] + (ordered[high] - ordered[low]) * (position - low)
    return {"users": np.array(users), "levels": levels, "differences": differences, "bootstrap": draws, "points": points, "ci95": bounds}
