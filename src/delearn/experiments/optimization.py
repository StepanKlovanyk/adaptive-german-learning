"""Training-only optimizer boundary shared by fitting and controls."""
from __future__ import annotations

import numpy as np
from delearn.knowledge.fitting import multistart_fit


def optimize(x, rows, regularization: float, loss: str, settings: dict, *, start_plan: dict | None = None, bounds: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    if "split" in rows.columns and "test" in rows["split"].unique().to_list():
        raise PermissionError("Optimizer cannot access the test split")
    return multistart_fit(x, rows["delta_days"].to_numpy(), rows["y"].to_numpy(), rows["weight"].to_numpy(), regularization, loss, settings, start_plan, bounds)
