"""Modern float64 HLR, kept separate from the archival reference objective."""
from __future__ import annotations

import numpy as np
from scipy import sparse

LN2 = np.log(2.)
H_MIN, H_MAX = 15 / 1440, 274.
Z_MIN, Z_MAX = np.log2(H_MIN), np.log2(H_MAX)
EPS = 1e-6


def retention(delta_days: np.ndarray, half_life: np.ndarray) -> np.ndarray:
    delta, h = np.broadcast_arrays(np.asarray(delta_days, dtype=np.float64), np.asarray(half_life, dtype=np.float64))
    if not np.isfinite(delta).all() or not np.isfinite(h).all() or (delta < 0).any() or (h <= 0).any():
        raise ValueError("Retention requires finite nonnegative days and positive half-lives")
    return np.exp(-LN2 * delta / h)


def predict_z(z: np.ndarray, delta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if z.shape != delta.shape or not np.isfinite(z).all() or not np.isfinite(delta).all() or (delta < 0).any():
        raise ValueError("Invalid predictor shapes or finite-day inputs")
    h = np.exp2(np.clip(z, Z_MIN, Z_MAX))
    raw = np.exp(-LN2 * delta / h)
    return np.clip(raw, EPS, 1 - EPS), h, raw


def row_loss_gradient(z: np.ndarray, delta: np.ndarray, y: np.ndarray, loss: str = "log_loss") -> tuple[np.ndarray, np.ndarray]:
    if y.shape != z.shape or not np.isfinite(y).all() or ((y < 0) | (y > 1)).any():
        raise ValueError("Targets must be finite soft labels in [0,1]")
    p, h, raw = predict_z(z, delta)
    a = LN2 * delta / h
    active = (z > Z_MIN) & (z < Z_MAX) & (raw > EPS) & (raw < 1 - EPS) & (delta > 0)
    derivative = np.zeros_like(z, dtype=np.float64)
    if loss == "log_loss":
        values = -y * np.log(p) - (1 - y) * np.log1p(-p)
        q = -np.expm1(-a[active])
        derivative[active] = LN2 * a[active] * (p[active] - y[active]) / q
    elif loss == "squared":
        values = (y - p) ** 2
        derivative[active] = 2 * (p[active] - y[active]) * LN2 * a[active] * raw[active]
    else:
        raise ValueError("Unregistered fitting loss")
    return values, derivative


class Objective:
    """Fixed-order sparse batches, equal-user data term, nonbias regularization."""
    def __init__(self, x: sparse.csr_matrix, delta: np.ndarray, y: np.ndarray, weights: np.ndarray, regularization: float, loss: str = "log_loss", batch_rows: int = 65536):
        if x.dtype != np.float64 or x.shape[0] != len(y) or delta.shape != y.shape or weights.shape != y.shape or batch_rows <= 0:
            raise ValueError("Objective shapes, dtype or batch size differ")
        if not np.isfinite(x.data).all() or not np.isfinite(weights).all() or (weights <= 0).any() or not np.isclose(weights.sum(), 1., atol=1e-12, rtol=0):
            raise ValueError("Objective requires finite features and normalized positive user weights")
        if not np.isfinite(y).all() or ((y < 0) | (y > 1)).any() or not np.isfinite(delta).all() or (delta < 0).any():
            raise ValueError("Objective requires finite soft targets and nonnegative days")
        if loss not in {"log_loss", "squared"}:
            raise ValueError("Unregistered fitting loss")
        if not np.isfinite(regularization) or regularization < 0:
            raise ValueError("Invalid regularization")
        self.batches = [(x[s:s + batch_rows], delta[s:s + batch_rows], y[s:s + batch_rows], weights[s:s + batch_rows]) for s in range(0, len(y), batch_rows)]
        self.regularization, self.loss, self.width = regularization, loss, x.shape[1]

    def __call__(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        if theta.shape != (self.width,) or theta.dtype != np.float64 or not np.isfinite(theta).all():
            raise ValueError("Invalid coefficient vector")
        value, gradient = 0., np.zeros_like(theta)
        for x, delta, y, weights in self.batches:
            losses, dz = row_loss_gradient(np.asarray(x @ theta), delta, y, self.loss)
            value += float(np.dot(weights, losses))
            gradient += np.asarray(x.T @ (weights * dz)).ravel()
        value += self.regularization / 2 * float(np.dot(theta[1:], theta[1:]))
        gradient[1:] += self.regularization * theta[1:]
        return value, gradient


def log_losses(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    if y.shape != p.shape or not np.isfinite(y).all() or not np.isfinite(p).all() or ((y < 0) | (y > 1)).any() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid loss probabilities or soft targets")
    clipped = np.clip(p, EPS, 1 - EPS)
    return -y * np.log(clipped) - (1 - y) * np.log1p(-clipped)
