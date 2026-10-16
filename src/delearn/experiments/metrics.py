"""General research statistics; no dataset access or evaluation side effects."""
import numpy as np


def trial_auc(scores: np.ndarray, positive_mass: np.ndarray, negative_mass: np.ndarray) -> float | None:
    if scores.shape != positive_mass.shape or scores.shape != negative_mass.shape or scores.ndim != 1 or any(not np.isfinite(x).all() for x in (scores, positive_mass, negative_mass)) or (positive_mass < 0).any() or (negative_mass < 0).any():
        raise ValueError("AUC needs equal-length finite scores and nonnegative masses")
    positive, negative = float(positive_mass.sum()), float(negative_mass.sum())
    if positive == 0 or negative == 0:
        return None
    order = np.argsort(scores, kind="stable")
    s, a, b = scores[order], positive_mass[order], negative_mass[order]
    boundaries = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    a, b = np.add.reduceat(a, boundaries), np.add.reduceat(b, boundaries)
    prior_negative = np.cumsum(b) - b
    return float(np.dot(a, prior_negative + b / 2) / (positive * negative))


def paired_user_resamples(differences: np.ndarray, seed: int, resamples: int) -> np.ndarray:
    if differences.ndim != 2 or differences.shape[0] == 0 or not np.isfinite(differences).all() or resamples <= 0:
        raise ValueError("Bootstrap needs finite user-by-comparison differences")
    rng = np.random.Generator(np.random.PCG64(seed))
    result = np.empty((resamples, differences.shape[1]), dtype=np.float64)
    for start in range(0, resamples, 128):
        stop = min(start + 128, resamples)
        positions = rng.integers(0, differences.shape[0], size=(stop - start, differences.shape[0]))
        result[start:stop] = differences[positions].mean(axis=1)
    return result
