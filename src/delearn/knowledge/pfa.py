"""Decayed performance propensity, separate from unit recall and fitting weights."""
from __future__ import annotations

import math

import numpy as np
from scipy.special import expit

from delearn.domain.contracts import SKILLS, SkillState, require

DAY_MS = 86_400_000
BETA = math.log(.6 / .4)


def priors(at_ms: int = 0) -> list[SkillState]:
    return [SkillState(skill=k, success_mass=0., failure_mass=0., mass_as_of_ms=at_ms,
                       beta=BETA, gamma=.30, rho=-.50, lambda_per_day=math.log(2) / 30,
                       parameter_status='prior') for k in SKILLS]


def masses(skill: SkillState, at_ms: int) -> tuple[float, float]:
    require(at_ms >= skill.mass_as_of_ms, 'Cannot query a skill before its checkpoint')
    factor = math.exp(-skill.lambda_per_day * (at_ms - skill.mass_as_of_ms) / DAY_MS)
    return skill.success_mass * factor, skill.failure_mass * factor


def propensity(skill: SkillState, at_ms: int) -> float:
    s, f = masses(skill, at_ms)
    return float(expit(skill.beta + skill.gamma * s + skill.rho * f))


def update(skill: SkillState, at_ms: int, outcome: str, credit: float) -> SkillState:
    require(outcome in {'success', 'failure'} and math.isfinite(credit) and 0 < credit <= 1,
            'Invalid skill observation')
    s, f = masses(skill, at_ms)
    return SkillState(**{**skill.model_dump(), 'success_mass': s + (credit if outcome == 'success' else 0.),
                         'failure_mass': f + (credit if outcome == 'failure' else 0.), 'mass_as_of_ms': at_ms})


def observation_loss(parameters: np.ndarray, histories: np.ndarray, labels: np.ndarray,
                     eta: float = 0.) -> tuple[float, np.ndarray]:
    """Unit observation weight; history columns already contain credited past mass.

    This is a fitting primitive, not an automatic operational refit. Eligibility,
    prospective splits and acceptance must be applied before deploying a fit.
    """
    require(parameters.shape == (3,) and histories.ndim == 2 and histories.shape[1] == 2
            and labels.shape == (len(histories),) and len(labels) > 0, 'Invalid skill fitting shapes')
    require(np.isfinite(parameters).all() and np.isfinite(histories).all() and (histories >= 0).all()
            and np.isin(labels, [0., 1.]).all() and math.isfinite(eta) and eta >= 0,
            'Invalid skill fitting values')
    require(parameters[1] >= 0 and parameters[2] <= 0, 'Invalid skill parameter signs')
    x = np.column_stack([np.ones(len(labels)), histories])
    z = x @ parameters
    difference = parameters - np.array([BETA, .3, -.5])
    loss = np.mean(np.logaddexp(0, z) - labels * z) + eta / 2 * np.dot(difference, difference)
    gradient = x.T @ (expit(z) - labels) / len(labels) + eta * difference
    return float(loss), gradient
