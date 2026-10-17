"""Hidden nested-family learner; imported by the driver, never by policy modules."""
from __future__ import annotations
from dataclasses import dataclass
import math

from delearn.knowledge.hlr import H_MIN, H_MAX


@dataclass
class TrueUnit:
    successes: int = 0
    failures: int = 0
    exposure: int | None = None
    half_life: float = H_MIN


class Learner:
    def __init__(self, unit_ids: list[str], coefficients: tuple[float, ...], *, curve: str = 'exponential', multiplier: float = 1.):
        if len(coefficients) != 3 or any(not math.isfinite(c) for c in coefficients) or multiplier <= 0 or not math.isfinite(multiplier):
            raise ValueError('Hidden simulator requires finite count-only coefficients and multiplier')
        if curve not in {'exponential', 'power'}:
            raise ValueError('Unknown retention curve')
        self.coefficients, self.curve, self.multiplier = coefficients, curve, multiplier
        self.units = {u: TrueUnit() for u in unit_ids}
        for unit in self.units.values():
            self._refresh(unit)

    def _refresh(self, unit: TrueUnit):
        z = math.fsum((self.coefficients[0], self.coefficients[1]*math.sqrt(1+unit.successes),
                       self.coefficients[2]*math.sqrt(1+unit.failures))) + math.log2(self.multiplier)
        unit.half_life = 2**min(math.log2(H_MAX), max(math.log2(H_MIN), z))

    def probability(self, unit_id: str, at_ms: int) -> float:
        unit = self.units[unit_id]
        if unit.exposure is None:
            return 0.
        if at_ms < unit.exposure:
            raise ValueError('Read-only probe precedes a true exposure')
        lag = (at_ms-unit.exposure)/86_400_000/unit.half_life
        if self.curve == 'power':
            return (1 + (2**(1/.6)-1)*lag)**(-.6)
        return 2**(-lag)

    def observe(self, unit_id: str, success: bool, end_ms: int):
        unit = self.units[unit_id]
        if unit.exposure is not None and end_ms < unit.exposure:
            raise ValueError('True exposure clock moved backwards')
        if success:
            unit.successes += 1
        else:
            unit.failures += 1
        unit.exposure = end_ms
        self._refresh(unit)

    def probe(self, at_ms: int) -> dict:
        probabilities = [self.probability(u, at_ms) for u in self.units]
        return dict(retained=math.fsum(probabilities), above_target=sum(p >= .9 for p in probabilities),
                    introduced=sum(u.exposure is not None for u in self.units.values()))
