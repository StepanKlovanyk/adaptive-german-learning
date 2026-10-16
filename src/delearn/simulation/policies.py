"""Policies consume observations, immutable app checkpoints and known costs only.

This module deliberately has no dependency on the hidden learner or its state.
"""
from __future__ import annotations
import math

from delearn.learning.policy import Scheduler
from delearn.learning.state import Reducer

INTERVALS = (1., 2., 4., 8., 16., 32.)


class ObservationPredictor:
    """Baseline due sets reconstructed from feedback, not scalar initial counts."""
    def __init__(self, predictor, kind: str, interval: float):
        if kind not in {'leitner', 'fixed'} or interval not in {1., 3., 7., 14.}:
            raise ValueError('Unknown baseline or fixed interval')
        self.base, self.kind, self.interval = predictor, kind, interval
        self.encodings = predictor.encodings
        self.artifact_sha256 = predictor.artifact_sha256
        self.feature_schema_sha256 = predictor.feature_schema_sha256
        self.boxes: dict[str, int] = {}
        self.next_due: dict[str, float] = {}

    def half_life(self, state, unit):
        return self.base.half_life(state, unit)

    def validate_query(self, state, unit, at_ms):
        return self.base.validate_query(state, unit, at_ms)

    def probability(self, state, unit, at_ms):
        return self.base.probability(state, unit, at_ms)

    def due_at_ms(self, state, unit, target=.9):
        return self.next_due.get(unit, math.inf)

    def observe(self, unit: str, success: bool, end_ms: int):
        box = min(5, self.boxes.get(unit, 0)+1) if success else 0
        self.boxes[unit] = box
        self.next_due[unit] = end_ms + 86_400_000*(INTERVALS[box] if self.kind == 'leitner' else self.interval)


class Baseline(Scheduler):
    def __init__(self, reducer: Reducer, candidates, order: list[str]):
        super().__init__(reducer, candidates)
        self.new_order = {unit: i for i, unit in enumerate(order)}

    def choose(self, session, checkpoint, now_ms, known_costs=None):
        session, feasible, reasons = self.feasible(session, checkpoint, now_ms, known_costs, evaluate_gains=False)
        due = [a for a in feasible if a.was_due]
        new = [a for a in feasible if a.action_kind == 'introduction']
        chosen = (min(due, key=lambda a: (a.due_at_ms, a.candidate.unit_id)) if due else
                  min(new, key=lambda a: (self.new_order[a.candidate.unit_id], a.candidate.identity)) if new else None)
        aging = session.ordinary_due_reviews == 4 and bool(due)
        if chosen is None:
            reasons.append('no_due_or_allowed_new_action')
        return self.selection(session, checkpoint, now_ms, feasible, chosen, aging, reasons)
