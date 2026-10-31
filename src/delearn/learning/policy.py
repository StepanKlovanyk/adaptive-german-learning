"""Inspectably constrained direct-gain greedy scheduling, with immutable sessions."""
from __future__ import annotations

from collections import OrderedDict

import math
from typing import Literal

from pydantic import Field, model_validator

from delearn.domain.contracts import Finite, ID, Millis, NonNeg, Strict, require
from delearn.domain.supporting import SchedulerDecision
from delearn.knowledge.pfa import DAY_MS, propensity
from delearn.learning.duration import CompletionDuration, DurationHistory
from delearn.learning.forecast import Candidate, expected_gain
from delearn.learning.state import Checkpoint, Reducer
from delearn.repro import digest


class AttachedPart(Strict):
    """What a composite action's attached slot adds to the accounting; the slot itself is in the candidate."""

    action_kind: Literal['review', 'introduction']
    was_due: bool
    cost_seconds: NonNeg  # the attached slot's estimated share of the action's cost


class CompletedAction(Strict):
    candidate: Candidate
    started_at_ms: Millis
    ended_at_ms: Millis
    action_kind: Literal['review', 'introduction']
    was_due: bool
    aging_override: bool
    duration: CompletionDuration
    attached: AttachedPart | None = Field(default=None, exclude_if=lambda value: value is None)


class Session(Strict):
    id: ID
    start_at_ms: Millis
    horizon_at_ms: Millis
    budget_seconds: NonNeg
    accounted_active_seconds: NonNeg = 0.
    new_cap_seconds: NonNeg
    new_spent_seconds: NonNeg = 0.
    initial_backlog_seconds: NonNeg
    initial_reservations: dict[str, NonNeg]
    remaining_reservations: dict[str, NonNeg]
    released_reasons: dict[str, str] = Field(default_factory=dict)
    completed: list[CompletedAction] = Field(default_factory=list)
    ordinary_due_reviews: int = Field(default=0, ge=0, le=4)
    scope_unit_ids: list[ID]
    format_scope: Literal['auto', 'type_form', 'multiple_choice'] = 'auto'
    seed: int = Field(default=2718, ge=0)

    @model_validator(mode='after')
    def invariants(self):
        require(self.new_cap_seconds <= self.budget_seconds, 'New dose exceeds session budget')
        require(set(self.remaining_reservations) <= set(self.initial_reservations), 'Unregistered review reservation')
        require(self.horizon_at_ms >= self.start_at_ms, 'Invalid fixed horizon')
        return self

    @property
    def remaining_seconds(self) -> float:
        return max(0., self.budget_seconds - self.accounted_active_seconds)

    @property
    def new_remaining(self) -> float:
        return min(self.remaining_seconds, max(0., self.new_cap_seconds - self.new_spent_seconds))

    @property
    def review_reservation(self) -> float:
        return min(self.remaining_seconds, sum(self.remaining_reservations.values()))


class FeasibleAction(Strict):
    candidate: Candidate
    cost_seconds: NonNeg
    action_kind: Literal['review', 'introduction']
    due_at_ms: Finite | None  # None denotes an unintroduced unit, not a fake date.
    was_due: bool
    gain: Finite
    attached: AttachedPart | None = Field(default=None, exclude_if=lambda value: value is None)


def estimated_new_seconds(action: FeasibleAction) -> float:
    """The part of an action's estimated cost spent on introducing units (one formula for admission and completion)."""
    if action.attached is None:
        return action.cost_seconds if action.action_kind == 'introduction' else 0.
    anchor = action.cost_seconds - action.attached.cost_seconds if action.action_kind == 'introduction' else 0.
    return anchor + (action.attached.cost_seconds if action.attached.action_kind == 'introduction' else 0.)


class Selection(Strict):
    session: Session
    decision: SchedulerDecision
    action: FeasibleAction | None
    aging_override: bool
    # Bind completion to this particular immutable accounting state.
    session_sha256: str
    started_at_ms: Millis


class Scheduler:
    policy_version = 'direct_gain_v1'
    retention_target = .9

    def __init__(self, reducer: Reducer, candidates: list[Candidate], durations: DurationHistory = DurationHistory()):
        require(len(candidates) == len({c.identity for c in candidates}), 'Duplicate candidate identity')
        for c in candidates:
            key = reducer.keys[(c.item_id, c.revision)]
            require(key.target_units[0].unit_id == c.unit_id
                    and c.target_skill in {k.skill for k in key.tested_constraints}, 'Candidate differs from frozen key')
        self.reducer, self.candidates, self.durations = reducer, tuple(c.model_copy(deep=True) for c in candidates), durations
        self._format_cache = OrderedDict()

    def _validate_query(self, state, unit_id, at_ms):
        validate = getattr(self.reducer.predictor, 'validate_query', None)
        if validate is not None:
            validate(state, unit_id, at_ms)
        else:
            self.reducer.predictor.probability(state, unit_id, at_ms)

    def _cost(self, candidate: Candidate, kind: str, known_costs: dict[str, float] | None) -> float:
        cost = (known_costs[candidate.identity] if known_costs is not None
                else self.durations.estimate(kind, candidate.format))
        require(math.isfinite(cost) and cost > 0, 'Invalid known/reserved cost')
        return cost

    def _formats(self, checkpoint: Checkpoint, session: Session | None, now_ms: int,
                 scope: set[str], format_scope: str) -> tuple[list[Candidate], list[str]]:
        skills = {s.skill: s for s in checkpoint.model.skills}
        active_skills = {c.target_skill for c in self.candidates if c.ready and c.unit_id in scope}
        # Kinds without a tracked skill (typing-only translation) are never "weak".
        weak = {skill: propensity(skills[skill], now_ms) < .55 for skill in sorted(active_skills & set(skills))} if format_scope == 'auto' else {}
        cache_key = frozenset(scope), format_scope, tuple(weak.items())
        with self.reducer.forecast_lock:
            cached = self._format_cache.get(cache_key)
            if cached is not None:
                self._format_cache.move_to_end(cache_key)
                return list(cached[0]), list(cached[1])
        reasons, selected = [], []
        groups: dict[tuple[str, str], list[Candidate]] = {}
        for candidate in self.candidates:
            if candidate.unit_id not in scope:
                reasons.append(f'{candidate.item_id}:outside_scope')
            elif not candidate.ready:
                reasons.append(f'{candidate.item_id}:bank_not_ready')
            else:
                groups.setdefault((candidate.unit_id, candidate.target_skill), []).append(candidate)
        for (_, skill), items in sorted(groups.items()):
            if format_scope != 'auto':
                preferred = format_scope
            else:
                preferred = 'multiple_choice' if weak.get(skill) and any(c.format == 'multiple_choice' for c in items) else 'type_form'
                if weak.get(skill) and not any(c.format == 'multiple_choice' for c in items):
                    reasons.append(f'{items[0].item_id}:bank_constrained_typing')
            for candidate in items:
                if candidate.format == preferred:
                    selected.append(candidate)
                else:
                    reasons.append(f'{candidate.item_id}:format_policy')
        with self.reducer.forecast_lock:
            self._format_cache[cache_key] = tuple(selected), tuple(reasons)
            if len(self._format_cache) > 32:
                self._format_cache.popitem(last=False)
        return selected, reasons

    def start(self, checkpoint: Checkpoint, *, session_id: str, now_ms: int, budget_seconds: float,
              scope_unit_ids: list[str] | None = None, format_scope: str = 'auto', seed: int = 2718,
              known_costs: dict[str, float] | None = None) -> Session:
        require(math.isfinite(budget_seconds) and budget_seconds >= 0 and now_ms >= checkpoint.effective_at_ms,
                'Invalid session budget or clock')
        scope = set(scope_unit_ids if scope_unit_ids is not None else self.reducer.predictor.encodings)
        require(scope <= set(self.reducer.predictor.encodings), 'Unknown unit in session scope')
        require(format_scope in {'auto', 'type_form', 'multiple_choice'}, 'Unknown format scope')
        candidates, _ = self._formats(checkpoint, None, now_ms, scope, format_scope)
        introduced = {u.unit_id for u in checkpoint.model.units if u.introduced and u.unit_id in scope}
        reservations = {}
        for unit_id in sorted(introduced):
            due = self.reducer.predictor.due_at_ms(checkpoint.model, unit_id, self.retention_target)
            # Validate future exposure clocks even if no item is ready.
            self._validate_query(checkpoint.model, unit_id, now_ms)
            if due <= now_ms:
                costs = [self._cost(c, 'review', known_costs) for c in candidates if c.unit_id == unit_id]
                if costs:
                    reservations[unit_id] = min(min(costs), 180.)
        backlog = sum(reservations.values())
        has_established_inventory = any(u.introduced for u in checkpoint.model.units)
        cap = budget_seconds if not has_established_inventory else .30 * max(0., budget_seconds - backlog)
        return Session(id=session_id, start_at_ms=now_ms,
                       horizon_at_ms=now_ms + round(budget_seconds * 1000) + 7 * DAY_MS,
                       budget_seconds=budget_seconds, new_cap_seconds=cap, initial_backlog_seconds=backlog,
                       initial_reservations=reservations, remaining_reservations=reservations,
                       scope_unit_ids=sorted(scope), format_scope=format_scope, seed=seed)

    def _constraint_index(self, session):
        prior, lemmas = {}, {}
        for i, action in enumerate(session.completed):
            unit_id = action.candidate.unit_id
            prior.setdefault(unit_id, []).append((i, action))
            lemma = self.reducer.predictor.encodings[unit_id].unit.lemma_id
            lemmas[lemma] = lemmas.get(lemma, 0)+1
        return prior, lemmas

    def _constraint(self, session: Session, candidate: Candidate, now_ms: int, index=None) -> str | None:
        return self._unit_constraint(session, candidate.unit_id, now_ms, index)

    def _unit_constraint(self, session: Session, unit_id: str, now_ms: int, index=None) -> str | None:
        by_unit, by_lemma = self._constraint_index(session) if index is None else index
        prior = by_unit.get(unit_id, ())
        lemma = self.reducer.predictor.encodings[unit_id].unit.lemma_id
        if len(prior) >= 2:
            return 'unit_cap'
        if by_lemma.get(lemma, 0) >= 4:
            return 'lemma_cap'
        if prior:
            index, action = prior[-1]
            if now_ms - action.ended_at_ms < 120_000:
                return 'repeat_time_spacing'
            if len(session.completed) - index - 1 < 5:
                return 'repeat_exercise_spacing'
        return None

    def _gain(self, checkpoint: Checkpoint, candidate: Candidate, now_ms: int, cost: float, horizon_ms: int) -> float:
        return expected_gain(self.reducer, checkpoint, candidate, now_ms, cost, horizon_ms)

    def feasible(self, session: Session, checkpoint: Checkpoint, now_ms: int,
                 known_costs: dict[str, float] | None = None, *,
                 evaluate_gains: bool = True) -> tuple[Session, list[FeasibleAction], list[str]]:
        require(now_ms >= max(session.start_at_ms, checkpoint.effective_at_ms,
                              session.completed[-1].ended_at_ms if session.completed else 0), 'Session clock moved backwards')
        if now_ms >= session.horizon_at_ms:
            return session.model_copy(deep=True), [], ['session_expired']
        if session.remaining_seconds <= 0:
            return session.model_copy(deep=True), [], ['budget_exhausted']
        candidates, reasons = self._formats(checkpoint, session, now_ms, set(session.scope_unit_ids), session.format_scope)
        units = {u.unit_id: u for u in checkpoint.model.units}
        basic = []
        constraint_index = self._constraint_index(session)
        blocked: dict[str, str] = {}
        for candidate in candidates:
            unit = units[candidate.unit_id]
            self._validate_query(checkpoint.model, unit.unit_id, now_ms)
            kind = 'review' if unit.introduced else 'introduction'
            cost = self._cost(candidate, kind, known_costs)
            reason = self._constraint(session, candidate, now_ms, constraint_index)
            if reason is None and cost > session.remaining_seconds:
                reason = 'time_infeasible'
            if reason is None and now_ms + round(cost * 1000) >= session.horizon_at_ms:
                reason = 'horizon_infeasible'
            if reason:
                reasons.append(f'{candidate.item_id}:{reason}')
                blocked[candidate.unit_id] = reason
            else:
                due = self.reducer.predictor.due_at_ms(checkpoint.model, candidate.unit_id, self.retention_target)
                basic.append((candidate, kind, cost, due))
        # Release infeasible reservations visibly, once; cap never increases.
        feasible_units = {c.unit_id for c, _, _, _ in basic}
        reserved = dict(session.remaining_reservations)
        released = dict(session.released_reasons)
        for unit_id in sorted(set(reserved) - feasible_units):
            reason = blocked.get(unit_id, 'bank_or_format_unavailable')
            released[unit_id] = reason
            reasons.append(f'{unit_id}:reservation_released:{reason}')
            del reserved[unit_id]
        session = session.model_copy(update={'remaining_reservations': reserved, 'released_reasons': released})
        result = []
        for candidate, kind, cost, due in basic:
            reason = None
            if kind == 'introduction':
                if cost > session.new_remaining:
                    reason = 'new_dose_cap'
                elif cost + session.review_reservation > session.remaining_seconds + 1e-10:
                    reason = 'review_reservation'
            if reason:
                reasons.append(f'{candidate.item_id}:{reason}')
                continue
            gain = self._gain(checkpoint, candidate, now_ms, cost, session.horizon_at_ms) if evaluate_gains else 0.
            require(math.isfinite(gain), 'Nonfinite forecast gain')
            # Candidate is already validated/frozen, cost was checked by _cost,
            # and every replacement scalar is validated/derived above.
            result.append(FeasibleAction.model_construct(candidate=candidate, cost_seconds=float(cost), action_kind=kind,
                                         due_at_ms=float(due) if math.isfinite(due) else None,
                                         was_due=kind == 'review' and due <= now_ms, gain=float(gain)))
        return session, result, reasons

    def choose(self, session: Session, checkpoint: Checkpoint, now_ms: int,
               known_costs: dict[str, float] | None = None) -> Selection:
        session, feasible, reasons = self.feasible(session, checkpoint, now_ms, known_costs)
        chosen, aging = self._anchor(session, feasible, reasons)
        if chosen is None:
            reasons.append('no_feasible_nonnegative_action')
        return self.selection(session, checkpoint, now_ms, feasible, chosen, aging, reasons)

    def ranked(self, session: Session, checkpoint: Checkpoint, now_ms: int,
               known_costs: dict[str, float] | None = None) -> list[FeasibleAction]:
        """The feasible actions in planning order: the action ``choose`` would anchor on first, then the rest by rank."""
        session, feasible, reasons = self.feasible(session, checkpoint, now_ms, known_costs)
        chosen, _ = self._anchor(session, feasible, reasons)
        rest = sorted((a for a in feasible if a is not chosen), key=lambda a: self._rank_key(session, a))
        return ([chosen] if chosen is not None else []) + rest

    def _aging_key(self, session: Session, a: FeasibleAction):
        return a.due_at_ms, a.candidate.unit_id, a.candidate.identity

    def _rank_key(self, session: Session, a: FeasibleAction):
        return (-a.gain / a.cost_seconds, a.due_at_ms if a.due_at_ms is not None else math.inf,
                a.candidate.unit_id, a.candidate.identity)

    def _anchor(self, session: Session, feasible: list[FeasibleAction], reasons: list[str]) -> tuple[FeasibleAction | None, bool]:
        """The aging override or the best primary action; not-due practice only when nothing primary is feasible."""
        due = [a for a in feasible if a.was_due]
        aging = session.ordinary_due_reviews == 4 and bool(due)
        if aging:
            reasons.append('aging_oldest_due_override')
            return min(due, key=lambda a: self._aging_key(session, a)), True
        primary = [a for a in feasible if a.was_due or a.action_kind == 'introduction']
        # Negative primary gain does not turn a feasible due/new action into
        # permission for not-due practice. Empty/negative value can stop.
        pool = [a for a in primary if a.gain >= 0] if primary else [a for a in feasible if a.gain > 0]
        return (min(pool, key=lambda a: self._rank_key(session, a)) if pool else None), False

    def selection(self, session: Session, checkpoint: Checkpoint, now_ms: int,
                  feasible: list[FeasibleAction], chosen: FeasibleAction | None,
                  aging: bool, reasons: list[str]) -> Selection:
        """Bind an enumerated feasible action to immutable accounting and a record."""
        require(chosen is None or chosen in feasible, 'Chosen action was not feasible')
        return self._record(session, checkpoint, now_ms, [a.candidate.item_id for a in feasible], chosen, aging, reasons)

    def _record(self, session: Session, checkpoint: Checkpoint, now_ms: int, item_ids: list[str],
                chosen: FeasibleAction | None, aging: bool, reasons: list[str], **extra) -> Selection:
        data = dict(session_id=session.id, state_revision=checkpoint.model.state_revision,
                    candidate_item_ids=item_ids,
                    chosen_item_id=chosen.candidate.item_id if chosen else None,
                    retention_target=self.retention_target, horizon_at_ms=session.horizon_at_ms,
                    remaining_seconds=session.remaining_seconds, estimated_cost_seconds=chosen.cost_seconds if chosen else 0.,
                    predicted_gain=chosen.gain if chosen else 0., priority_score=chosen.gain / chosen.cost_seconds if chosen else 0.,
                    new_time_remaining=session.new_remaining, backlog_seconds=session.review_reservation,
                    constraint_reasons=reasons, predictor_artifact_sha256=self.reducer.predictor.artifact_sha256, seed=session.seed, **extra)
        decision = SchedulerDecision(id=digest(data), **data)
        return Selection(session=session, decision=decision, action=chosen, aging_override=aging,
                         session_sha256=digest(session.model_dump(mode='json')), started_at_ms=now_ms)

    def complete(self, session: Session, selection: Selection, *, ended_at_ms: int,
                 actual_active_seconds: float, interrupted_seconds: float = 0., known_cost: bool = False) -> Session:
        require(selection.action is not None and selection.session_sha256 == digest(session.model_dump(mode='json')),
                'Stale or empty selection cannot be completed')
        require(session.remaining_seconds > 0 and selection.action.cost_seconds <= session.remaining_seconds,
                'Action was not feasible when started')
        require(math.isfinite(actual_active_seconds) and actual_active_seconds >= 0
                and math.isfinite(interrupted_seconds) and interrupted_seconds >= 0, 'Invalid completed duration')
        require(ended_at_ms >= selection.started_at_ms + round((actual_active_seconds + interrupted_seconds) * 1000),
                'Completion clock precedes measured activity')
        if known_cost:
            require(actual_active_seconds == selection.action.cost_seconds, 'Known-cost action changed its cost')
        action = selection.action
        duration = CompletionDuration(action_id=selection.decision.id, action_kind=action.action_kind,
                                      format=action.candidate.format, reservation_seconds=action.cost_seconds,
                                      active_seconds=actual_active_seconds, interrupted_seconds=interrupted_seconds)
        completed = CompletedAction(candidate=action.candidate, started_at_ms=selection.started_at_ms,
                                    ended_at_ms=ended_at_ms, action_kind=action.action_kind, was_due=action.was_due,
                                    aging_override=selection.aging_override, duration=duration, attached=action.attached)
        remaining = dict(session.remaining_reservations)
        if action.action_kind == 'review':
            remaining.pop(action.candidate.unit_id, None)
        if action.attached is not None and action.attached.action_kind == 'review':
            remaining.pop(action.candidate.attached.unit_id, None)
        ordinary = session.ordinary_due_reviews
        if action.was_due:
            ordinary = 0 if selection.aging_override else min(4, ordinary + 1)
        active = session.accounted_active_seconds+actual_active_seconds
        new_spent = session.new_spent_seconds+actual_active_seconds*(estimated_new_seconds(action)/action.cost_seconds)
        require(math.isfinite(active) and math.isfinite(new_spent), 'Nonfinite session accounting')
        return session.model_copy(update={'accounted_active_seconds': active, 'new_spent_seconds': new_spent,
                          'remaining_reservations': remaining, 'completed': [*session.completed, completed],
                          'ordinary_due_reviews': ordinary})
