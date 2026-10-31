"""Planner v2: weighted gains, a format ladder, a recency tie-break and at most one attached slot.

``StackingScheduler`` keeps the session ledger, caps and reservations of ``Scheduler`` and changes four things:

- a unit's gain counts by its target weight, a property of the slot kinds that target it;
- the presentation format of a unit follows a ladder over its answer history instead of a skill threshold;
- ties go to the least recently served skill and surface, then to a stable hash of session and unit;
- a unit that is not yet introduced may be gated: it waits until every group of its prerequisites holds an introduced
  unit (the gates are data, empty by default, and an empty set changes nothing);
- after the anchor is chosen (as in v1, among one-slot actions), one two-slot task that keeps the anchor's key may
  add a second slot when the rule below accepts it. This is greedy: it looks one action ahead, so an attachment can
  crowd out a better later task and a refused one can leave seconds unused.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from functools import lru_cache
from typing import Literal, NamedTuple

from delearn.domain.contracts import LearningEvent, require
from delearn.domain.kinds import LATEST, registry
from delearn.learning.dose import DoseShares
from delearn.learning.duration import DurationHistory
from delearn.learning.forecast import Candidate, weighted_gain
from delearn.learning.policy import AttachedPart, FeasibleAction, Scheduler, Selection, Session, estimated_new_seconds
from delearn.learning.state import Checkpoint, Reducer
from delearn.repro import digest

DEFAULT_ALPHA = .5       # cost of an attached slot as a share of its standalone cost (an assumption, not a measurement)
LADDER_STREAK = 2        # successes since the last failure that allow typing
LADDER_RECALL = .7       # recall that allows typing; preliminary, and it decides the review cost stratum
Rule = Literal['rate', 'positive']


def unit_weights(reducer: Reducer, candidates: Iterable[Candidate]) -> dict[str, float]:
    """The target weight of every unit that a candidate or a frozen task slot targets, from the weights of its slot kinds.

    A one-slot candidate has the slot kind it is served under (``target_skill``); its key must be frozen in the
    reducer. Candidates count whether or not their bank is ready, so readiness never changes a weight.
    """
    found: dict[str, set[float]] = {}
    for candidate in candidates:
        if candidate.attached is None:
            require((candidate.item_id, candidate.revision) in reducer.keys, 'Candidate unit has no frozen key')
            found.setdefault(candidate.unit_id, set()).add(LATEST.slot(candidate.target_skill).target_weight)
    for task in reducer.tasks.values():
        for slot in task.slots:
            found.setdefault(slot.unit.unit_id, set()).add(registry(task.registry_id).slot(slot.kind).target_weight)
    for unit_id, weights in found.items():
        require(len(weights) == 1, f'Unit {unit_id} is targeted by slot kinds of different weights')
    return {unit_id: next(iter(weights)) for unit_id, weights in found.items()}


def unit_streaks(events: Iterable[LearningEvent]) -> dict[str, int]:
    """Successes of each unit since its last failure, read from the journal in order.

    A choice success and a typing success count one each. A don't know is a failure; a neutral outcome is skipped;
    a voided answer contributes nothing, whichever of its events the voiding names.
    """
    events = list(events)
    voided = {e.supersedes_event_id for e in events if e.kind == 'evidence_voided'}
    voided_answers = {e.answer_id for e in events if e.event_id in voided}
    streaks: dict[str, int] = {}
    for event in events:
        if event.kind != 'answer_scored' or event.answer_id in voided_answers:
            continue
        for atom in event.atoms:
            if atom.skill is None and atom.outcome != 'neutral':
                streaks[atom.unit_id] = streaks.get(atom.unit_id, 0) + 1 if atom.outcome == 'success' else 0
    return streaks


def partner_verdict(rule: Rule, joint_gain: float, cost: float, alone_gain: float, alone_cost: float) -> str:
    """Whether an attachment may be considered: it must add value on its own targets and, under the rate rule,
    must not lower the action's gain per second."""
    if joint_gain - alone_gain <= 0:
        return 'no_marginal_gain'
    if rule == 'rate' and joint_gain / cost < alone_gain / alone_cost:
        return 'rate_gate'
    return 'attach'


class Partner(NamedTuple):
    action: FeasibleAction  # the composite; its gain is the joint gain on the targets of both slots
    alone_gain: float       # the anchor alone, measured on the same two targets


@lru_cache(maxsize=1 << 16)
def _hash(session_id: str, unit_id: str) -> str:
    return digest([session_id, unit_id])


class StackingScheduler(Scheduler):
    policy_version = 'direct_gain_v2'

    def __init__(self, reducer: Reducer, candidates: list[Candidate], durations: DurationHistory = DurationHistory(),
                 *, streaks: Mapping[str, int] | None = None, alpha: float = DEFAULT_ALPHA, rule: Rule = 'rate',
                 gates: Mapping[str, tuple[frozenset[str], ...]] | None = None,
                 dose: DoseShares | None = None):
        require(0 < alpha <= 1 and rule in ('rate', 'positive'), 'Invalid attached-slot cost fraction or rule')
        super().__init__(reducer, [c for c in candidates if c.attached is None], durations)
        self.streaks, self.alpha, self.rule = dict(streaks or {}), alpha, rule
        self.gates = dict(gates or {})
        self.dose = dose
        self.weights = unit_weights(reducer, candidates)
        self.composites: dict[tuple, list[Candidate]] = {}
        for c in candidates:
            if c.attached is None:
                continue
            task = reducer.tasks.get((c.item_id, c.revision))
            require(task is not None and len(task.slots) == 2
                    and Candidate.composite(task, c.format, c.attached.format).model_copy(update={'ready': c.ready}) == c,
                    'Composite candidate differs from its frozen two-slot task')
            key = task.slots[0].key
            self.composites.setdefault((key.key_id, key.revision, key.contract_sha256, c.target_skill, c.format), []).append(c)
        self.composites = {k: tuple(v) for k, v in self.composites.items()}
        anchored = {c.unit_id for c in self.candidates}
        self.unanchored = sorted({u for group in self.composites.values() for c in group for u in c.unit_ids} - anchored)
        self._served_cache = None

    # Formats: the ladder.

    def _ladder(self, checkpoint: Checkpoint, unit_id: str, now_ms: int) -> str:
        """Typing after enough successes at high recall, otherwise a choice."""
        if self.streaks.get(unit_id, 0) >= LADDER_STREAK and \
                self.reducer.predictor.probability(checkpoint.model, unit_id, now_ms) >= LADDER_RECALL:
            return 'type_form'
        return 'multiple_choice'

    def _gated(self, unit_id: str, introduced: set[str]) -> bool:
        """Whether a not yet introduced unit still lacks a prerequisite: every group needs an introduced unit."""
        if unit_id in introduced:
            return False
        return any(not group & introduced for group in self.gates.get(unit_id, ()))

    def _formats(self, checkpoint: Checkpoint, session: Session | None, now_ms: int,
                 scope: set[str], format_scope: str) -> tuple[list[Candidate], list[str]]:
        reasons, selected = [], []
        groups: dict[tuple[str, str], list[Candidate]] = {}
        introduced = {u.unit_id for u in checkpoint.model.units if u.introduced}
        for candidate in self.candidates:
            if candidate.unit_id not in scope:
                reasons.append(f'{candidate.item_id}:outside_scope')
            elif not candidate.ready:
                reasons.append(f'{candidate.item_id}:bank_not_ready')
            elif self._gated(candidate.unit_id, introduced):
                reasons.append(f'{candidate.item_id}:gate_unmet')
            else:
                groups.setdefault((candidate.unit_id, candidate.target_skill), []).append(candidate)
        for (unit_id, _), items in sorted(groups.items()):
            preferred = format_scope
            if format_scope == 'auto':
                preferred = self._ladder(checkpoint, unit_id, now_ms)
                if preferred == 'multiple_choice' and not any(c.format == preferred for c in items):
                    preferred = 'type_form'
                    reasons.append(f'{items[0].item_id}:bank_constrained_typing')
            for candidate in items:
                if candidate.format == preferred:
                    selected.append(candidate)
                else:
                    reasons.append(f'{candidate.item_id}:format_policy')
        return selected, reasons

    # Ranking: weighted gain, then recency of service, then a stable hash.

    def _gain(self, checkpoint: Checkpoint, candidate: Candidate, now_ms: int, cost: float, horizon_ms: int) -> float:
        return self.weights[candidate.unit_id] * super()._gain(checkpoint, candidate, now_ms, cost, horizon_ms)

    def _slot_facts(self, candidate: Candidate) -> list[tuple[str, str]]:
        """(skill, key surface) of each slot of an action."""
        if candidate.attached is None:
            return [(candidate.target_skill, self.reducer.keys[(candidate.item_id, candidate.revision)].canonical_answer)]
        task = self.reducer.tasks[(candidate.item_id, candidate.revision)]
        return [(slot.kind, slot.key.canonical_answer) for slot in task.slots]

    def _served(self, session: Session) -> tuple[dict[str, int], dict[str, int]]:
        """Index in the session of the latest completed action with a slot of each skill and each key surface."""
        cached = self._served_cache
        if cached is None or cached[0] is not session.completed:
            by_skill, by_surface = {}, {}
            for i, action in enumerate(session.completed):
                for skill, surface in self._slot_facts(action.candidate):
                    by_skill[skill], by_surface[surface] = i, i
            cached = self._served_cache = (session.completed, by_skill, by_surface)
        return cached[1], cached[2]

    def _aging_key(self, session: Session, a: FeasibleAction):
        return a.due_at_ms, _hash(session.id, a.candidate.unit_id), a.candidate.identity

    def _rank_key(self, session: Session, a: FeasibleAction):
        by_skill, by_surface = self._served(session)
        (skill, surface), = self._slot_facts(a.candidate)
        return (-a.gain / a.cost_seconds, a.due_at_ms if a.due_at_ms is not None else math.inf,
                by_skill.get(skill, -1), by_surface.get(surface, -1), _hash(session.id, a.candidate.unit_id), a.candidate.identity)

    def _anchor(self, session: Session, feasible: list[FeasibleAction], reasons: list[str],
                introduced: set[str] | None = None) -> tuple[FeasibleAction | None, bool]:
        """The planner anchor, with introductions limited to the family furthest below its dose share when the setup has shares.

        ``introduced`` (the units already introduced) lets the dose filter prefer an introduction that opens a gate."""
        if self.dose is not None:
            feasible = self._within_dose(session, feasible, reasons, introduced)
        return super()._anchor(session, feasible, reasons)

    def _within_dose(self, session: Session, feasible: list[FeasibleAction], reasons: list[str],
                     introduced: set[str] | None = None) -> list[FeasibleAction]:
        """The feasible actions with the introductions of one family only; reviews are kept as they are.

        Inside the favoured family an introduction that gives a gated unit its last missing prerequisite group goes first: a
        unit behind a gate (a preterite needs the auxiliary and the participle of its lemma) is otherwise opened only by
        chance, and a kind that never opens is never served. Which introduction opens a gate is a fact of the unit ids and
        of what is introduced, so no probability enters and reviews are untouched."""
        cheapest: dict[str, float] = {}
        for a in feasible:
            if a.action_kind == 'introduction' and a.gain >= 0:
                family = self.dose.family(a.candidate.unit_id)
                cheapest[family] = min(cheapest.get(family, math.inf), a.cost_seconds)
        if not cheapest:
            return feasible
        favoured = self.dose.favoured(session.completed, cheapest)
        reasons.append(f'dose_family:{favoured}')
        kept = [a for a in feasible if a.action_kind != 'introduction' or self.dose.family(a.candidate.unit_id) == favoured]
        if introduced is not None:
            opening = [a for a in kept if a.action_kind == 'introduction' and a.gain >= 0 and self._opens_gate(a.candidate.unit_id, introduced)]
            if opening:
                reasons.append('gate_opening_introductions')
                kept = [a for a in kept if a.action_kind != 'introduction' or a in opening]
        return kept

    def _opens_gate(self, unit_id: str, introduced: set[str]) -> bool:
        """Whether introducing the unit leaves some gated unit with every prerequisite group held and none of them held before."""
        if unit_id in introduced:
            return False
        for gated, groups in self.gates.items():
            if gated in introduced:
                continue
            missing = [g for g in groups if not g & introduced]
            if len(missing) == 1 and unit_id in missing[0] and len(groups) > 1:
                return True
        return False

    # Caps count slots per unit and tasks per lemma.

    def _constraint_index(self, session):
        prior, lemmas = {}, {}
        for i, action in enumerate(session.completed):
            units = action.candidate.unit_ids
            for unit_id in units:
                prior.setdefault(unit_id, []).append((i, action))
            for lemma in {self.reducer.predictor.encodings[u].unit.lemma_id for u in units}:
                lemmas[lemma] = lemmas.get(lemma, 0) + 1
        return prior, lemmas

    # Composite actions.

    def _standalone_cost(self, unit_id: str, skill: str, format: str, kind: str, known_costs: dict[str, float] | None) -> float:
        if known_costs is None:
            cost = self.durations.estimate(kind, format)
        else:
            known = [c for c in self.candidates if (c.unit_id, c.target_skill, c.format) == (unit_id, skill, format)]
            require(bool(known), 'The attached unit has no one-slot candidate carrying its known cost')
            cost = known_costs[min(known, key=lambda c: c.identity).identity]
        require(math.isfinite(cost) and cost > 0, 'Invalid known/reserved cost')
        return cost

    def partners(self, session: Session, checkpoint: Checkpoint, now_ms: int, anchor: FeasibleAction,
                 known_costs: dict[str, float] | None = None, *, reasons: list[str] | None = None,
                 evaluate_gains: bool = True) -> list[Partner]:
        """Every physically feasible composite that keeps the anchor's key, with the gains the rule compares.

        The anchor-alone gain is measured on the composite's two targets so the comparison is like for like.
        ``evaluate_gains=False`` skips the forecasts (both gains are then zero).
        """
        reasons = [] if reasons is None else reasons
        a = anchor.candidate
        key = self.reducer.keys[(a.item_id, a.revision)]
        group = self.composites.get((key.key_id, key.revision, key.contract_sha256, a.target_skill, a.format), ())
        units = {u.unit_id: u for u in checkpoint.model.units}
        introduced = {unit_id for unit_id, u in units.items() if u.introduced}
        index = self._constraint_index(session)
        by_task: dict[tuple, list[Candidate]] = {}
        for c in group:
            by_task.setdefault((c.item_id, c.revision), []).append(c)
        result = []
        for variants in by_task.values():
            v = variants[0].attached.unit_id
            c = self._attached_mode(session, checkpoint, now_ms, variants, reasons)
            if c is None:
                continue
            reason = None
            if not c.ready:
                reason = 'bank_not_ready'
            elif v not in session.scope_unit_ids:
                reason = 'outside_scope'
            elif self._gated(v, introduced):
                reason = 'gate_unmet'
            else:
                reason = self._unit_constraint(session, v, now_ms, index)
            partner_kind = 'review' if units[v].introduced else 'introduction'
            cost = anchor.cost_seconds
            if reason is None:
                share = self.alpha * self._standalone_cost(v, c.attached.target_skill, c.attached.format, partner_kind, known_costs)
                cost = anchor.cost_seconds + share
                if cost > session.remaining_seconds:
                    reason = 'time_infeasible'
                elif now_ms + round(cost * 1000) >= session.horizon_at_ms:
                    reason = 'horizon_infeasible'
            if reason is None:
                due = self.reducer.predictor.due_at_ms(checkpoint.model, v, self.retention_target)
                action = FeasibleAction.model_construct(
                    candidate=c, cost_seconds=float(cost), action_kind=anchor.action_kind, due_at_ms=anchor.due_at_ms,
                    was_due=anchor.was_due, gain=0.,
                    attached=AttachedPart(action_kind=partner_kind, was_due=partner_kind == 'review' and due <= now_ms,
                                          cost_seconds=share))
                if estimated_new_seconds(action) > 0:
                    others = sum(r for unit_id, r in session.remaining_reservations.items() if unit_id not in (a.unit_id, v))
                    if estimated_new_seconds(action) > session.new_remaining:
                        reason = 'new_dose_cap'
                    elif cost + min(session.remaining_seconds, others) > session.remaining_seconds + 1e-10:
                        reason = 'review_reservation'
            if reason is not None:
                reasons.append(f'{c.item_id}:{reason}')
                continue
            alone = 0.
            if evaluate_gains:
                targets = {a.unit_id: self.weights[a.unit_id], v: self.weights[v]}
                horizon = session.horizon_at_ms
                action = action.model_copy(update={'gain': weighted_gain(self.reducer, checkpoint, c, now_ms, cost, horizon, targets)})
                alone = weighted_gain(self.reducer, checkpoint, a, now_ms, anchor.cost_seconds, horizon, targets)
                require(math.isfinite(action.gain) and math.isfinite(alone), 'Nonfinite forecast gain')
            result.append(Partner(action, alone))
        return result

    def _attached_mode(self, session: Session, checkpoint: Checkpoint, now_ms: int, variants: list[Candidate],
                       reasons: list[str]) -> Candidate | None:
        """The variant of one task whose attached slot is presented in the attached unit's own mode."""
        v = variants[0].attached.unit_id
        preferred = session.format_scope
        if preferred == 'auto':
            preferred = self._ladder(checkpoint, v, now_ms)
            if preferred == 'multiple_choice' and not any(c.attached.format == preferred for c in variants):
                preferred = 'type_form'
        found = [c for c in variants if c.attached.format == preferred]
        if not found:
            reasons.append(f'{variants[0].item_id}:format_policy')
        return found[0] if found else None

    def _attach(self, session: Session, checkpoint: Checkpoint, now_ms: int, anchor: FeasibleAction,
                known_costs: dict[str, float] | None, reasons: list[str]) -> FeasibleAction:
        """The anchor with its best accepted partner, or the anchor alone."""
        accepted = []
        for partner in self.partners(session, checkpoint, now_ms, anchor, known_costs, reasons=reasons):
            action = partner.action
            verdict = partner_verdict(self.rule, action.gain, action.cost_seconds, partner.alone_gain, anchor.cost_seconds)
            reasons.append(f'{action.candidate.item_id}:partner_{verdict}')
            if verdict == 'attach':
                accepted.append(partner)
        if not accepted:
            return anchor
        units = {u.unit_id: u for u in checkpoint.model.units}

        def order(p: Partner):
            c = p.action.candidate
            v = c.attached.unit_id
            by_skill, by_surface = self._served(session)
            skill, surface = self._slot_facts(c)[1]
            marginal = (p.action.gain - p.alone_gain) / (p.action.cost_seconds - anchor.cost_seconds)
            due = self.reducer.predictor.due_at_ms(checkpoint.model, v, self.retention_target) if units[v].introduced else math.inf
            return (-marginal, due, by_skill.get(skill, -1), by_surface.get(surface, -1), _hash(session.id, v), c.identity)

        return min(accepted, key=order).action

    def choose(self, session: Session, checkpoint: Checkpoint, now_ms: int,
               known_costs: dict[str, float] | None = None) -> Selection:
        session, feasible, reasons = self.feasible(session, checkpoint, now_ms, known_costs)
        reasons.extend(f'{unit_id}:no_one_slot_anchor' for unit_id in self.unanchored)
        chosen, aging = self._anchor(session, feasible, reasons, {u.unit_id for u in checkpoint.model.units if u.introduced})
        if chosen is None:
            reasons.append('no_feasible_nonnegative_action')
        else:
            chosen = self._attach(session, checkpoint, now_ms, chosen, known_costs, reasons)
        return self.selection(session, checkpoint, now_ms, feasible, chosen, aging, reasons)

    def selection(self, session: Session, checkpoint: Checkpoint, now_ms: int, feasible: list[FeasibleAction],
                  chosen: FeasibleAction | None, aging: bool, reasons: list[str]) -> Selection:
        item_ids = [a.candidate.item_id for a in feasible]
        if chosen is not None and chosen.candidate.attached is not None:
            c = chosen.candidate
            require(any((a.candidate.unit_id, a.candidate.target_skill, a.candidate.format) == (c.unit_id, c.target_skill, c.format)
                        for a in feasible), 'Composite action has no feasible anchor')
            item_ids.append(c.item_id)
        else:
            require(chosen is None or chosen in feasible, 'Chosen action was not feasible')
        return self._record(session, checkpoint, now_ms, item_ids, chosen, aging, reasons, policy_version=self.policy_version)
