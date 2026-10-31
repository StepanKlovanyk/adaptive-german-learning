"""Explicit binary-recall forecast; no fabricated grammatical failure branch."""
from __future__ import annotations

import math
from itertools import product
from typing import Literal, NamedTuple

from pydantic import Field, model_validator

from delearn.domain.boundaries import validate_pair
from delearn.domain.contracts import (EvidenceAtom, Exercise, Format, ID, LearningEvent,
                                      Strict, TaskBankItem, require)
from delearn.domain.slot_credit import credit_task
from delearn.domain.replay import event_hash
from delearn.domain.task import Slot, Task, task_from_bank
from delearn.domain.evidence import assessed_features
from delearn.learning.predictor import FrozenHLR
from delearn.learning.state import MAX_CHOICES, Checkpoint, EffectiveEvent, Reducer, projections
from delearn.repro import digest

FORECAST_KERNEL = 'binary_recall_v1'
JOINT_KERNEL = 'binary_recall_v2'


def _choice_contract(format: str, choice_count: int, certified_distractors: bool) -> None:
    require((format == 'type_form' and choice_count == 0)
            or (format == 'multiple_choice' and 2 <= choice_count <= MAX_CHOICES and certified_distractors),
            'Multiple choice requires certified alternatives')


class AttachedSlot(Strict):
    """The second slot of a composite action: its unit, skill and the way it is presented."""

    unit_id: ID
    target_skill: ID
    format: Format
    choice_count: int = Field(ge=0, le=MAX_CHOICES)
    certified_distractors: bool = False

    @model_validator(mode='after')
    def format_contract(self):
        _choice_contract(self.format, self.choice_count, self.certified_distractors)
        return self


class Candidate(Strict):
    item_id: ID
    revision: int = Field(ge=1)
    unit_id: ID
    target_skill: ID
    format: Format
    choice_count: int = Field(ge=0, le=MAX_CHOICES)
    certified_distractors: bool = False
    ready: bool = True
    # A composite action: item_id is then the two-slot task and the fields above describe its anchor slot.
    attached: AttachedSlot | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode='after')
    def format_contract(self):
        _choice_contract(self.format, self.choice_count, self.certified_distractors)
        return self

    @property
    def identity(self) -> str:
        base = f'{self.item_id}|{self.revision}|{self.format}'
        return base if self.attached is None else f'{base}|{self.attached.format}'

    @property
    def unit_ids(self) -> tuple[str, ...]:
        return (self.unit_id,) if self.attached is None else (self.unit_id, self.attached.unit_id)

    @classmethod
    def from_task(cls, task: Task, mode: str | None = None) -> Candidate:
        require(task.status == 'ready', 'Only validated ready tasks may be scheduled')
        require(len(task.slots) == 1, 'Only one-slot tasks can be scheduled')
        slot = task.slots[0]
        mode = mode or slot.mode
        require(mode == 'type_form' or slot.mode == 'multiple_choice', 'A typing slot cannot be presented as a choice')
        return cls(item_id=task.task_id, revision=task.revision, unit_id=slot.unit.unit_id, target_skill=slot.kind,
                   format=mode, choice_count=slot.choice_count(mode), certified_distractors=mode == 'multiple_choice')

    @classmethod
    def composite(cls, task: Task, anchor_mode: str | None = None, attached_mode: str | None = None) -> Candidate:
        """A composite action from a ready two-slot task; a mode left out is the slot's own."""
        require(task.status == 'ready', 'Only validated ready tasks may be scheduled')
        require(len(task.slots) == 2, 'A composite action needs a two-slot task')
        anchor, attached = task.slots
        modes = [anchor_mode or anchor.mode, attached_mode or attached.mode]
        for slot, mode in zip(task.slots, modes):
            require(mode == 'type_form' or slot.mode == 'multiple_choice', 'A typing slot cannot be presented as a choice')
        counts = [slot.choice_count(mode) for slot, mode in zip(task.slots, modes)]
        return cls(item_id=task.task_id, revision=task.revision, unit_id=anchor.unit.unit_id, target_skill=anchor.kind,
                   format=modes[0], choice_count=counts[0], certified_distractors=modes[0] == 'multiple_choice',
                   attached=AttachedSlot(unit_id=attached.unit.unit_id, target_skill=attached.kind, format=modes[1],
                                         choice_count=counts[1], certified_distractors=modes[1] == 'multiple_choice'))

    @classmethod
    def from_bank(cls, item: TaskBankItem, exercise: Exercise) -> Candidate:
        validate_pair(exercise, item)
        return cls.from_task(task_from_bank(item, exercise))


def sealed_event(checkpoint: Checkpoint, *, answer_id: str, item: Candidate, at_ms: int,
                 kind: Literal['answer_scored', 'feedback_received'], atoms: list[EvidenceAtom],
                 exposures: list[str], v2: bool = False, presented_modes: dict[str, str] | None = None) -> EffectiveEvent:
    sequence = checkpoint.model.last_event_sequence + 1
    policy = (dict(model_policy_version='learning_state_v2', credit_policy='credit_policy_v2', presented_modes=presented_modes)
              if v2 else dict(model_policy_version=Reducer.policy_version))
    event = LearningEvent(event_id=digest([answer_id, kind]), sequence=sequence, occurred_at_ms=at_ms,
                          recorded_at_ms=at_ms, kind=kind, answer_id=answer_id,
                          diagnosis_id=digest([answer_id, 'binary_diagnosis']) if kind == 'answer_scored' else None,
                          item_id=item.item_id, item_revision=item.revision, format=item.format, atoms=atoms,
                          exposure_unit_ids=exposures, supersedes_event_id=None, **policy,
                          previous_event_sha256=checkpoint.model.event_prefix_sha256 if sequence > 1 else None,
                          event_sha256='0' * 64)
    event = LearningEvent(**{**event.model_dump(), 'event_sha256': event_hash(event)})
    return EffectiveEvent(event=event, effective_at_ms=at_ms)


def binary_events(reducer: Reducer, checkpoint: Checkpoint, item: Candidate, success: bool,
                  end_ms: int, answer_id: str) -> tuple[Checkpoint, list[EffectiveEvent]]:
    """Shared simulation observation interface, versioned independently of diagnosis."""
    key = reducer.keys[(item.item_id, item.revision)]
    require(key.target_units[0].unit_id == item.unit_id
            and item.target_skill in {c.skill for c in key.tested_constraints}, 'Candidate differs from frozen key')
    weight = (1. if item.format == 'type_form' else 1 - 1 / item.choice_count) if success else 1.
    reason = 'binary_correct' if success else 'explicit_dont_know'
    atoms = [EvidenceAtom(atom_id=digest([answer_id, 'unit']), unit_id=item.unit_id, skill=None,
                          outcome='success' if success else 'failure', weight=weight,
                          constraint_ids=[c.constraint_id for c in key.tested_constraints], reason_code=reason)]
    if success:
        assessments = assessed_features(key.tested_constraints)
        for (skill, feature), ids in sorted(assessments.items()):
            atoms.append(EvidenceAtom(atom_id=digest([answer_id, skill, feature]), unit_id=item.unit_id,
                                      skill=skill, outcome='success', weight=weight,
                                      constraint_ids=sorted(ids), reason_code=reason, assessed_feature_names=[feature]))
    scored = sealed_event(checkpoint, answer_id=answer_id, item=item, at_ms=end_ms, kind='answer_scored',
                          atoms=atoms, exposures=[item.unit_id] if success else [])
    intermediate = reducer.advance(checkpoint, scored)
    feedback = sealed_event(intermediate, answer_id=answer_id, item=item, at_ms=end_ms, kind='feedback_received',
                            atoms=[], exposures=[item.unit_id])
    return reducer.advance(intermediate, feedback), [scored, feedback]


def slot_probability(reducer: Reducer, checkpoint: Checkpoint, unit_id: str, format: str, choice_count: int, now_ms: int) -> float:
    """Success probability of one slot: recall, lifted by guessing for a choice; zero for an unintroduced unit."""
    unit = (reducer.predictor.unit_state(checkpoint.model, unit_id) if isinstance(reducer.predictor, FrozenHLR)
            else next(u for u in checkpoint.model.units if u.unit_id == unit_id))
    if not unit.introduced:
        return 0.
    recall = reducer.predictor.probability(checkpoint.model, unit_id, now_ms)
    return recall if format == 'type_form' else 1 / choice_count + (1 - 1 / choice_count) * recall


def branch_probability(reducer: Reducer, checkpoint: Checkpoint, item: Candidate, now_ms: int) -> float:
    return slot_probability(reducer, checkpoint, item.unit_id, item.format, item.choice_count, now_ms)


def expected_gain(reducer: Reducer, checkpoint: Checkpoint, item: Candidate, now_ms: int,
                  cost_seconds: float, horizon_ms: int, *, include_spillover: bool = False) -> float:
    require(cost_seconds > 0 and now_ms >= checkpoint.effective_at_ms, 'Invalid forecast time/cost')
    end_ms = now_ms + round(cost_seconds * 1000)
    require(end_ms <= horizon_ms, 'Action exceeds fixed value horizon')
    targets = sorted(reducer.predictor.encodings) if include_spillover else [item.unit_id]
    base = sum(reducer.predictor.probability(checkpoint.model, j, horizon_ms) for j in targets)
    p = branch_probability(reducer, checkpoint, item, now_ms)
    memo_key = None
    if isinstance(reducer.predictor, FrozenHLR) and not include_spillover:
        memo_key = (item.item_id, item.revision, item.unit_id, item.target_skill, item.format, item.choice_count,
                    reducer.predictor.transition_key(checkpoint.model, item.unit_id))
        with reducer.forecast_lock:
            cached = reducer.forecast_half_lives.get(memo_key)
            if cached is not None:
                reducer.forecast_half_lives.move_to_end(memo_key)
        if cached is not None:
            failure, success = (reducer.predictor.retention(h, horizon_ms-end_ms) for h in cached)
            return (1-p)*failure+p*success-base
    # A direct forecast only queries this unit. Preserve its complete feature
    # dependencies, skills and immutable cursor, but do not copy unrelated units
    # or historical delivery indexes into each hypothetical branch. The ordinary
    # reducer still validates and performs both transitions. This is not valid for
    # spillover forecasts, whose target set is the complete catalog.
    context = checkpoint if include_spillover else restricted_context(reducer, checkpoint, [item.unit_id], now_ms)
    values, half_lives = [], []
    for success in (False, True):
        if isinstance(reducer.predictor, FrozenHLR):
            # Authenticate/authorize the ordinary binary projections once per
            # immutable candidate. Counterfactuals do not commit a journal, so
            # reuse their validated supports, not fake answer ids/hash chains.
            token = item.item_id, item.revision, item.unit_id, item.target_skill, item.format, item.choice_count, success
            credited = reducer.forecast_projections.get(token)
            if credited is None:
                _, events = binary_events(reducer, context, item, success, end_ms, digest(['forecast-template', token]))
                credited = tuple(projections(events[0].event, reducer.keys[(item.item_id, item.revision)]))
                reducer.forecast_projections[token] = credited
            scored = reducer.apply_knowledge(context.model, credited, {item.unit_id} if success else set(), end_ms, materialize=False)
            after = reducer.apply_knowledge(scored, (), {item.unit_id}, end_ms, materialize=False)
        else:
            branch, _ = binary_events(reducer, context, item, success, end_ms,
                                      digest(['forecast', checkpoint.model.event_prefix_sha256, item.identity, end_ms, success]))
            after = branch.model
        if memo_key is not None:
            half_lives.append(reducer.predictor._estimate(after, item.unit_id)[0])
        values.append(sum(reducer.predictor.probability(after, j, horizon_ms) for j in targets))
    if memo_key is not None:
        with reducer.forecast_lock:
            reducer.forecast_half_lives[memo_key] = tuple(half_lives)
            if len(reducer.forecast_half_lives) > 8192:
                reducer.forecast_half_lives.popitem(last=False)
    return (1 - p) * values[0] + p * values[1] - base


class Branch(NamedTuple):
    probability: float
    events: list[EffectiveEvent]


def _slot_atoms(answer_id: str, slot: Slot, mode: str, success: bool) -> list[EvidenceAtom]:
    """The binary observation of one slot: a success credits every assessed feature, a failure only the unit."""
    constraints = slot.key.tested_constraints
    weight = (1. if mode == 'type_form' else 1 - 1 / slot.choice_count(mode)) if success else 1.
    reason = 'binary_correct' if success else 'binary_incorrect'
    unit_id = slot.unit.unit_id
    atoms = [EvidenceAtom(atom_id=digest([answer_id, unit_id, 'unit']), unit_id=unit_id, skill=None,
                          outcome='success' if success else 'failure', weight=weight,
                          constraint_ids=[c.constraint_id for c in constraints], reason_code=reason)]
    if success:
        for (skill, feature), ids in sorted(assessed_features(constraints).items()):
            atoms.append(EvidenceAtom(atom_id=digest([answer_id, unit_id, skill, feature]), unit_id=unit_id, skill=skill,
                                      outcome='success', weight=weight, constraint_ids=sorted(ids), reason_code=reason,
                                      assessed_feature_names=[feature]))
    return atoms


def _slot_input(answer_id: str, slot: Slot, mode: str, success: bool):
    """What credit_task reads for one slot: the sub-choice results of a choice slot, else the slot's binary atoms."""
    if slot.sub_choices and mode == 'multiple_choice':
        return {sub.sub_id: 'right' if success else 'wrong' for sub in slot.sub_choices}
    return _slot_atoms(answer_id, slot, mode, success)


def outcome_branches(reducer: Reducer, checkpoint: Checkpoint, item: Candidate, now_ms: int, end_ms: int,
                     answer_id: str) -> list[Branch]:
    """Kernel ``binary_recall_v2``: the outcome branches of a planned action, one or two slots, as (probability, events).

    A one-slot action gives the two ``binary_events`` branches (failure, success). A composite action gives the four
    joint branches (anchor, attached) in the order failure/failure, failure/success, success/failure, success/success;
    the slots are independent given the learner state. Each branch is a v2 answer and its feedback; the events are
    sealed against ``checkpoint`` and applied with ``reducer.advance``.
    """
    if item.attached is None:
        p = branch_probability(reducer, checkpoint, item, now_ms)
        return [Branch(1 - p, binary_events(reducer, checkpoint, item, False, end_ms, digest([answer_id, False]))[1]),
                Branch(p, binary_events(reducer, checkpoint, item, True, end_ms, digest([answer_id, True]))[1])]
    task = reducer.tasks.get((item.item_id, item.revision))
    require(task is not None and len(task.slots) == 2, 'Composite action differs from its frozen two-slot task')
    slots = list(zip(task.slots, (item.format, item.attached.format), (item.choice_count, item.attached.choice_count)))
    require([slot.unit.unit_id for slot, _, _ in slots] == [item.unit_id, item.attached.unit_id]
            and [slot.kind for slot, _, _ in slots] == [item.target_skill, item.attached.target_skill]
            and all(mode == 'type_form' or slot.mode == 'multiple_choice' for slot, mode, _ in slots)
            and all(count == slot.choice_count(mode) for slot, mode, count in slots),
            'Composite action differs from its frozen two-slot task')
    p = [slot_probability(reducer, checkpoint, slot.unit.unit_id, mode, count, now_ms) for slot, mode, count in slots]
    modes = {slot.slot_id: mode for slot, mode, _ in slots}
    result = []
    for outcome in product((False, True), repeat=2):
        branch_id = digest([answer_id, *outcome])
        atoms = credit_task(branch_id, task, [_slot_input(branch_id, slot, mode, ok) for (slot, mode, _), ok in zip(slots, outcome)],
                            modes=modes)
        wins = [a.unit_id for a in atoms if a.skill is None and a.outcome == 'success']
        scored = sealed_event(checkpoint, answer_id=branch_id, item=item, at_ms=end_ms, kind='answer_scored', atoms=atoms,
                              exposures=wins, v2=True, presented_modes=modes)
        feedback = sealed_event(reducer.advance(checkpoint, scored), answer_id=branch_id, item=item, at_ms=end_ms,
                                kind='feedback_received', atoms=[], exposures=list(item.unit_ids), v2=True)
        result.append(Branch(math.prod(q if ok else 1 - q for q, ok in zip(p, outcome)), [scored, feedback]))
    return result


def restricted_context(reducer: Reducer, checkpoint: Checkpoint, unit_ids, now_ms: int) -> Checkpoint:
    """The checkpoint cut down to the given units, their lemma and morph aggregates and the full skill state.

    A forecast that queries only these units gets the same predictions and projections as on the full checkpoint.
    """
    if isinstance(reducer.predictor, FrozenHLR):
        model = reducer.predictor.restricted_state(checkpoint.model, unit_ids)
    else:
        encodings = [reducer.predictor.encodings[u] for u in unit_ids]
        lemmas = {e.unit.lemma_id for e in encodings}
        tags = {t for e in encodings for t in e.tags}
        model = checkpoint.model.model_copy(update={
            'units': [u for u in checkpoint.model.units if u.unit_id in set(unit_ids)],
            'aggregate_history': [h for h in checkpoint.model.aggregate_history
                                  if (h.namespace == 'lemma' and h.key in lemmas) or (h.namespace == 'morph' and h.key in tags)],
            'pending_feedback_answer_ids': [],
        })
    return checkpoint.model_copy(update={'model': model, 'effective_at_ms': now_ms,
                                         'answers': {}, 'event_hashes': {}, 'voided_event_ids': []})


def weighted_gain(reducer: Reducer, checkpoint: Checkpoint, item: Candidate, now_ms: int, cost_seconds: float,
                  horizon_ms: int, weights: dict[str, float]) -> float:
    """Expected change of ``sum_j weights[j] * recall_j(horizon)`` over the branches of the action.

    Not memoized: the targets may include a unit the action does not train, so the one-unit transition key
    that ``expected_gain`` caches by does not cover it.
    """
    require(cost_seconds > 0 and now_ms >= checkpoint.effective_at_ms, 'Invalid forecast time/cost')
    end_ms = now_ms + round(cost_seconds * 1000)
    require(end_ms <= horizon_ms, 'Action exceeds fixed value horizon')
    context = restricted_context(reducer, checkpoint, sorted({*weights, *item.unit_ids}), now_ms)

    def value(state: Checkpoint) -> float:
        return sum(w * reducer.predictor.probability(state.model, j, horizon_ms) for j, w in weights.items())

    gain = -value(context)
    answer_id = digest(['forecast', checkpoint.model.event_prefix_sha256, item.identity, end_ms])
    for probability, events in outcome_branches(reducer, context, item, now_ms, end_ms, answer_id):
        if probability == 0:
            continue
        after = context
        for event in events:
            after = reducer.advance(after, event)
        gain += probability * value(after)
    return gain
