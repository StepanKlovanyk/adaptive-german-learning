"""Explicit binary-recall forecast; no fabricated grammatical failure branch."""
from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from delearn.domain.boundaries import validate_pair
from delearn.domain.contracts import (EvidenceAtom, Exercise, Format, ID, LearningEvent, Skill,
                                      Strict, TaskBankItem, require)
from delearn.domain.replay import event_hash
from delearn.learning.predictor import FrozenHLR
from delearn.learning.state import Checkpoint, EffectiveEvent, Reducer, projections
from delearn.repro import digest

FORECAST_KERNEL = 'binary_recall_v1'


class Candidate(Strict):
    item_id: ID
    revision: int = Field(ge=1)
    unit_id: ID
    target_skill: Skill
    format: Format
    choice_count: int = Field(ge=0, le=4)
    certified_distractors: bool = False
    ready: bool = True

    @model_validator(mode='after')
    def format_contract(self):
        require((self.format == 'type_form' and self.choice_count == 0)
                or (self.format == 'multiple_choice' and 2 <= self.choice_count <= 4 and self.certified_distractors),
                'Multiple choice requires certified alternatives')
        return self

    @property
    def identity(self) -> str:
        return f'{self.item_id}|{self.revision}|{self.format}'

    @classmethod
    def from_bank(cls, item: TaskBankItem, exercise: Exercise) -> Candidate:
        validate_pair(exercise, item)
        require(item.status == 'ready', 'Only validated ready bank items may be scheduled')
        return cls(item_id=item.item_id, revision=item.revision, unit_id=item.answer_key.target_units[0].unit_id,
                   target_skill=item.target_skill, format=exercise.format, choice_count=len(exercise.choices),
                   certified_distractors=exercise.format == 'multiple_choice')


def sealed_event(checkpoint: Checkpoint, *, answer_id: str, item: Candidate, at_ms: int,
                 kind: Literal['answer_scored', 'feedback_received'], atoms: list[EvidenceAtom],
                 exposures: list[str]) -> EffectiveEvent:
    sequence = checkpoint.model.last_event_sequence + 1
    event = LearningEvent(event_id=digest([answer_id, kind]), sequence=sequence, occurred_at_ms=at_ms,
                          recorded_at_ms=at_ms, kind=kind, answer_id=answer_id,
                          diagnosis_id=digest([answer_id, 'binary_diagnosis']) if kind == 'answer_scored' else None,
                          item_id=item.item_id, item_revision=item.revision, format=item.format, atoms=atoms,
                          exposure_unit_ids=exposures, supersedes_event_id=None, model_policy_version=Reducer.policy_version,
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
        assessments = {}
        for constraint in key.tested_constraints:
            for feature in constraint.assessed_feature_names:
                if feature == 'licensed_form':
                    continue  # Form licensing is not an observed categorical morphology tag.
                assessments.setdefault((constraint.skill, feature), []).append(constraint.constraint_id)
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


def branch_probability(reducer: Reducer, checkpoint: Checkpoint, item: Candidate, now_ms: int) -> float:
    unit = (reducer.predictor.unit_state(checkpoint.model, item.unit_id) if isinstance(reducer.predictor, FrozenHLR)
            else next(u for u in checkpoint.model.units if u.unit_id == item.unit_id))
    if not unit.introduced:
        return 0.
    recall = reducer.predictor.probability(checkpoint.model, item.unit_id, now_ms)
    return recall if item.format == 'type_form' else 1 / item.choice_count + (1 - 1 / item.choice_count) * recall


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
    context = checkpoint
    if not include_spillover:
        encoding = reducer.predictor.encodings[item.unit_id]
        if isinstance(reducer.predictor, FrozenHLR):
            model = reducer.predictor.direct_state(checkpoint.model, item.unit_id)
        else:
            model = checkpoint.model.model_copy(update={
                'units': [u for u in checkpoint.model.units if u.unit_id == item.unit_id],
                'aggregate_history': [h for h in checkpoint.model.aggregate_history
                                      if (h.namespace == 'lemma' and h.key == encoding.unit.lemma_id)
                                      or (h.namespace == 'morph' and h.key in encoding.tags)],
                'pending_feedback_answer_ids': [],
            })
        context = checkpoint.model_copy(update={'model': model, 'effective_at_ms': now_ms,
                                                'answers': {}, 'event_hashes': {}, 'voided_event_ids': []})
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
