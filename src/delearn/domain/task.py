"""Task envelope v2: a task holds one or two slots, each with its unit, kind, mode and key.

Today's one-gap tasks pass through ``task_from_bank`` and ``task_to_bank`` without losing a field, so unit
ids, answer keys and stored records stay those of the bank. This step schedules one-slot tasks only.
"""
from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import Field, model_validator

from delearn.domain.contracts import (
    AnswerKey, BankStatus, Choice, Digest, Exercise, Feature, Format, ID, Millis, NonNeg, SourceKind, SourceRef, Strict,
    TaskBankItem, Topic, UnitRef, ValidationStage, hint_lemma, require, unique,
)
from delearn.domain.boundaries import validate_choices
from delearn.domain.evidence import assessed_features
from delearn.domain.kinds import LATEST, home, registry

ONE_SLOT_ID = 'gap'  # the marker of today's single gap: {gap}


class SubChoice(Strict):
    """One option list of a choice slot, answered together with the others; it tests one assessed (skill, feature) of the key."""

    sub_id: ID
    options: Annotated[int, Field(ge=2, le=4)]
    skill: ID
    feature: Feature
    # The public option texts, when the task is stored with them; absent from the serialization when unused.
    choices: list[Choice] = Field(default_factory=list, exclude_if=lambda value: not value)

    @model_validator(mode='after')
    def public_options(self):
        if self.choices:
            require(len(self.choices) == self.options, 'A sub-choice lists exactly its options')
            unique([c.choice_id for c in self.choices], 'sub-choice option IDs')
            unique([c.text for c in self.choices], 'sub-choice option surfaces')
        return self


class Slot(Strict):
    slot_id: ID
    kind: ID            # slot kind of the task's kind registry
    mode: Format
    unit: UnitRef
    choices: list[Choice]
    key: AnswerKey
    # Absent from the serialization when unused, so one-slot tasks keep their stored bytes.
    depends_on: ID | None = Field(default=None, exclude_if=lambda value: value is None)
    sub_choices: list[SubChoice] = Field(default_factory=list, exclude_if=lambda value: not value)

    @model_validator(mode='after')
    def slot_contract(self):
        require(self.key.target_units == [self.unit], 'A slot key targets exactly the slot unit')
        require(self.kind in {c.skill for c in self.key.tested_constraints}, 'Slot kind is not tested by its key')
        if self.sub_choices:
            # The option lists come with the stacked task; a sub-choice slot is a choice slot with no flat choices.
            require(self.mode == 'multiple_choice' and not self.choices, 'Sub-choices belong to a choice slot without flat choices')
            require(len(self.sub_choices) <= 2, 'A slot has at most two sub-choices')
            unique([s.sub_id for s in self.sub_choices], 'sub-choice IDs')
            unique([s.feature for s in self.sub_choices], 'sub-choice features')
            assessed = assessed_features(self.key.tested_constraints)
            require(all((s.skill, s.feature) in assessed for s in self.sub_choices), 'Sub-choice is not an assessed feature of the key')
            return self
        require((self.mode == 'type_form' and not self.choices) or (self.mode == 'multiple_choice' and 2 <= len(self.choices) <= 4),
                'Multiple choice requires 2..4 choices and typing none')
        if self.mode == 'multiple_choice':
            validate_choices(self.choices, self.key)
        return self

    def choice_count(self, mode: str) -> int:
        """The options a learner picks among when the slot is presented in ``mode``: the flat choices, or the joint
        combinations of its sub-choices; none for typing."""
        if mode != 'multiple_choice':
            return 0
        return math.prod(s.options for s in self.sub_choices) if self.sub_choices else len(self.choices)


class BankRecord(Strict):
    """The presentation and bank-item fields of a v1 pair that no slot owns; carried so the adapter is lossless."""

    presentation_id: ID
    exercise_topics: list[Topic]
    attribution: list[str]
    estimated_seconds: NonNeg
    expires_at_ms: Millis | None
    exercise_template_sha256: Digest
    source_kind: SourceKind
    sources: list[SourceRef]
    validation: list[ValidationStage]
    topics: list[Topic]
    source_sentence_cluster_id: ID
    generator_call_id: ID | None
    judge_model_identity: str | None
    created_at_ms: Millis
    updated_at_ms: Millis
    quarantine_reason: ID | None


class Task(Strict):
    schema_version: Literal["2.0"] = "2.0"
    registry_id: ID
    task_id: ID
    revision: Annotated[int, Field(ge=1)]
    status: BankStatus
    sentence_with_marker: str   # one literal {slot_id} marker per slot
    slots: list[Slot] = Field(min_length=1, max_length=2)
    bank: BankRecord | None     # absent for tasks built from a frozen key alone (simulation, fixtures)

    @model_validator(mode='after')
    def envelope(self):
        kinds = registry(self.registry_id)
        unique([s.slot_id for s in self.slots], 'slot IDs')
        unique([s.unit.unit_id for s in self.slots], 'slot units')
        for slot in self.slots:
            kinds.slot(slot.kind)
            require(self.sentence_with_marker.count('{' + slot.slot_id + '}') == 1, 'Exactly one marker per slot required')
        require(self.slots[0].depends_on is None, 'The anchor slot depends on nothing')
        require(all(s.depends_on == self.slots[0].slot_id for s in self.slots[1:] if s.depends_on is not None),
                'Only the attached slot may depend, and only on the anchor')
        return self


def task_from_bank(item: TaskBankItem, exercise: Exercise) -> Task:
    """The one-slot adapter: a v1 item and its public exercise as a v2 task."""
    key = item.answer_key
    require(len(key.target_units) == 1, 'The one-slot adapter requires exactly one target unit')
    unit = key.target_units[0]
    require(exercise.exercise_id == item.item_id and exercise.revision == item.revision, 'Exercise/item revision mismatch')
    kind = LATEST.slot(item.target_skill)
    require(exercise.instruction_code == kind.instruction_code and exercise.target_lemma == (hint_lemma(key) if kind.lemma_hint else None),
            'Exercise differs from the slot it derives')
    return Task(
        registry_id=home(item.target_skill).registry_id, task_id=item.item_id, revision=item.revision, status=item.status,
        sentence_with_marker=exercise.sentence_with_marker,
        slots=[Slot(slot_id=ONE_SLOT_ID, kind=item.target_skill, mode=exercise.format, unit=unit, choices=exercise.choices, key=key)],
        bank=BankRecord(
            presentation_id=exercise.presentation_id, exercise_topics=exercise.topics, attribution=exercise.attribution,
            estimated_seconds=exercise.estimated_seconds, expires_at_ms=exercise.expires_at_ms,
            exercise_template_sha256=item.exercise_template_sha256, source_kind=item.source_kind, sources=item.sources,
            validation=item.validation, topics=item.topics, source_sentence_cluster_id=item.source_sentence_cluster_id,
            generator_call_id=item.generator_call_id, judge_model_identity=item.judge_model_identity,
            created_at_ms=item.created_at_ms, updated_at_ms=item.updated_at_ms, quarantine_reason=item.quarantine_reason))


def task_to_bank(task: Task) -> tuple[TaskBankItem, Exercise]:
    """Inverse of ``task_from_bank``."""
    require(task.bank is not None and len(task.slots) == 1, 'Only a banked one-slot task has a v1 form')
    slot, bank = task.slots[0], task.bank
    kind = registry(task.registry_id).slot(slot.kind)
    item = TaskBankItem(
        item_id=task.task_id, revision=task.revision, exercise_template_sha256=bank.exercise_template_sha256,
        answer_key=slot.key, source_kind=bank.source_kind, sources=bank.sources, status=task.status,
        validation=bank.validation, target_skill=slot.kind, topics=bank.topics,
        source_sentence_cluster_id=bank.source_sentence_cluster_id, generator_call_id=bank.generator_call_id,
        judge_model_identity=bank.judge_model_identity, created_at_ms=bank.created_at_ms,
        updated_at_ms=bank.updated_at_ms, quarantine_reason=bank.quarantine_reason)
    exercise = Exercise(
        exercise_id=task.task_id, revision=task.revision, presentation_id=bank.presentation_id, format=slot.mode,
        sentence_with_marker=task.sentence_with_marker, instruction_code=kind.instruction_code,
        target_lemma=hint_lemma(slot.key) if kind.lemma_hint else None, choices=slot.choices, topics=bank.exercise_topics, attribution=bank.attribution,
        estimated_seconds=bank.estimated_seconds, expires_at_ms=bank.expires_at_ms)
    return item, exercise


def task_from_key(key: AnswerKey, kind: str) -> Task:
    """A ready one-slot typing task straight from a frozen key, as the simulator and math fixtures use."""
    require(len(key.target_units) == 1, 'A one-slot task requires exactly one target unit')
    return Task(
        registry_id=home(kind).registry_id, task_id=key.exercise_id, revision=key.revision, status='ready',
        sentence_with_marker=key.masked_sentence(),
        slots=[Slot(slot_id=ONE_SLOT_ID, kind=kind, mode='type_form', unit=key.target_units[0], choices=[], key=key)],
        bank=None)
