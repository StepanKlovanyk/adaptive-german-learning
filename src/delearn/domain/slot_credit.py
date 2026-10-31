"""Credit policy v2: the evidence atoms of one answer to a task with one or two scored slots.

A plain slot brings the atoms its kind's credit rule produced for its own answer; a slot with sub-choices brings
one result per sub-choice. This module folds them into the atoms of the whole answer; the learner state reads them
back through ``learning.state.task_projections``.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Literal

from delearn.domain.contracts import EvidenceAtom, require
from delearn.domain.evidence import assessed_features
from delearn.domain.task import Slot, Task
from delearn.repro import digest

SubResult = Literal['right', 'wrong', 'unresolved']
SlotInput = list[EvidenceAtom] | Mapping[str, SubResult] | None


def _atom(answer_id: str, slot: Slot, skill: str | None, feature: str | None, outcome: str, weight: float,
          reason: str) -> EvidenceAtom:
    constraints = sorted(c.constraint_id for c in slot.key.tested_constraints)
    if skill is None:
        return EvidenceAtom(atom_id=digest([answer_id, slot.unit.unit_id, 'unit']), unit_id=slot.unit.unit_id, skill=None,
                            outcome=outcome, weight=weight, constraint_ids=constraints, reason_code=reason,
                            assessment_id=constraints[0], assessed_atom_name='unit_recall')
    ids = assessed_features(slot.key.tested_constraints)[(skill, feature)]
    return EvidenceAtom(atom_id=digest([answer_id, slot.unit.unit_id, skill, feature]), unit_id=slot.unit.unit_id,
                        skill=skill, outcome=outcome, weight=weight, constraint_ids=ids, reason_code=reason,
                        assessed_feature_names=[feature], assessment_id=ids[0], assessed_atom_name=feature)


def _by_sub_choices(slot: Slot, modes: Mapping[str, str] | None) -> bool:
    """A sub-choice slot answered as a choice credits its sub-choices; presented as typing it is a plain slot."""
    return bool(slot.sub_choices) and (modes is None or modes[slot.slot_id] == 'multiple_choice')


def _neutral(answer_id: str, slot: Slot, reason: str, by_sub_choices: bool) -> list[EvidenceAtom]:
    """Dependency: nothing is credited, but the unit atom stays so that feedback acknowledges the slot."""
    pairs = [(s.skill, s.feature) for s in slot.sub_choices] if by_sub_choices else sorted(assessed_features(slot.key.tested_constraints))
    return [_atom(answer_id, slot, None, None, 'neutral', 0., reason),
            *(_atom(answer_id, slot, skill, feature, 'neutral', 0., reason) for skill, feature in pairs)]


def _sub_choices(answer_id: str, slot: Slot, results: Mapping[str, SubResult]) -> list[EvidenceAtom]:
    """A feature atom per sub-choice and the unit atom of their conjunction."""
    require(set(results) == {s.sub_id for s in slot.sub_choices}, 'One result per sub-choice required')
    features, outcomes = [], set()
    for sub in slot.sub_choices:
        result = results[sub.sub_id]
        outcome, weight = {'right': ('success', 1 - 1 / sub.options), 'wrong': ('failure', 1.),
                           'unresolved': ('neutral', 0.)}[result]
        outcomes.add(outcome)
        features.append(_atom(answer_id, slot, sub.skill, sub.feature, outcome, weight, f'sub_choice_{result}'))
    if 'failure' in outcomes:
        unit = ('failure', 1., 'sub_choice_wrong')
    elif 'neutral' in outcomes:
        unit = ('neutral', 0., 'sub_choice_unresolved')
    else:
        unit = ('success', 1 - 1 / math.prod(s.options for s in slot.sub_choices), 'sub_choices_right')
    return [_atom(answer_id, slot, None, None, *unit), *features]


def credit_task(answer_id: str, task: Task, slot_inputs: Sequence[SlotInput], *, dont_know: bool = False,
                modes: Mapping[str, str] | None = None) -> list[EvidenceAtom]:
    """The atoms of an answer to a task, one input per slot.

    A plain slot's input is the atom list of its kind's credit rule for that slot's answer (empty: invalid item, so
    the whole answer has no atoms, whatever the dependency or a don't know); a sub-choice slot's input maps each
    sub-choice to right, wrong or unresolved. Other inputs are not read for a slot that its dependency neutralizes or
    when the whole answer is a don't know. ``modes`` are the presented modes by slot id: a sub-choice slot presented
    as typing is a plain slot and takes the atom list of its kind's credit rule.
    """
    require(len(slot_inputs) == len(task.slots), 'One input per slot required')
    if any(not _by_sub_choices(slot, modes) and given is not None and len(given) == 0 for slot, given in zip(task.slots, slot_inputs)):
        return []
    atoms: list[EvidenceAtom] = []
    anchor_solved = False
    for index, (slot, given) in enumerate(zip(task.slots, slot_inputs)):
        if index == 1 and slot.depends_on is not None and not anchor_solved:
            slot_atoms = _neutral(answer_id, slot, 'anchor_not_solved', _by_sub_choices(slot, modes))
        elif dont_know:
            slot_atoms = [_atom(answer_id, slot, None, None, 'failure', 1., 'explicit_dont_know')]
        elif _by_sub_choices(slot, modes):
            slot_atoms = _sub_choices(answer_id, slot, given)
        else:
            slot_atoms = list(given)
            require(len([a for a in slot_atoms if a.skill is None]) == 1 and all(a.unit_id == slot.unit.unit_id for a in slot_atoms),
                    'A plain slot brings one unit atom and atoms of its own unit')
        if index == 0:
            anchor_solved = next(a for a in slot_atoms if a.skill is None).outcome == 'success'
        atoms.extend(slot_atoms)
    return atoms
