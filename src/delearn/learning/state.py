"""One pure event reducer for online learning, replay and binary forecasts.

Effective time is an explicit envelope, not a replacement for raw event times.
The envelope and checkpoint must be persisted together by callers using imports.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from threading import RLock
from typing import Literal

from pydantic import Field, model_validator

from delearn.domain.contracts import (SKILLS, AnswerKey, Constraint, Digest, EvidenceAtom, HistoryEntry, ID, LearningEvent,
                                      Millis, ModelState, Prob, Strict, UnitRef, UnitState, is_rule_cell, require)
from delearn.domain.replay import ZERO_HASH, event_hash, verify_chain
from delearn.domain.task import Slot, Task
from delearn.knowledge.pfa import priors, update
from delearn.learning.predictor import RecallPredictor
from delearn.repro import digest


MAX_CHOICES = 16  # joint combinations of the sub-choices of one slot: at most 4 x 4


class EffectiveEvent(Strict):
    event: LearningEvent
    effective_at_ms: Millis


class AssessmentSupport(Strict):
    atom_id: ID
    assessment_id: ID
    assessed_atom_name: ID


class Projection(Strict):
    answer_id: ID
    namespace: Literal['unit', 'skill', 'lemma', 'morph']
    target: ID
    outcome: Literal['success', 'failure']
    weight: Prob
    support: list[AssessmentSupport]


class ScoredAnswer(Strict):
    answer_id: ID
    event_id: ID
    item_id: ID
    item_revision: int
    unit_ids: list[ID]
    acknowledged: bool = False
    # The reducer policy of a v2 answer; absent for v1 answers, so their checkpoints keep their bytes.
    policy: str | None = Field(default=None, exclude_if=lambda value: value is None)


class Checkpoint(Strict):
    model: ModelState
    effective_at_ms: Millis
    # Canonical digests make duplicate deliveries harmless, not extra observations.
    event_hashes: dict[str, Digest] = Field(default_factory=dict)
    answers: dict[str, ScoredAnswer] = Field(default_factory=dict)
    voided_event_ids: list[ID] = Field(default_factory=list)

    @model_validator(mode='after')
    def causal_clocks(self):
        require(all(u.introduced == (u.last_exposure_at_ms is not None) for u in self.model.units),
                'Introduction flag differs from exposure clock')
        require(all(u.last_exposure_at_ms is None or u.last_exposure_at_ms <= self.effective_at_ms
                    for u in self.model.units), 'Impossible future exposure clock in checkpoint')
        require(all(s.mass_as_of_ms <= self.effective_at_ms for s in self.model.skills),
                'Skill clock exceeds effective checkpoint time')
        return self


class PredictionSnapshot(Strict):
    prediction_state_revision: int
    prediction_last_event_sequence: int
    prediction_event_prefix_sha256: Digest
    prediction_at_ms: Millis
    predictor_artifact_sha256: Digest
    unit_id: ID
    recall_probability: Prob


def snapshot(checkpoint: Checkpoint, predictor: RecallPredictor, unit_id: str, at_ms: int) -> PredictionSnapshot:
    require(at_ms >= checkpoint.effective_at_ms, 'Prediction predates committed effective time')
    state = checkpoint.model
    require(state.model_artifact_sha256 == predictor.artifact_sha256
            and state.feature_schema_sha256 == predictor.feature_schema_sha256, 'Snapshot uses another predictor')
    return PredictionSnapshot(prediction_state_revision=state.state_revision,
                              prediction_last_event_sequence=state.last_event_sequence,
                              prediction_event_prefix_sha256=state.event_prefix_sha256,
                              prediction_at_ms=at_ms, predictor_artifact_sha256=predictor.artifact_sha256,
                              unit_id=unit_id, recall_probability=predictor.probability(state, unit_id, at_ms))


def initial(predictor: RecallPredictor, at_ms: int = 0) -> Checkpoint:
    state = ModelState(state_revision=0, last_event_sequence=0, model_artifact_sha256=predictor.artifact_sha256,
                       feature_schema_sha256=predictor.feature_schema_sha256, event_prefix_sha256=ZERO_HASH,
                       units=[], skills=priors(at_ms), aggregate_history=[], pending_feedback_answer_ids=[])
    units = []
    for unit_id in sorted(predictor.encodings):
        h, features = predictor.half_life(state, unit_id)
        units.append(UnitState(unit_id=unit_id, weighted_successes=0., weighted_failures=0.,
                               last_exposure_at_ms=None, introduced=False, half_life_days=h,
                               feature_vector_sha256=features))
    return Checkpoint(model=ModelState(**{**state.model_dump(), 'units': units}), effective_at_ms=at_ms)


def _tracked(skill: str) -> bool:
    """Only the seven grammar skills have a learner skill state; lexical sub-choice atoms project to units alone."""
    return skill in SKILLS


def _atom_targets(atom: EvidenceAtom, unit: UnitRef,
                  constraints: dict[str, Constraint]) -> list[tuple[str, str, list[AssessmentSupport]]]:
    """Authenticate one atom against its frozen key and list the (namespace, target, support) it can project to."""
    unit_id, lemma_id = unit.unit_id, unit.lemma_id
    require(atom.unit_id == unit_id, 'Evidence belongs to an unassessed unit')
    require(set(atom.constraint_ids) <= set(constraints), 'Evidence references an unassessed constraint')
    require(atom.assessment_id is None or atom.assessment_id in atom.constraint_ids,
            'Assessment identity differs from supporting constraints')
    if atom.skill is None:
        support = [AssessmentSupport(atom_id=atom.atom_id, assessment_id=c,
                                     assessed_atom_name=atom.assessed_atom_name or 'unit')
                   for c in atom.constraint_ids]
        return [('unit', atom.unit_id, support), ('lemma', lemma_id, support)]
    authorized = [constraints[c] for c in atom.constraint_ids]
    # A rule cell is shared by many hosts, so its constraint names the host word, not the cell's own lemma.
    require(all(c.skill == atom.skill and (c.target_lemma_id == lemma_id or is_rule_cell(unit)) for c in authorized),
            'Skill evidence differs from frozen assessment')
    require(set(atom.assessed_feature_names) <= {f for c in authorized for f in c.assessed_feature_names},
            'Incidental features cannot receive history credit')
    support = [AssessmentSupport(atom_id=atom.atom_id, assessment_id=c.constraint_id,
                                 assessed_atom_name=atom.assessed_atom_name or f)
               for c in authorized for f in (atom.assessed_feature_names or ['skill_incompatibility'])
               if f in c.assessed_feature_names or f == 'skill_incompatibility']
    if not _tracked(atom.skill):
        return []
    targets = [('skill', atom.skill, support)]
    for c in authorized:
        for feature in atom.assessed_feature_names:
            if feature not in c.assessed_feature_names:
                continue
            # A categorical target is expected, never the observed wrong tag.
            value = getattr(c.expected_morph, feature, None)
            if value is not None:
                targets.append(('morph', f'{feature}:{value}',
                                [AssessmentSupport(atom_id=atom.atom_id, assessment_id=c.constraint_id,
                                                   assessed_atom_name=feature)]))
    return targets


def _merge(merged: dict, answer_id: str, namespace: str, name: str, atom: EvidenceAtom,
           supports: list[AssessmentSupport]) -> None:
    """Fold one non-neutral atom into the projection of its (namespace, target); neutral atoms never project."""
    if atom.outcome == 'neutral':
        return
    existing = merged.get((namespace, name))
    if existing is not None:
        require(existing['outcome'] == atom.outcome and existing['weight'] == atom.weight,
                'Conflicting outcome or weight on one answer projection')
        existing['support'].extend(supports)
    else:
        merged[(namespace, name)] = dict(answer_id=answer_id, namespace=namespace, target=name,
                                         outcome=atom.outcome, weight=atom.weight, support=list(supports))


def _finish(merged: dict) -> list[Projection]:
    result = []
    for pair in sorted(merged):
        value = merged[pair]
        supports = {(s.atom_id, s.assessment_id, s.assessed_atom_name): s for s in value['support']}
        result.append(Projection(**{**value, 'support': [supports[k] for k in sorted(supports)]}))
    return result


def projections(event: LearningEvent, key: AnswerKey) -> list[Projection]:
    """Reduce supporting atoms once per answer/target, rejecting conflicting mass.

    The frozen key authorizes every skill and primitive target. The unit atom is
    an independent response projection, never a sum of its feature projections.
    """
    require(event.kind == 'answer_scored', 'Only answers have outcome projections')
    require(key.exercise_id == event.item_id and key.revision == event.item_revision, 'Wrong frozen key')
    require(len(key.target_units) == 1, 'One-target-unit policy required')
    target = key.target_units[0]
    constraints = {c.constraint_id: c for c in key.tested_constraints}
    merged: dict[tuple[str, str], dict] = {}
    unit_atoms = []
    for atom in event.atoms:
        if atom.skill is None:
            unit_atoms.append(atom)
        for namespace, name, support in _atom_targets(atom, target, constraints):
            _merge(merged, event.answer_id, namespace, name, atom, support)
    require(len(unit_atoms) == 1 or not event.atoms, 'One explicit response-unit projection required')
    if unit_atoms:
        response = unit_atoms[0]
        for projection in merged.values():
            require(projection['outcome'] == response.outcome and projection['weight'] == response.weight,
                    'Feature evidence conflicts with response-unit evidence')
        if response.outcome == 'failure':
            require(response.weight == 1., 'Failure credit must be one')
        elif response.outcome == 'success':
            expected = {1.} if event.format == 'type_form' else {1 - 1 / n for n in range(2, MAX_CHOICES + 1)}
            require(response.weight in expected, 'Response credit differs from format policy')
        if response.reason_code == 'explicit_dont_know':
            require(response.outcome == 'failure' and response.weight == 1.
                    and all(p[0] in {'unit', 'lemma'} for p in merged), 'Do-not-know cannot blame skills or morphology')
    return _finish(merged)


def _choice_weight(slot: Slot, mode: str) -> float:
    """Success weight of a plain slot: typing 1, choice 1 - 1/(frozen choices)."""
    if mode == 'type_form':
        return 1.
    require(len(slot.choices) >= 2, 'A slot without frozen choices cannot be presented as a choice')
    return 1 - 1 / len(slot.choices)


def _sub_choice_conjunction(answer_id: str, slot: Slot, targets: list, response: EvidenceAtom, merged: dict) -> None:
    """Validate the sub-choice atoms against the unit atom and add the per-skill conjunction projections."""
    features = [(a, t) for a, t in targets if a.skill is not None]
    if response.reason_code == 'explicit_dont_know':
        require(all(a.outcome == 'neutral' for a, _ in features), 'Do-not-know cannot blame skills or morphology')
        return
    require(all(len(a.assessed_feature_names) == 1 for a, _ in features), 'A sub-choice slot carries feature atoms only')
    found = {(a.skill, a.assessed_feature_names[0]): (a, t) for a, t in features}
    subs = {(s.skill, s.feature): s for s in slot.sub_choices}
    require(len(found) == len(features) and set(found) == set(subs), 'One atom per sub-choice required')
    for pair, (atom, _) in found.items():
        require(atom.weight == {'success': 1 - 1 / subs[pair].options, 'failure': 1., 'neutral': 0.}[atom.outcome],
                'Sub-choice credit differs from its option count')
    outcomes = {a.outcome for a, _ in found.values()}
    unit = (('failure', 1.) if 'failure' in outcomes else ('neutral', 0.) if 'neutral' in outcomes
            else ('success', 1 - 1 / math.prod(s.options for s in slot.sub_choices)))
    require((response.outcome, response.weight) == unit, 'Unit atom differs from the sub-choice conjunction')
    for skill in sorted({s.skill for s in slot.sub_choices if _tracked(s.skill)}):
        group = [found[(s.skill, s.feature)] for s in slot.sub_choices if s.skill == skill]
        if any(a.outcome == 'failure' for a, _ in group):
            outcome, weight = 'failure', 1.
        elif all(a.outcome == 'success' for a, _ in group):
            outcome, weight = 'success', 1 - 1 / math.prod(s.options for s in slot.sub_choices if s.skill == skill)
        else:
            continue
        support = [x for a, t in group if a.outcome != 'neutral' for ns, _, sup in t if ns == 'skill' for x in sup]
        merged[('skill', skill)] = dict(answer_id=answer_id, namespace='skill', target=skill, outcome=outcome,
                                        weight=weight, support=support)


def _slot_projections(answer_id: str, slot: Slot, atoms: list[EvidenceAtom], mode: str,
                      blocked: bool, dont_know: bool) -> tuple[EvidenceAtom, dict]:
    """The unit, skill and morph projections of one slot; lemma history belongs to the task (task_projections)."""
    constraints = {c.constraint_id: c for c in slot.key.tested_constraints}
    targets = [(a, _atom_targets(a, slot.unit, constraints)) for a in atoms]
    unit_atoms = [a for a in atoms if a.skill is None]
    require(len(unit_atoms) == 1, 'One explicit response-unit atom per slot required')
    response = unit_atoms[0]
    merged: dict[tuple[str, str], dict] = {}
    by_sub_choices = bool(slot.sub_choices) and mode == 'multiple_choice'  # presented as typing, a sub-choice slot is plain
    if blocked:
        require(all(a.outcome == 'neutral' for a in atoms), 'A dependent slot after an unsolved anchor carries no evidence')
        return response, merged
    require((response.reason_code == 'explicit_dont_know') == dont_know, 'Do-not-know covers every slot of the answer')
    require(not dont_know or (response.outcome == 'failure' and response.weight == 1.), 'Do-not-know is a unit failure of weight one')
    require(response.outcome != 'failure' or response.weight == 1., 'Failure credit must be one')
    for atom, found in targets:
        for namespace, name, support in found:
            # The task owns the lemma; a sub-choice slot folds its skills by conjunction.
            if namespace != 'lemma' and not (by_sub_choices and namespace == 'skill'):
                _merge(merged, answer_id, namespace, name, atom, support)
    if by_sub_choices:
        _sub_choice_conjunction(answer_id, slot, targets, response, merged)
        return response, merged
    for projection in merged.values():
        require(projection['outcome'] == response.outcome and projection['weight'] == response.weight,
                'Feature evidence conflicts with response-unit evidence')
    require(not dont_know or all(p[0] == 'unit' for p in merged), 'Do-not-know cannot blame skills or morphology')
    require(response.outcome != 'success' or response.weight == _choice_weight(slot, mode),
            'Response credit differs from format policy')
    return response, merged


def task_projections(event: LearningEvent, task: Task) -> list[Projection]:
    """Credit policy v2: a unit projection per slot, a lemma projection per task (the anchor's), skill and morph
    projections per slot with the dependency, weight and sub-choice rules of the policy."""
    require(event.kind == 'answer_scored', 'Only answers have outcome projections')
    # A stored event names the bank item the task is served under, which owns the anchor key; a forecast names the task.
    require(event.item_id in {task.task_id, task.slots[0].key.exercise_id} and event.item_revision == task.revision, 'Wrong frozen task')
    require(event.credit_policy == 'credit_policy_v2' and event.presented_modes is not None, 'Credit policy v2 required')
    require(set(event.presented_modes) == {s.slot_id for s in task.slots}, 'Presented modes differ from the task slots')
    for slot in task.slots:
        mode = event.presented_modes[slot.slot_id]
        require(mode == 'type_form' or slot.mode == 'multiple_choice', 'A typing slot cannot be presented as a choice')
        # Sub-choices of lexical kinds credit the unit alone, so such a slot may be typed as a plain slot; a grammar one stays a choice.
        require(not slot.sub_choices or mode == 'multiple_choice' or not any(_tracked(s.skill) for s in slot.sub_choices),
                'A sub-choice slot is presented as a choice')
    if not event.atoms:
        return []
    dont_know = any(a.skill is None and a.reason_code == 'explicit_dont_know' for a in event.atoms)
    slot_of_unit = {s.unit.unit_id: i for i, s in enumerate(task.slots)}
    atoms: list[list[EvidenceAtom]] = [[] for _ in task.slots]
    for atom in event.atoms:
        require(atom.unit_id in slot_of_unit, 'Evidence belongs to an unassessed unit')
        atoms[slot_of_unit[atom.unit_id]].append(atom)
    result, anchor_solved, anchor_morph = [], False, set()
    for index, slot in enumerate(task.slots):
        blocked = index == 1 and slot.depends_on is not None and not anchor_solved
        response, merged = _slot_projections(event.answer_id, slot, atoms[index], event.presented_modes[slot.slot_id], blocked,
                                             dont_know)
        if index == 0:
            anchor_solved = response.outcome == 'success'
            anchor_morph = {pair for pair in merged if pair[0] == 'morph'}
            constraints = {c.constraint_id: c for c in slot.key.tested_constraints}
            for namespace, name, support in _atom_targets(response, slot.unit, constraints):
                if namespace == 'lemma':
                    _merge(merged, event.answer_id, namespace, name, response, support)
        else:
            # A morph tag seen by both slots keeps the anchor's observation.
            merged = {pair: value for pair, value in merged.items() if pair not in anchor_morph}
        result.extend((index, p) for p in _finish(merged))
    return [p for _, p in sorted(result, key=lambda row: (row[1].namespace, row[1].target, row[0]))]


class Reducer:
    # The policy the writers (store, app, simulator, forecasts) emit. The reducer replays both versions.
    policy_version = 'learning_state_v1'
    # (reducer policy, credit policy) pairs it accepts, each with the rule that reduces its events.
    policy_pairs = {('learning_state_v1', 'credit_policy_v1'): 'v1', ('learning_state_v2', 'credit_policy_v2'): 'v2'}

    def __init__(self, predictor: RecallPredictor, keys: list[AnswerKey], tasks: list[Task] = (), *,
                 policy_version: str | None = None):
        self.predictor = predictor
        if policy_version is not None:
            require(policy_version in {pair[0] for pair in self.policy_pairs}, 'Unknown reducer policy version')
            self.policy_version = policy_version
        require(len(keys) == len({(k.exercise_id, k.revision) for k in keys}), 'Duplicate key revisions')
        require(len(tasks) == len({(t.task_id, t.revision) for t in tasks}), 'Duplicate task revisions')
        self.keys = {(k.exercise_id, k.revision): k.model_copy(deep=True) for k in keys}
        self.tasks = {(t.task_id, t.revision): t.model_copy(deep=True) for t in tasks}
        # Tasks by the bank item that owns their anchor key: an item can be served as itself or inside a two-slot task.
        self.owned: dict[tuple[str, int], list[Task]] = {}
        for task in self.tasks.values():
            self.owned.setdefault((task.slots[0].key.exercise_id, task.slots[0].key.revision), []).append(task)
        for task in tasks:
            for slot in task.slots:
                require(slot.unit.unit_id in predictor.encodings and slot.unit == predictor.encodings[slot.unit.unit_id].unit,
                        'Task slot unit differs from the model catalog')
        for key in keys:
            require(len(key.target_units) == 1 and key.target_units[0].unit_id in predictor.encodings,
                    'Key target is outside the model catalog')
            require(key.target_units[0] == predictor.encodings[key.target_units[0].unit_id].unit,
                    'Key and predictor unit definitions differ')
        self.model_artifact_sha256 = predictor.artifact_sha256
        self.feature_schema_sha256 = predictor.feature_schema_sha256
        self.forecast_projections: dict[tuple, tuple[Projection, ...]] = {}
        self.forecast_half_lives: OrderedDict[tuple, tuple[float, float]] = OrderedDict()
        self.forecast_lock = RLock()
        self.dependent_units: dict[tuple[str, str], set[str]] = {}
        for unit_id, encoding in predictor.encodings.items():
            for pair in [('lemma', encoding.unit.lemma_id), *(('morph', tag) for tag in encoding.tags)]:
                self.dependent_units.setdefault(pair, set()).add(unit_id)
        self.affected_cache: dict[tuple, frozenset] = {}

    def apply_knowledge(self, state: ModelState, credited: tuple[Projection, ...] | list[Projection],
                        exposures: set[str], at: int, *, materialize: bool = True) -> ModelState:
        """Pure learning kernel for validated projections and feedback exposures.

        Both committed events and counterfactual branches use this exact kernel.
        Journal authentication/cursors belong to advance, not the learning math.
        Inputs are immutable; only changed leaves are replaced.
        """
        if not credited and all(any(u.unit_id == target and u.introduced and u.last_exposure_at_ms == at
                                    for u in state.units) for target in exposures):
            return state
        units = {u.unit_id: u for u in state.units}
        skills = {s.skill: s for s in state.skills}
        history = {(h.namespace, h.key): h for h in state.aggregate_history}
        changed_histories, changed_units = set(), set()
        for p in credited:
            if p.namespace == 'unit':
                changed_units.add(p.target)
                unit = units[p.target]
                field = 'weighted_successes' if p.outcome == 'success' else 'weighted_failures'
                units[p.target] = UnitState(**{**unit.model_dump(), field: getattr(unit, field) + p.weight})
            elif p.namespace == 'skill':
                skills[p.target] = update(skills[p.target], at, p.outcome, p.weight)
            else:
                pair = p.namespace, p.target
                changed_histories.add(pair)
                row = history.get(pair)
                values = row.model_dump() if row is not None else dict(namespace=p.namespace, key=p.target, successes=0., failures=0.)
                field = 'successes' if p.outcome == 'success' else 'failures'
                values[field] += p.weight
                history[pair] = HistoryEntry(**values)
        for unit_id in exposures:
            units[unit_id] = UnitState(**{**units[unit_id].model_dump(), 'last_exposure_at_ms': at, 'introduced': True})
        changed = state.model_copy(update={
            'units': [units[k] for k in sorted(units)], 'skills': [skills[k] for k in sorted(skills)],
            'aggregate_history': [history[k] for k in sorted(history)],
        })
        if not changed_histories and not changed_units:
            return changed
        if len(changed.units) > 32:
            signature = tuple(sorted(changed_histories))
            with self.forecast_lock:
                affected_units = self.affected_cache.get(signature)
                if affected_units is None:
                    affected_units = frozenset().union(*(self.dependent_units.get(k, ()) for k in signature))
                    self.affected_cache[signature] = affected_units
                    if len(self.affected_cache) > 4096:
                        del self.affected_cache[next(iter(self.affected_cache))]
        else:
            affected_units = {unit.unit_id for unit in changed.units
                if ('lemma', self.predictor.encodings[unit.unit_id].unit.lemma_id) in changed_histories
                or any(('morph', tag) in changed_histories for tag in self.predictor.encodings[unit.unit_id].tags)}
        fresh = []
        for unit in changed.units:
            affected = unit.unit_id in affected_units
            if unit.unit_id in changed_units and materialize:
                h, features = self.predictor.half_life(changed, unit.unit_id)
                fresh.append(UnitState(**{**unit.model_dump(), 'half_life_days': h, 'feature_vector_sha256': features}))
            elif (affected or unit.unit_id in changed_units) and unit.feature_vector_sha256 != ZERO_HASH:
                fresh.append(unit.model_copy(update={'feature_vector_sha256': ZERO_HASH}))
            else:
                fresh.append(unit)
        return changed.model_copy(update={'units': fresh})

    def task_for(self, event: LearningEvent) -> Task:
        """The frozen task a v2 scored event was credited against: the task it names, else the task of the item
        whose slots are the ones the event presented."""
        modes = event.presented_modes
        task = self.tasks.get((event.item_id, event.item_revision))
        if task is not None and (modes is None or set(modes) == {s.slot_id for s in task.slots}):
            return task
        found = [t for t in self.owned.get((event.item_id, event.item_revision), ())
                 if modes is not None and set(modes) == {s.slot_id for s in t.slots}]
        if not found and task is not None:
            return task  # its own modes check reports the difference
        require(len(found) == 1, 'Unknown frozen task revision')
        return found[0]

    def rule(self, event: LearningEvent) -> str:
        """The rule an event is reduced by, selected by its own policy pair."""
        rule = self.policy_pairs.get((event.model_policy_version, event.credit_policy))
        require(rule is not None, 'Unknown reducer policy version')
        return rule

    def advance(self, previous: Checkpoint, incoming: EffectiveEvent) -> Checkpoint:
        event, at = incoming.event, incoming.effective_at_ms
        state = previous.model
        require(state.model_artifact_sha256 == self.model_artifact_sha256
                and state.feature_schema_sha256 == self.feature_schema_sha256, 'Checkpoint uses another predictor')
        rule = self.rule(event)
        require(event_hash(event) == event.event_sha256, 'Event content hash mismatch')
        if event.event_id in previous.event_hashes:
            require(previous.event_hashes[event.event_id] == digest(incoming.model_dump(mode='json')),
                    'Conflicting duplicate event delivery')
            return previous.model_copy(deep=True)
        require(event.kind != 'evidence_voided', 'Voiding requires complete replay')
        require(event.sequence == state.last_event_sequence + 1
                and (event.previous_event_sha256 or ZERO_HASH) == state.event_prefix_sha256, 'Event prefix mismatch')
        require(at >= previous.effective_at_ms, 'Out-of-order effective time requires a complete import replay')
        if rule == 'v1':
            key = self.keys[(event.item_id, event.item_revision)]
            allowed = {u.unit_id for u in key.target_units}
        elif event.kind == 'answer_scored':
            task = self.task_for(event)
            allowed = {s.unit.unit_id for s in task.slots}
        else:
            # Feedback acknowledges the units its scored answer assessed.
            answer = previous.answers.get(event.answer_id)
            require(answer is not None, 'Feedback without an unacknowledged scored answer')
            allowed = set(answer.unit_ids)
        require(set(event.exposure_unit_ids) <= allowed, 'Exposure outside the frozen assessment')
        # ScoredAnswer records are frozen and replaced, never mutated. Copy the
        # index, not every historical value on every incremental transition.
        answers = dict(previous.answers)
        pending = set(state.pending_feedback_answer_ids)
        exposures = set(event.exposure_unit_ids)
        credited = []
        if event.kind == 'answer_scored':
            require(event.answer_id not in answers, 'Answer has already been scored')
            credited = projections(event, key) if rule == 'v1' else task_projections(event, task)
            successes = {p.target for p in credited if p.namespace == 'unit' and p.outcome == 'success'}
            require(exposures <= successes, 'A failed/unresolved answer cannot reset exposure before feedback')
            exposures |= successes
            answers[event.answer_id] = ScoredAnswer(answer_id=event.answer_id, event_id=event.event_id,
                                                    item_id=event.item_id, item_revision=event.item_revision,
                                                    unit_ids=sorted(allowed) if event.atoms else [],
                                                    policy=None if rule == 'v1' else event.model_policy_version)
            if event.atoms:
                pending.add(event.answer_id)
        else:
            answer = answers.get(event.answer_id)
            require(answer is not None and not answer.acknowledged, 'Feedback without an unacknowledged scored answer')
            require(answer.item_id == event.item_id and answer.item_revision == event.item_revision,
                    'Feedback differs from scored item revision')
            require(answer.policy == (None if rule == 'v1' else event.model_policy_version),
                    'Feedback uses another policy than the scored answer')
            require(exposures == set(answer.unit_ids), 'Feedback must acknowledge the assessed exposure')
            answers[event.answer_id] = ScoredAnswer(**{**answer.model_dump(), 'acknowledged': True})
            pending.discard(event.answer_id)
        changed = self.apply_knowledge(state.model_copy(update={
            'pending_feedback_answer_ids': sorted(pending), 'state_revision': state.state_revision + 1,
            'last_event_sequence': event.sequence, 'event_prefix_sha256': event.event_sha256,
        }), credited, exposures, at)
        # The previous delivery index is already validated and all new entries
        # above were constructed through strict contracts. Revalidating every
        # historical answer on every append would make replay quadratic in
        # Python validator work. Clocks are preserved by at >= previous time,
        # explicit exposure validation and the skill update's monotone clock.
        return previous.model_copy(update={
            'model': changed, 'effective_at_ms': at,
            'event_hashes': {**previous.event_hashes, event.event_id: digest(incoming.model_dump(mode='json'))},
            'answers': answers,
        })

    def replay(self, events: list[EffectiveEvent], *, initial_at_ms: int = 0) -> Checkpoint:
        verify_chain([e.event for e in events])
        require(all(e.effective_at_ms >= initial_at_ms for e in events)
                and all(a.effective_at_ms <= b.effective_at_ms for a, b in zip(events, events[1:])),
                'Replay requires ordered nonnegative effective times')
        voided = {e.event.supersedes_event_id for e in events if e.event.kind == 'evidence_voided'}
        voided_answers = {e.event.answer_id for e in events if e.event.event_id in voided}
        scored_rules = {e.event.answer_id: self.rule(e.event) for e in events if e.event.kind == 'answer_scored'}
        state = initial(self.predictor, initial_at_ms)
        for incoming in events:
            event = incoming.event
            if event.kind == 'evidence_voided' or event.answer_id in voided_answers:
                require(self.rule(event) == scored_rules[event.answer_id], 'Event uses another policy than the scored answer')
                # Preserve the original cursor/hash chain; omit only learning effects.
                state = Checkpoint(**{**state.model_dump(), 'model': ModelState(**{
                    **state.model.model_dump(), 'state_revision': event.sequence, 'last_event_sequence': event.sequence,
                    'event_prefix_sha256': event.event_sha256}), 'effective_at_ms': incoming.effective_at_ms,
                    'event_hashes': {**state.event_hashes, event.event_id: digest(incoming.model_dump(mode='json'))}})
            else:
                state = self.advance(state, incoming)
        return Checkpoint(**{**state.model_dump(), 'voided_event_ids': sorted(voided)})

    def project(self, previous: ModelState | None, event: LearningEvent,
                evidence_prefix: list[LearningEvent]) -> ModelState:
        """Storage adapter. Rich checkpoints avoid re-reducing the event prefix.

        The legacy storage protocol supplies only ModelState, so reconstruction
        from its immutable prefix is intentional; no process-local hidden cache.
        Raw occurrence time is the default effective time at this boundary.
        """
        require(bool(evidence_prefix) and evidence_prefix[-1] == event, 'Incomplete storage event prefix')
        if previous is not None:
            require(previous.last_event_sequence == event.sequence - 1
                    and previous.event_prefix_sha256 == (event.previous_event_sha256 or ZERO_HASH), 'Stale storage checkpoint')
        return self.replay([EffectiveEvent(event=e, effective_at_ms=e.occurred_at_ms) for e in evidence_prefix]).model
