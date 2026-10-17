"""One pure event reducer for online learning, replay and binary forecasts.

Effective time is an explicit envelope, not a replacement for raw event times.
The envelope and checkpoint must be persisted together by callers using imports.
"""
from __future__ import annotations

from collections import OrderedDict
from threading import RLock
from typing import Literal

from pydantic import Field, model_validator

from delearn.domain.contracts import (AnswerKey, Digest, EvidenceAtom, HistoryEntry, ID, LearningEvent,
                                      Millis, ModelState, Prob, Strict, UnitState, require)
from delearn.domain.replay import ZERO_HASH, event_hash, verify_chain
from delearn.knowledge.pfa import priors, update
from delearn.learning.predictor import RecallPredictor
from delearn.repro import digest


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

    def emit(namespace: str, name: str, atom: EvidenceAtom, supports: list[AssessmentSupport]):
        if atom.outcome == 'neutral':
            return
        pair = namespace, name
        existing = merged.get(pair)
        if existing is not None:
            require(existing['outcome'] == atom.outcome and existing['weight'] == atom.weight,
                    'Conflicting outcome or weight on one answer projection')
            existing['support'].extend(supports)
        else:
            merged[pair] = dict(answer_id=event.answer_id, namespace=namespace, target=name,
                                outcome=atom.outcome, weight=atom.weight, support=list(supports))

    unit_atoms = []
    for atom in event.atoms:
        require(atom.unit_id == target.unit_id, 'Evidence belongs to an unassessed unit')
        require(set(atom.constraint_ids) <= set(constraints), 'Evidence references an unassessed constraint')
        require(atom.assessment_id is None or atom.assessment_id in atom.constraint_ids,
                'Assessment identity differs from supporting constraints')
        if atom.skill is None:
            unit_atoms.append(atom)
            support = [AssessmentSupport(atom_id=atom.atom_id, assessment_id=c,
                                         assessed_atom_name=atom.assessed_atom_name or 'unit')
                       for c in atom.constraint_ids]
            emit('unit', atom.unit_id, atom, support)
            emit('lemma', target.lemma_id, atom, support)
            continue
        authorized = [constraints[c] for c in atom.constraint_ids]
        require(all(c.skill == atom.skill and c.target_lemma_id == target.lemma_id for c in authorized),
                'Skill evidence differs from frozen assessment')
        require(set(atom.assessed_feature_names) <= {f for c in authorized for f in c.assessed_feature_names},
                'Incidental features cannot receive history credit')
        support = [AssessmentSupport(atom_id=atom.atom_id, assessment_id=c.constraint_id,
                                     assessed_atom_name=atom.assessed_atom_name or f)
                   for c in authorized for f in (atom.assessed_feature_names or ['skill_incompatibility'])
                   if f in c.assessed_feature_names or f == 'skill_incompatibility']
        emit('skill', atom.skill, atom, support)
        for c in authorized:
            for feature in atom.assessed_feature_names:
                if feature not in c.assessed_feature_names:
                    continue
                # A categorical target is expected, never the observed wrong tag.
                value = getattr(c.expected_morph, feature, None)
                if value is not None:
                    emit('morph', f'{feature}:{value}', atom,
                         [AssessmentSupport(atom_id=atom.atom_id, assessment_id=c.constraint_id,
                                            assessed_atom_name=feature)])
    require(len(unit_atoms) == 1 or not event.atoms, 'One explicit response-unit projection required')
    if unit_atoms:
        response = unit_atoms[0]
        for projection in merged.values():
            require(projection['outcome'] == response.outcome and projection['weight'] == response.weight,
                    'Feature evidence conflicts with response-unit evidence')
        if response.outcome == 'failure':
            require(response.weight == 1., 'Failure credit must be one')
        elif response.outcome == 'success':
            expected = {1.} if event.format == 'type_form' else {.5, 1 - 1 / 3, .75}
            require(response.weight in expected, 'Response credit differs from format policy')
        if response.reason_code == 'explicit_dont_know':
            require(response.outcome == 'failure' and response.weight == 1.
                    and all(p[0] in {'unit', 'lemma'} for p in merged), 'Do-not-know cannot blame skills or morphology')
    result = []
    for pair in sorted(merged):
        value = merged[pair]
        supports = {(s.atom_id, s.assessment_id, s.assessed_atom_name): s for s in value['support']}
        result.append(Projection(**{**value, 'support': [supports[k] for k in sorted(supports)]}))
    return result


class Reducer:
    policy_version = 'learning_state_v1'

    def __init__(self, predictor: RecallPredictor, keys: list[AnswerKey]):
        self.predictor = predictor
        require(len(keys) == len({(k.exercise_id, k.revision) for k in keys}), 'Duplicate key revisions')
        self.keys = {(k.exercise_id, k.revision): k.model_copy(deep=True) for k in keys}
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

    def advance(self, previous: Checkpoint, incoming: EffectiveEvent) -> Checkpoint:
        event, at = incoming.event, incoming.effective_at_ms
        state = previous.model
        require(state.model_artifact_sha256 == self.model_artifact_sha256
                and state.feature_schema_sha256 == self.feature_schema_sha256, 'Checkpoint uses another predictor')
        require(event.model_policy_version == self.policy_version, 'Unknown reducer policy version')
        require(event_hash(event) == event.event_sha256, 'Event content hash mismatch')
        if event.event_id in previous.event_hashes:
            require(previous.event_hashes[event.event_id] == digest(incoming.model_dump(mode='json')),
                    'Conflicting duplicate event delivery')
            return previous.model_copy(deep=True)
        require(event.kind != 'evidence_voided', 'Voiding requires complete replay')
        require(event.sequence == state.last_event_sequence + 1
                and (event.previous_event_sha256 or ZERO_HASH) == state.event_prefix_sha256, 'Event prefix mismatch')
        require(at >= previous.effective_at_ms, 'Out-of-order effective time requires a complete import replay')
        key = self.keys[(event.item_id, event.item_revision)]
        allowed = {u.unit_id for u in key.target_units}
        require(set(event.exposure_unit_ids) <= allowed, 'Exposure outside the frozen assessment')
        # ScoredAnswer records are frozen and replaced, never mutated. Copy the
        # index, not every historical value on every incremental transition.
        answers = dict(previous.answers)
        pending = set(state.pending_feedback_answer_ids)
        exposures = set(event.exposure_unit_ids)
        credited = []
        if event.kind == 'answer_scored':
            require(event.answer_id not in answers, 'Answer has already been scored')
            credited = projections(event, key)
            successes = {p.target for p in credited if p.namespace == 'unit' and p.outcome == 'success'}
            require(exposures <= successes, 'A failed/unresolved answer cannot reset exposure before feedback')
            exposures |= successes
            answers[event.answer_id] = ScoredAnswer(answer_id=event.answer_id, event_id=event.event_id,
                                                    item_id=event.item_id, item_revision=event.item_revision,
                                                    unit_ids=sorted(allowed) if event.atoms else [])
            if event.atoms:
                pending.add(event.answer_id)
        else:
            answer = answers.get(event.answer_id)
            require(answer is not None and not answer.acknowledged, 'Feedback without an unacknowledged scored answer')
            require(answer.item_id == event.item_id and answer.item_revision == event.item_revision,
                    'Feedback differs from scored item revision')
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
        state = initial(self.predictor, initial_at_ms)
        for incoming in events:
            event = incoming.event
            if event.kind == 'evidence_voided' or event.answer_id in voided_answers:
                require(event.model_policy_version == self.policy_version, 'Unknown reducer policy version')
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
