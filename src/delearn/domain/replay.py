"""Hash-chain verification and a model-independent, recoverable evidence index.

This projection is not an HLR/PFA model. It preserves the inputs needed by a
separately versioned knowledge projector, without embedding model math in SQL.
"""
from __future__ import annotations

from typing import Literal
from delearn.domain.contracts import Count, Digest, ID, LearningEvent, Millis, NonNeg, Strict, require
from delearn.repro import digest

ZERO_HASH = '0' * 64


class UnitEvidence(Strict):
    unit_id: ID
    successes: NonNeg
    failures: NonNeg
    last_exposure_at_ms: Millis | None


class EvidenceCheckpoint(Strict):
    schema_version: Literal['1.0'] = '1.0'
    projection_version: Literal['evidence_index_v1'] = 'evidence_index_v1'
    last_event_sequence: Count
    event_prefix_sha256: Digest
    units: list[UnitEvidence]
    pending_feedback_answer_ids: list[ID]
    voided_event_ids: list[ID]


def event_hash(event: LearningEvent) -> str:
    return digest(event.model_dump(mode='json', exclude={'event_sha256'}))


def verify_chain(events: list[LearningEvent]) -> None:
    previous = None
    seen: dict[str, LearningEvent] = {}
    scored, feedback, voided = set(), set(), set()
    for sequence, event in enumerate(events, 1):
        require(event.sequence == sequence and event.previous_event_sha256 == previous, 'Event sequence/hash prefix mismatch')
        require(event.event_sha256 == event_hash(event), 'Event content hash mismatch')
        require(event.event_id not in seen, 'Duplicate event identity')
        if event.kind == 'answer_scored':
            require(event.answer_id not in scored, 'Duplicate scored answer')
            scored.add(event.answer_id)
        elif event.kind == 'feedback_received':
            require(event.answer_id in scored and event.answer_id not in feedback, 'Feedback without unique preceding answer')
            feedback.add(event.answer_id)
        else:
            target = seen.get(event.supersedes_event_id)
            require(target is not None and target.kind == 'answer_scored' and target.answer_id == event.answer_id, 'Voiding must reference a preceding scored event of this answer')
            require(event.supersedes_event_id not in voided, 'Evidence already voided')
            voided.add(event.supersedes_event_id)
        seen[event.event_id] = event
        previous = event.event_sha256


def advance(state: EvidenceCheckpoint, event: LearningEvent) -> EvidenceCheckpoint:
    """Incremental index update; voiding intentionally requires a full rebuild."""
    require(event.kind != 'evidence_voided', 'Voiding requires replay')
    require(event.sequence == state.last_event_sequence + 1, 'Checkpoint sequence mismatch')
    require((event.previous_event_sha256 or ZERO_HASH) == state.event_prefix_sha256, 'Checkpoint prefix mismatch')
    require(event.event_sha256 == event_hash(event), 'Event hash mismatch')
    units = {u.unit_id: u.model_dump() for u in state.units}
    pending = set(state.pending_feedback_answer_ids)
    if event.kind == 'answer_scored':
        if event.atoms:
            pending.add(event.answer_id)
        for atom in event.atoms:
            if atom.skill is None and atom.outcome != 'neutral':
                unit = units.setdefault(atom.unit_id, {'unit_id': atom.unit_id, 'successes': 0.0, 'failures': 0.0, 'last_exposure_at_ms': None})
                unit['successes' if atom.outcome == 'success' else 'failures'] += atom.weight
    else:
        pending.discard(event.answer_id)
    for unit_id in event.exposure_unit_ids:
        unit = units.setdefault(unit_id, {'unit_id': unit_id, 'successes': 0.0, 'failures': 0.0, 'last_exposure_at_ms': None})
        unit['last_exposure_at_ms'] = max(event.occurred_at_ms, unit['last_exposure_at_ms'] or 0)
    return EvidenceCheckpoint(last_event_sequence=event.sequence, event_prefix_sha256=event.event_sha256,
                              units=[UnitEvidence(**units[k]) for k in sorted(units)],
                              pending_feedback_answer_ids=sorted(pending), voided_event_ids=state.voided_event_ids)


def replay(events: list[LearningEvent]) -> EvidenceCheckpoint:
    verify_chain(events)
    voided = {e.supersedes_event_id for e in events if e.kind == 'evidence_voided'}
    voided_answers = {e.answer_id for e in events if e.event_id in voided}
    units: dict[str, dict] = {}
    pending = set()
    for event in events:
        if event.kind == 'evidence_voided' or event.answer_id in voided_answers:
            continue
        if event.kind == 'answer_scored':
            if event.atoms:
                pending.add(event.answer_id)
            # Unit and skill atoms are projections, never two retrieval attempts.
            for atom in event.atoms:
                if atom.skill is not None or atom.outcome == 'neutral':
                    continue
                unit = units.setdefault(atom.unit_id, {'unit_id': atom.unit_id, 'successes': 0.0, 'failures': 0.0, 'last_exposure_at_ms': None})
                unit['successes' if atom.outcome == 'success' else 'failures'] += atom.weight
        else:
            pending.discard(event.answer_id)
        for unit_id in event.exposure_unit_ids:
            unit = units.setdefault(unit_id, {'unit_id': unit_id, 'successes': 0.0, 'failures': 0.0, 'last_exposure_at_ms': None})
            prior = unit['last_exposure_at_ms']
            unit['last_exposure_at_ms'] = max(event.occurred_at_ms, prior if prior is not None else 0)
    return EvidenceCheckpoint(last_event_sequence=len(events), event_prefix_sha256=events[-1].event_sha256 if events else ZERO_HASH,
                              units=[UnitEvidence(**units[k]) for k in sorted(units)],
                              pending_feedback_answer_ids=sorted(pending), voided_event_ids=sorted(voided))
