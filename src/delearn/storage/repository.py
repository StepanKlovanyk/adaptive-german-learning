"""Append-only evidence repositories; all answer effects commit exactly once."""
from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator
from typing import NamedTuple
from pathlib import Path
import sqlite3
import math
from decimal import Decimal
from uuid import uuid4

from delearn.domain.boundaries import validate_pair, validate_submission
from delearn.domain.contracts import (Diagnosis, Exercise, LearnerAnswer, LearningEvent, LLMCallRecord,
                                      ModelState, TaskBankItem, require)
from delearn.domain.handlers import handlers_for
from delearn.domain.projector import ModelProjector
from delearn.domain.replay import EvidenceCheckpoint, advance, event_hash, replay
from delearn.domain.supporting import (AuditFinding, BudgetReservation, Job, ModelArtifact,
                                       Presentation, SchedulerDecision, SplitRef)
from delearn.repro import ResourceManifest, RunManifest, canonical, digest
from delearn.storage.database import connect, transaction
from delearn.trust.standing import servable


class Conflict(ValueError):
    """An idempotency conflict; HTTP callers should map this to 409."""


class BudgetOverrun(ValueError):
    """Actual cost exceeded its estimate; reconciliation is already durable."""


class StalePresentation(Conflict):
    """The item, resource, presentation or model revision changed before commit."""


def payload_hash(answer: LearnerAnswer) -> str:
    return digest(answer.model_dump(mode='json', exclude={'answer_id', 'idempotency_key', 'payload_sha256', 'acceptance'}))


def encoded(record) -> str:
    return canonical(record.model_dump(mode='json')).decode('utf-8')


class ScoredTask(NamedTuple):
    """The credit-policy-v2 outcome of a submission, computed by the caller: the atoms of the whole answer, the units
    it exposes, and the mode each slot was presented in."""

    atoms: list
    exposure: list[str]
    presented_modes: dict[str, str]


class Store:
    def __init__(self, path: Path, projector: ModelProjector | None = None):
        self.path = path
        self.projector = projector

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        db = connect(self.path)
        try:
            yield db
        finally:
            db.close()

    def get_item(self, item_id: str, revision: int) -> TaskBankItem:
        with self.connection() as db:
            row = db.execute('SELECT body FROM items WHERE item_id=? AND revision=?', (item_id, revision)).fetchone()
            require(row is not None, 'Unknown item revision')
            return TaskBankItem.model_validate_json(row[0])

    def get_presentation(self, presentation_id: str) -> Presentation:
        with self.connection() as db:
            row = db.execute('SELECT p.body, s.status, s.accepted_answer_id, s.closed_at_ms FROM presentations p JOIN presentation_status s USING(presentation_id) WHERE presentation_id=?', (presentation_id,)).fetchone()
            require(row is not None, 'Unknown presentation')
            original = Presentation.model_validate_json(row['body']).model_dump()
            return Presentation.model_validate({**original, 'status': row['status'], 'accepted_answer_id': row['accepted_answer_id'], 'closed_at_ms': row['closed_at_ms']})

    @staticmethod
    def _require_available(db: sqlite3.Connection, item_id: str, revision: int) -> None:
        current = db.execute('SELECT revision,status FROM active_items WHERE item_id=?', (item_id,)).fetchone()
        if current is None or current['revision'] != revision or current['status'] != 'ready':
            raise StalePresentation('Item revision is unavailable')

    def public_exercise(self, presentation_id: str) -> Exercise:
        """Live serving only; internal item/answer getters retain archival evidence."""
        with self.connection() as db, transaction(db):
            row = db.execute('SELECT i.exercise, p.body FROM presentations p JOIN items i ON i.item_id=p.item_id AND i.revision=p.revision WHERE presentation_id=?', (presentation_id,)).fetchone()
            require(row is not None, 'Unknown presentation')
            presentation = Presentation.model_validate_json(row['body'])
            self._require_available(db, presentation.item_id, presentation.revision)
            public = Exercise.model_validate_json(row['exercise']).model_dump()
            return Exercise.model_validate({**public, 'presentation_id': presentation.id, 'expires_at_ms': presentation.expires_at_ms})

    def get_answer(self, answer_id: str) -> tuple[LearnerAnswer, Diagnosis]:
        with self.connection() as db:
            row = db.execute('SELECT a.body, d.body AS diagnosis FROM answers a JOIN diagnoses d USING(answer_id) WHERE answer_id=?', (answer_id,)).fetchone()
            require(row is not None, 'Unknown answer')
            return LearnerAnswer.model_validate_json(row['body']), Diagnosis.model_validate_json(row['diagnosis'])

    def model_state(self) -> ModelState | None:
        with self.connection() as db:
            row = db.execute("SELECT body FROM records WHERE family='ModelState' ORDER BY json_extract(body,'$.last_event_sequence') DESC LIMIT 1").fetchone()
            return ModelState.model_validate_json(row[0]) if row else None

    def put_item(self, item: TaskBankItem, exercise: Exercise) -> None:
        item = TaskBankItem.model_validate_json(encoded(item))
        exercise = Exercise.model_validate_json(encoded(exercise))
        validate_pair(exercise, item)
        with self.connection() as db, transaction(db):
            prior = db.execute('SELECT body, exercise FROM items WHERE item_id=? AND revision=?', (item.item_id, item.revision)).fetchone()
            if prior:
                require(prior['body'] == encoded(item) and prior['exercise'] == encoded(exercise), 'Item revisions are immutable')
                return
            db.execute('INSERT INTO items VALUES (?,?,?,?,?,?)', (item.item_id, item.revision, item.answer_key.dictionary_manifest_sha256, item.answer_key.contract_sha256, encoded(item), encoded(exercise)))

    def activate_item(self, item_id: str, revision: int) -> None:
        """Select an already stored revision without permitting rollback or reapproval."""
        with self.connection() as db, transaction(db):
            row = db.execute('SELECT body FROM items WHERE item_id=? AND revision=?', (item_id, revision)).fetchone()
            require(row is not None, 'Unknown item revision')
            item = TaskBankItem.model_validate_json(row['body'])
            current = db.execute('SELECT revision FROM active_items WHERE item_id=?', (item_id,)).fetchone()
            require(current is None or revision >= current['revision'], 'Active revision cannot decrease')
            if current is not None and revision == current['revision']:
                return  # Re-selecting an identity never restores its former ready status.
            status = item.status if item.status in {'ready', 'quarantined', 'retired'} else 'pending'
            if current is None:
                db.execute('INSERT INTO active_items VALUES (?,?,?)', (item_id, revision, status))
            else:
                db.execute('UPDATE active_items SET revision=?,status=? WHERE item_id=?', (revision, status, item_id))

    def set_item_status(self, item_id: str, revision: int, status: str) -> None:
        require(status in {'pending', 'quarantined', 'retired'}, 'Ready requires a new validated revision')
        with self.connection() as db, transaction(db):
            cursor = db.execute('UPDATE active_items SET status=? WHERE item_id=? AND revision=?', (status, item_id, revision))
            require(cursor.rowcount == 1, 'Unknown active revision')

    def put_decision(self, decision: SchedulerDecision) -> None:
        decision = SchedulerDecision.model_validate_json(encoded(decision))
        with self.connection() as db, transaction(db):
            db.execute('INSERT INTO scheduler_decisions VALUES (?,?)', (decision.id, encoded(decision)))

    def present(self, presentation: Presentation, *, serve_unjudged: bool = False) -> Exercise:
        presentation = Presentation.model_validate_json(encoded(presentation))
        require(presentation.status == 'open', 'New presentation must be open')
        with self.connection() as db, transaction(db):
            row = db.execute('SELECT i.exercise, a.status FROM items i JOIN active_items a USING(item_id,revision) WHERE item_id=? AND revision=?', (presentation.item_id, presentation.revision)).fetchone()
            require(row is not None and row['status'] == 'ready', 'Only the current ready revision can be served')
            permission = servable(db, presentation.item_id, presentation.revision, serve_unjudged)
            require(permission is not None, 'A revision without an independent judge is not served')
            decision = db.execute('SELECT body FROM scheduler_decisions WHERE decision_id=?', (presentation.scheduler_decision_id,)).fetchone()
            require(decision is not None, 'Missing scheduler decision')
            decision = SchedulerDecision.model_validate_json(decision['body'])
            require(decision.chosen_item_id == presentation.item_id and decision.state_revision == presentation.model_revision, 'Presentation differs from scheduler decision')
            if self.projector is not None:
                require(decision.predictor_artifact_sha256 == self.projector.model_artifact_sha256, 'Scheduler predictor artifact changed')
            db.execute('INSERT INTO presentations VALUES (?,?,?,?,?)', (presentation.id, presentation.item_id, presentation.revision, presentation.scheduler_decision_id, encoded(presentation)))
            db.execute("INSERT INTO presentation_status VALUES (?,'open',NULL,NULL)", (presentation.id,))
            db.execute('INSERT INTO app_presentation_permission VALUES (?,?)', (presentation.id, permission))
            public = Exercise.model_validate_json(row['exercise']).model_dump()
            public.update(presentation_id=presentation.id, expires_at_ms=presentation.expires_at_ms)
            return Exercise.model_validate(public)

    @staticmethod
    def _events(db: sqlite3.Connection) -> list[LearningEvent]:
        return [LearningEvent.model_validate_json(r[0]) for r in db.execute('SELECT body FROM events ORDER BY sequence')]

    def events(self) -> list[LearningEvent]:
        with self.connection() as db:
            return self._events(db)

    @staticmethod
    def _checkpoint(db: sqlite3.Connection) -> EvidenceCheckpoint:
        row = db.execute('SELECT body FROM checkpoints ORDER BY sequence DESC LIMIT 1').fetchone()
        return EvidenceCheckpoint.model_validate_json(row[0]) if row else replay([])

    def checkpoint(self) -> EvidenceCheckpoint:
        with self.connection() as db:
            return self._checkpoint(db)

    def _append(self, db: sqlite3.Connection, **values) -> LearningEvent:
        previous = db.execute('SELECT sequence, event_hash FROM events ORDER BY sequence DESC LIMIT 1').fetchone()
        event = LearningEvent(event_id=str(uuid4()), sequence=previous['sequence'] + 1 if previous else 1,
                              previous_event_sha256=previous['event_hash'] if previous else None,
                              event_sha256='0' * 64, **values)
        event = LearningEvent.model_validate({**event.model_dump(), 'event_sha256': event_hash(event)})
        db.execute('INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?)', (event.sequence, event.event_id, event.answer_id, event.diagnosis_id, event.kind, event.supersedes_event_id, event.previous_event_sha256, event.event_sha256, encoded(event)))
        state = replay(self._events(db)) if event.kind == 'evidence_voided' else advance(self._checkpoint(db), event)
        db.execute('INSERT INTO checkpoints VALUES (?,?,?,?,?)', (event.sequence, event.event_sha256, digest(state.model_dump(mode='json')), state.projection_version, encoded(state)))
        self._project(db, event)
        return event

    def _project(self, db: sqlite3.Connection, event: LearningEvent) -> None:
        """Transactional extension point for durable knowledge projections."""
        if self.projector is None:
            require(db.execute("SELECT 1 FROM records WHERE family='ModelState' LIMIT 1").fetchone() is None, 'A knowledge projector is required to advance an existing model state')
        if self.projector is not None:
            require(event.model_policy_version == self.projector.policy_version, 'Model policy changed before commit')
            prior_row = db.execute("SELECT body FROM records WHERE family='ModelState' ORDER BY json_extract(body,'$.last_event_sequence') DESC LIMIT 1").fetchone()
            prior = ModelState.model_validate_json(prior_row[0]) if prior_row else None
            derived = self.projector.project(prior, event, self._events(db))
            derived = ModelState.model_validate_json(encoded(derived))
            require(derived.last_event_sequence == event.sequence and derived.event_prefix_sha256 == event.event_sha256, 'Model checkpoint prefix mismatch')
            require(derived.model_artifact_sha256 == self.projector.model_artifact_sha256 and derived.feature_schema_sha256 == self.projector.feature_schema_sha256, 'Model checkpoint artifact mismatch')
            require(derived.state_revision == (prior.state_revision + 1 if prior else 1), 'Model checkpoint revision mismatch')
            db.execute("INSERT INTO records VALUES ('ModelState',?,?)", (str(event.sequence), encoded(derived)))

    def submission_exercise(self, db: sqlite3.Connection, answer: LearnerAnswer, template: Exercise, *, recorded_at_ms: int) -> Exercise:
        return template

    def submission_committed(self, db: sqlite3.Connection, answer: LearnerAnswer, diagnosis: Diagnosis, event: LearningEvent) -> None:
        """Optional application effects, inside the evidence transaction."""

    def feedback_committed(self, db: sqlite3.Connection, event: LearningEvent) -> None:
        """Optional application effects, inside the acknowledgement transaction."""

    def feedback_permitted(self, db: sqlite3.Connection, scored: LearningEvent, recorded_at_ms: int) -> bool:
        """Application may atomically cancel an unavailable action before feedback."""
        return True

    def feedback_exposure(self, db: sqlite3.Connection, scored: LearningEvent, item: TaskBankItem, diagnosis: Diagnosis) -> list[str]:
        """The units feedback acknowledges: the target units of the item, none for an invalid item."""
        return [] if diagnosis.outcome == 'invalid_item' else [u.unit_id for u in item.answer_key.target_units]

    def submit(self, answer: LearnerAnswer, diagnosis: Diagnosis, *, expected_contract_hash: str,
               model_policy_version: str, recorded_at_ms: int,
               scored: ScoredTask | None = None) -> tuple[LearnerAnswer, Diagnosis, LearningEvent]:
        """Diagnosis is computed before entry. No network/analyzer work inside the lock.
        A ``scored`` outcome (credit policy v2) replaces the one-slot credit rule of the item's kind.

        The pinned contract hash and diagnosis resource hash are compared under the
        write lock. An identical retry returns the *original* immutable outcome.
        """
        answer = LearnerAnswer.model_validate_json(encoded(answer))
        diagnosis = Diagnosis.model_validate_json(encoded(diagnosis))
        require(answer.payload_sha256 == payload_hash(answer), 'Canonical payload hash mismatch')
        with self.connection() as db, transaction(db):
            duplicate = db.execute('SELECT body, payload_hash FROM answers WHERE idempotency_key=?', (answer.idempotency_key,)).fetchone()
            if duplicate:
                if duplicate['payload_hash'] != answer.payload_sha256:
                    raise Conflict('Idempotency key reused with different content')
                original = LearnerAnswer.model_validate_json(duplicate['body'])
                saved_diagnosis = Diagnosis.model_validate_json(db.execute('SELECT body FROM diagnoses WHERE answer_id=?', (original.answer_id,)).fetchone()[0])
                saved_event = LearningEvent.model_validate_json(db.execute("SELECT body FROM events WHERE answer_id=? AND kind='answer_scored'", (original.answer_id,)).fetchone()[0])
                return original, saved_diagnosis, saved_event
            row = db.execute('SELECT p.body, s.status, i.body AS item_body, i.exercise, a.revision AS active_revision, a.status AS active_status FROM presentations p JOIN presentation_status s USING(presentation_id) JOIN items i ON i.item_id=p.item_id AND i.revision=p.revision JOIN active_items a ON a.item_id=i.item_id WHERE presentation_id=?', (answer.presentation_id,)).fetchone()
            if row is None:
                raise StalePresentation('Unknown presentation')
            presentation = Presentation.model_validate_json(row['body'])
            item = TaskBankItem.model_validate_json(row['item_body'])
            key = item.answer_key
            if row['status'] != 'open' or row['active_status'] != 'ready' or row['active_revision'] != item.revision:
                raise StalePresentation('Presentation is closed or item revision is unavailable')
            if (answer.exercise_id, answer.exercise_revision) != (item.item_id, item.revision):
                raise StalePresentation('Wrong item revision')
            if key.contract_sha256 != expected_contract_hash or key.dictionary_manifest_sha256 != diagnosis.resource_manifest_sha256:
                raise StalePresentation('Diagnosis computed against stale contract/resources')
            require(answer.submitted_at_ms >= presentation.presented_at_ms and recorded_at_ms >= answer.submitted_at_ms, 'Invalid submission clock')
            if presentation.expires_at_ms is not None and recorded_at_ms >= presentation.expires_at_ms:
                raise StalePresentation('Presentation expired before commit')
            exercise = self.submission_exercise(db, answer, Exercise.model_validate_json(row['exercise']), recorded_at_ms=recorded_at_ms)
            validate_submission(answer, diagnosis, key, exercise)
            if self.projector is not None:
                decision = SchedulerDecision.model_validate_json(db.execute('SELECT body FROM scheduler_decisions WHERE decision_id=?', (presentation.scheduler_decision_id,)).fetchone()[0])
                if decision.predictor_artifact_sha256 != self.projector.model_artifact_sha256:
                    raise StalePresentation('Predictor artifact changed since presentation')
            if scored is None:
                atoms = [] if diagnosis.outcome == 'invalid_item' else handlers_for(key).credit(answer, diagnosis, key, exercise)
            db.execute('INSERT INTO answers(answer_id,presentation_id,idempotency_key,payload_hash,body) VALUES (?,?,?,?,?)', (answer.answer_id, answer.presentation_id, answer.idempotency_key, answer.payload_sha256, encoded(answer)))
            db.execute('INSERT INTO diagnoses VALUES (?,?,?)', (diagnosis.diagnosis_id, answer.answer_id, encoded(diagnosis)))
            accepted = answer.acceptance is not None and answer.acceptance.outcome != 'not_accepted'
            exposure = [u.unit_id for u in key.target_units] if accepted or (diagnosis.scoreable and diagnosis.outcome == 'correct') else []
            policy = {}
            if scored is not None:
                atoms, exposure = scored.atoms, scored.exposure
                policy = dict(credit_policy='credit_policy_v2', presented_modes=scored.presented_modes)
            event = self._append(db, occurred_at_ms=answer.submitted_at_ms, recorded_at_ms=recorded_at_ms, kind='answer_scored', answer_id=answer.answer_id, diagnosis_id=diagnosis.diagnosis_id,
                                 item_id=item.item_id, item_revision=item.revision, format=exercise.format, atoms=atoms,
                                 exposure_unit_ids=exposure, supersedes_event_id=None, model_policy_version=model_policy_version, **policy)
            db.execute("UPDATE presentation_status SET status='answered', accepted_answer_id=?, closed_at_ms=? WHERE presentation_id=?", (answer.answer_id, recorded_at_ms, answer.presentation_id))
            if diagnosis.outcome == 'invalid_item':
                db.execute("UPDATE active_items SET status='quarantined' WHERE item_id=?", (item.item_id,))
            self.submission_committed(db, answer, diagnosis, event)
            return answer, diagnosis, event

    def acknowledge_feedback(self, answer_id: str, *, received_at_ms: int, recorded_at_ms: int) -> LearningEvent:
        with self.connection() as db, transaction(db):
            existing = db.execute("SELECT body FROM events WHERE answer_id=? AND kind='feedback_received'", (answer_id,)).fetchone()
            if existing:
                return LearningEvent.model_validate_json(existing[0])
            row = db.execute("SELECT body FROM events WHERE answer_id=? AND kind='answer_scored'", (answer_id,)).fetchone()
            require(row is not None, 'Unknown scored answer')
            scored = LearningEvent.model_validate_json(row[0])
            event = None
            if self.feedback_permitted(db, scored, recorded_at_ms):
                self._require_available(db, scored.item_id, scored.item_revision)
                require(received_at_ms >= scored.occurred_at_ms, 'Feedback predates answer')
                require(not db.execute("SELECT 1 FROM events WHERE supersedes_event_id=?", (scored.event_id,)).fetchone(), 'Cannot acknowledge voided evidence')
                # Unknown/ambiguous answers can receive verified-key feedback too.
                item = TaskBankItem.model_validate_json(db.execute('SELECT body FROM items WHERE item_id=? AND revision=?', (scored.item_id, scored.item_revision)).fetchone()[0])
                diagnosis = Diagnosis.model_validate_json(db.execute('SELECT body FROM diagnoses WHERE answer_id=?', (answer_id,)).fetchone()[0])
                exposure = self.feedback_exposure(db, scored, item, diagnosis)
                event = self._append(db, occurred_at_ms=received_at_ms, recorded_at_ms=recorded_at_ms, kind='feedback_received', answer_id=answer_id, diagnosis_id=scored.diagnosis_id,
                                     item_id=scored.item_id, item_revision=scored.item_revision, format=scored.format, atoms=[],
                                     exposure_unit_ids=exposure, supersedes_event_id=None, model_policy_version=scored.model_policy_version,
                                     credit_policy=scored.credit_policy)
                self.feedback_committed(db, event)
        # A cancellation must commit before returning its conflict response.
        if event is None:
            raise StalePresentation('Feedback action is unavailable')
        return event

    def void_evidence(self, event_id: str, *, occurred_at_ms: int, recorded_at_ms: int) -> LearningEvent:
        with self.connection() as db, transaction(db):
            prior = db.execute('SELECT body FROM events WHERE supersedes_event_id=?', (event_id,)).fetchone()
            if prior:
                return LearningEvent.model_validate_json(prior[0])
            row = db.execute('SELECT body FROM events WHERE event_id=?', (event_id,)).fetchone()
            require(row is not None, 'Unknown event to void')
            scored = LearningEvent.model_validate_json(row[0])
            require(scored.kind == 'answer_scored' and occurred_at_ms >= scored.occurred_at_ms, 'Only preceding scored evidence can be voided')
            return self._append(db, occurred_at_ms=occurred_at_ms, recorded_at_ms=recorded_at_ms, kind='evidence_voided', answer_id=scored.answer_id, diagnosis_id=scored.diagnosis_id,
                                item_id=scored.item_id, item_revision=scored.item_revision, format=scored.format, atoms=[], exposure_unit_ids=[], supersedes_event_id=event_id,
                                model_policy_version=scored.model_policy_version, credit_policy=scored.credit_policy)

    def put_call(self, call: LLMCallRecord) -> None:
        call = LLMCallRecord.model_validate_json(encoded(call))
        with self.connection() as db, transaction(db):
            for reference in (call.retry_of_call_id, call.replay_of_call_id):
                if reference is not None:
                    original = db.execute('SELECT body FROM llm_calls WHERE call_id=?', (reference,)).fetchone()
                    require(original is not None, 'Referenced LLM attempt is absent')
                    original = LLMCallRecord.model_validate_json(original[0])
                    if reference == call.retry_of_call_id:
                        require(original.logical_request_id == call.logical_request_id and original.attempt_number + 1 == call.attempt_number, 'Retry must follow the preceding logical-request attempt')
            db.execute('INSERT INTO llm_calls VALUES (?,?,?,?)', (call.call_id, call.logical_request_id, call.attempt_number, encoded(call)))

    def put_record(self, record_id: str, record) -> None:
        families = (ResourceManifest, RunManifest, ModelState, ModelArtifact, Job, AuditFinding, SplitRef)
        require(type(record) in families, 'Unsupported record family')
        record = type(record).model_validate_json(encoded(record))
        with self.connection() as db, transaction(db):
            if isinstance(record, ModelState):
                row = db.execute('SELECT event_hash FROM events WHERE sequence=?', (record.last_event_sequence,)).fetchone()
                require(row is not None or record.last_event_sequence == 0, 'Model checkpoint references absent event')
                require((row[0] if row else '0' * 64) == record.event_prefix_sha256, 'Model state prefix differs from evidence')
            db.execute('INSERT INTO records VALUES (?,?,?)', (type(record).__name__, record_id, encoded(record)))

    def reserve(self, reservation: BudgetReservation, *, budget_usd: float) -> None:
        reservation = BudgetReservation.model_validate_json(encoded(reservation))
        require(reservation.status == 'reserved', 'New reservation must be reserved')
        require(not isinstance(budget_usd, bool) and math.isfinite(budget_usd) and budget_usd >= 0, 'Budget must be finite and nonnegative')
        with self.connection() as db, transaction(db):
            amounts = db.execute("SELECT CASE WHEN status='reserved' THEN maximum_usd WHEN status='settled' THEN accrued_usd ELSE 0 END FROM reservations")
            spent = sum((Decimal(str(row[0])) for row in amounts), Decimal(0))
            require(spent + Decimal(str(reservation.maximum_usd)) <= Decimal(str(budget_usd)), 'Budget exhausted')
            db.execute('INSERT INTO reservations VALUES (?,?,?,?,?,?)', (reservation.reservation_id, reservation.logical_request_id, reservation.maximum_usd, reservation.status, reservation.accrued_usd, encoded(reservation)))

    def settle(self, reservation_id: str, accrued_usd: float) -> None:
        require(accrued_usd is not None, 'Unknown usage must keep its unresolved reservation')
        with self.connection() as db, transaction(db):
            row = db.execute('SELECT body FROM reservations WHERE reservation_id=?', (reservation_id,)).fetchone()
            require(row is not None, 'Unknown reservation')
            original = BudgetReservation.model_validate_json(row[0])
            updated = BudgetReservation.model_validate({**original.model_dump(), 'status': 'settled', 'accrued_usd': accrued_usd})
            if original.status != 'reserved':
                require(original == updated, 'Reservation already settled differently')
            else:
                db.execute('UPDATE reservations SET status=?, accrued_usd=?, body=? WHERE reservation_id=?', (updated.status, updated.accrued_usd, encoded(updated), reservation_id))
        if updated.accrued_usd > updated.maximum_usd:
            # A soft provider cap can overrun an estimate: never hide actual spend.
            raise BudgetOverrun('Actual cost exceeds reservation; recorded for reconciliation')

    def release(self, reservation_id: str, *, never_dispatched: bool) -> None:
        require(never_dispatched is True, 'Dispatched calls with unknown usage retain their reservation')
        with self.connection() as db, transaction(db):
            row = db.execute('SELECT body FROM reservations WHERE reservation_id=?', (reservation_id,)).fetchone()
            require(row is not None, 'Unknown reservation')
            original = BudgetReservation.model_validate_json(row[0])
            require(original.status in {'reserved', 'released'}, 'Settled reservation cannot be released')
            updated = BudgetReservation.model_validate({**original.model_dump(), 'status': 'released'})
            db.execute('UPDATE reservations SET status=?, body=? WHERE reservation_id=?', ('released', encoded(updated), reservation_id))
