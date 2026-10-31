"""Application projections enlist in the original SQLite evidence transaction."""

from __future__ import annotations

import json

from delearn.acceptance import answer_verdict
from delearn.api.models import ALL_LABELS, KIND_LABELS, Material
from delearn.api.summaries import checkpoint_at, save_skill_boundary
from delearn.api.wording import wording_for
from delearn.domain.contracts import Exercise, require
from delearn.domain.kinds import CURRENT, LATEST
from delearn.domain.replay import replay as evidence_replay
from delearn.knowledge.pfa import propensity
from delearn.learning.policy import Scheduler, Selection, Session
from delearn.learning.state import Checkpoint, EffectiveEvent, initial, projections, task_projections
from delearn.repro import canonical, digest
from delearn.storage.repository import Conflict, StalePresentation, Store, encoded


def dump(value):
    return canonical(value).decode("utf-8")


class AppStore(Store):
    def __init__(self, path, reducer, *, submission=None, acknowledgement=None):
        super().__init__(path, reducer)
        self.reducer = reducer
        self.submission = submission
        self.acknowledgement = acknowledgement
        # The graded answer to a stacked task being submitted (api.stacked.Graded); it shapes the stored result.
        self.stacked = None

    def learning_checkpoint(self, db):
        row = db.execute(
            "SELECT body FROM app_checkpoints ORDER BY sequence DESC LIMIT 1"
        ).fetchone()
        return (
            Checkpoint.model_validate_json(row[0])
            if row
            else initial(self.reducer.predictor)
        )

    def _project(self, db, event):
        previous = self.learning_checkpoint(db)
        # Raw client and server clocks remain in the event. A server rollback cannot
        # backdate an ordinary append; the validated logical clock is persisted.
        effective = max(event.recorded_at_ms, previous.effective_at_ms)
        db.execute(
            "INSERT INTO app_effective_events VALUES (?,?)", (event.sequence, effective)
        )
        envelope = EffectiveEvent(event=event, effective_at_ms=effective)
        if event.kind == "evidence_voided":
            checkpoint = self.reducer.replay(self.envelopes(db))
        else:
            checkpoint = self.reducer.advance(previous, envelope)
        db.execute(
            "INSERT INTO app_checkpoints VALUES (?,?)",
            (event.sequence, encoded(checkpoint)),
        )
        db.execute(
            "INSERT INTO records VALUES ('ModelState',?,?)",
            (str(event.sequence), encoded(checkpoint.model)),
        )

    def envelopes(self, db):
        from delearn.domain.contracts import LearningEvent

        return [
            EffectiveEvent(
                event=LearningEvent.model_validate_json(r[0]), effective_at_ms=r[1]
            )
            for r in db.execute(
                "SELECT e.body,t.effective_at_ms FROM events e JOIN app_effective_events t USING(sequence) ORDER BY sequence"
            )
        ]

    def verify_replay(self):
        with self.connection() as db:
            online = self.learning_checkpoint(db)
            require(
                db.execute("SELECT COUNT(*) FROM events").fetchone()[0]
                == db.execute("SELECT COUNT(*) FROM app_effective_events").fetchone()[
                    0
                ],
                "Existing evidence lacks application effective-time envelopes; explicit migration required",
            )
            rebuilt = self.reducer.replay(self.envelopes(db))
            require(online == rebuilt, "Online checkpoint differs from complete replay")
            require(
                evidence_replay(self._events(db)) == self._checkpoint(db),
                "Evidence index differs from replay",
            )
            require(
                db.execute("PRAGMA integrity_check").fetchone()[0] == "ok",
                "SQLite integrity failure",
            )
            require(
                db.execute("PRAGMA foreign_key_check").fetchone() is None,
                "SQLite foreign-key failure",
            )
            return {
                "equal": True,
                "last_event_sequence": online.model.last_event_sequence,
                "checkpoint_sha256": digest(online.model_dump(mode="json")),
            }

    def submission_exercise(self, db, answer, template, *, recorded_at_ms):
        row = db.execute(
            "SELECT exercise,material_sha256 FROM app_presentations WHERE presentation_id=?",
            (answer.presentation_id,),
        ).fetchone()
        require(row is not None, "Missing application presentation")
        material = db.execute(
            "SELECT body FROM app_materials WHERE item_id=? AND revision=?",
            (answer.exercise_id, answer.exercise_revision),
        ).fetchone()
        require(
            material is not None and digest(json.loads(material[0])) == row[1],
            "Presentation resources changed",
        )
        public = Exercise.model_validate_json(row[0])
        effective = max(recorded_at_ms, self.learning_checkpoint(db).effective_at_ms)
        if public.expires_at_ms is not None and effective >= public.expires_at_ms:
            raise StalePresentation("Presentation expired before commit")
        return Exercise.model_validate(
            {
                **public.model_dump(),
                "choices": template.choices
                if public.format == "multiple_choice"
                else [],
            }
        )

    def feedback_exposure(self, db, scored, item, diagnosis):
        """Under credit policy v2 feedback acknowledges every slot unit of the scored task, or none if nothing was credited."""
        if scored.credit_policy != "credit_policy_v2":
            return super().feedback_exposure(db, scored, item, diagnosis)
        return sorted(s.unit.unit_id for s in self.reducer.task_for(scored).slots) if scored.atoms else []

    def submission_committed(self, db, answer, diagnosis, event):
        require(self.submission is not None, "Missing application submission context")
        request_hash, supplied = self.submission
        prior = db.execute(
            "SELECT payload_sha256 FROM app_requests WHERE request_key=?",
            (answer.idempotency_key,),
        ).fetchone()
        if prior and prior[0] != request_hash:
            raise Conflict("Idempotency key reused with different content")
        checkpoint = self.learning_checkpoint(db)
        row = db.execute(
            "SELECT selection,exercise FROM app_presentations WHERE presentation_id=?",
            (answer.presentation_id,),
        ).fetchone()
        selection = Selection.model_validate_json(row[0])
        key = self.reducer.keys[(answer.exercise_id, answer.exercise_revision)]
        skill = key.tested_constraints[0].skill
        v2 = event.credit_policy == "credit_policy_v2"
        kinds, labels = (LATEST, ALL_LABELS) if v2 else (CURRENT, KIND_LABELS)
        snapshot = json.loads(
            db.execute(
                "SELECT snapshot FROM app_presentations WHERE presentation_id=?",
                (answer.presentation_id,),
            ).fetchone()[0]
        )
        # Before is the propensity at the immutable presentation prefix, not at submission.
        # A kind without a tracked skill (translation) has no skill ledger.
        if kinds.slot(skill).skill_state:
            before = snapshot["skill_propensity"]
            after = propensity(next(s for s in checkpoint.model.skills if s.skill == skill), checkpoint.effective_at_ms)
        else:
            before = after = None
        material = Material.model_validate_json(
            db.execute(
                "SELECT body FROM app_materials WHERE item_id=? AND revision=?",
                (answer.exercise_id, answer.exercise_revision),
            ).fetchone()[0]
        )
        wording = wording_for(key)
        text, facts = wording.facts(key, diagnosis, material, answer.acceptance)
        accepted, filled = wording.answers(key, material)
        verdict = answer_verdict(answer, diagnosis)
        result = {
            "answer_id": answer.answer_id,
            "item_id": answer.exercise_id,
            "verdict": verdict,
            "acceptance": answer.acceptance.model_dump(mode='json') if answer.acceptance else None,
            "feature_diagnosis": {
                'outcome': diagnosis.outcome,
                'reason_code': diagnosis.reason_code,
                'unit_scoreable': diagnosis.unit_scoreable,
                'skill_scoreable': diagnosis.skill_scoreable,
            },
            "answer_kind": answer.kind,
            "your_answer": diagnosis.raw_answer,
            "accepted": accepted,
            "filled": filled,
            "diagnosis": wording.rows(key, diagnosis),
            "features": wording.features(key, diagnosis),
            "certain_features": diagnosis.certain_features,
            "certain_skills": diagnosis.certain_skills,
            "unit_scoreable": answer.acceptance is not None or diagnosis.unit_scoreable,
            "skill_scoreable": verdict == 'correct' or diagnosis.skill_scoreable,
            "task_compatibility": diagnosis.task_compatibility,
            "grammaticality": diagnosis.grammaticality,
            "explanation": text,
            "facts": facts,
            "skill": {
                "id": skill,
                "label": labels[skill],
                "before": before,
                "after": after,
                "ci": None,
            },
            "feedback_acknowledged": False,
            "state_revision": checkpoint.model.state_revision,
            "diagnosis_id": diagnosis.diagnosis_id,
            "elapsed_ms": supplied.elapsed_ms,
            "interruption_ms": supplied.interruption_ms,
            "reserved_seconds": selection.action.cost_seconds,
            "projections": [p.model_dump(mode="json") for p in (task_projections(event, self.reducer.task_for(event)) if v2 else projections(event, key))],
        }
        if self.stacked is not None:
            # Each slot has its own verdict, answer and facts; the answer record keeps the anchor's.
            result.update(self.stacked.result)
            db.execute("INSERT INTO app_task_answers VALUES (?,?)", (answer.answer_id, dump(self.stacked.detail)))
        db.execute(
            "INSERT INTO app_results VALUES (?,?)", (answer.answer_id, dump(result))
        )
        db.execute(
            "INSERT INTO app_requests VALUES (?,?,?)",
            (answer.idempotency_key, request_hash, answer.answer_id),
        )

    def feedback_committed(self, db, event):
        require(self.acknowledgement is not None, "Missing acknowledgement duration")
        request = self.acknowledgement
        row = db.execute(
            "SELECT ap.session_id,ap.selection,r.body FROM app_presentations ap JOIN answers a USING(presentation_id) JOIN app_results r USING(answer_id) WHERE answer_id=?",
            (event.answer_id,),
        ).fetchone()
        require(row is not None, "Missing action accounting")
        selection = Selection.model_validate_json(row[1])
        result = json.loads(row[2])
        require(
            request.elapsed_ms >= result["elapsed_ms"]
            and request.interruption_ms >= result["interruption_ms"],
            "Feedback duration moved backwards",
        )
        session_row = db.execute(
            "SELECT body,status,open_presentation_id FROM app_sessions WHERE session_id=?",
            (row[0],),
        ).fetchone()
        require(session_row is not None, "Missing session")
        session = Session.model_validate_json(session_row[0])
        # No other action can replace this selection until it has been acknowledged.
        require(
            session == selection.session,
            "Session accounting changed during the open action",
        )
        scheduler = Scheduler(self.reducer, [])
        completed = scheduler.complete(
            session,
            selection,
            ended_at_ms=max(event.recorded_at_ms, selection.started_at_ms),
            actual_active_seconds=request.elapsed_ms / 1000,
            interrupted_seconds=request.interruption_ms / 1000,
        )
        db.execute(
            "UPDATE app_sessions SET body=?,open_presentation_id=NULL,reason=NULL WHERE session_id=?",
            (encoded(completed), row[0]),
        )

    def feedback_permitted(self, db, scored, recorded_at_ms):
        row = db.execute(
            "SELECT s.session_id,s.body,s.status,s.open_presentation_id,a.presentation_id,ps.status AS presentation_status "
            "FROM answers a JOIN app_presentations ap USING(presentation_id) "
            "JOIN app_sessions s USING(session_id) JOIN presentation_status ps USING(presentation_id) WHERE a.answer_id=?",
            (scored.answer_id,),
        ).fetchone()
        require(row is not None, "Missing feedback session")
        session = Session.model_validate_json(row["body"])
        now = max(recorded_at_ms, self.learning_checkpoint(db).effective_at_ms)
        if row["status"] != "completed" and now >= session.horizon_at_ms:
            self.expire_session(db, row["session_id"], closed_at_ms=now)
            return False
        return (row["status"] == "active" and row["presentation_status"] == "answered"
                and row["open_presentation_id"] == row["presentation_id"])

    def expire_session(self, db, session_id, *, closed_at_ms):
        row = db.execute("SELECT body,status,open_presentation_id FROM app_sessions WHERE session_id=?", (session_id,)).fetchone()
        require(row is not None and row["status"] != "completed", "Cannot expire a completed or missing session")
        session = Session.model_validate_json(row["body"])
        if row["open_presentation_id"]:
            self.cancel_action(db, row["open_presentation_id"], closed_at_ms=closed_at_ms, reason="session_expired")
        db.execute("UPDATE app_sessions SET status='expired',reason='session_expired' WHERE session_id=?", (session_id,))
        if db.execute("SELECT 1 FROM records WHERE family='AppSessionSkillEnd' AND record_id=?", (session_id,)).fetchone() is None:
            save_skill_boundary(db, session_id, "end", checkpoint_at(self, db, session.horizon_at_ms), session.horizon_at_ms)

    def cancel_action(self, db, presentation_id, *, closed_at_ms, reason):
        """Release an action using only activity already reported at submission."""
        row = db.execute(
            "SELECT session_id,body FROM app_sessions WHERE open_presentation_id=?",
            (presentation_id,),
        ).fetchone()
        if row is None:
            return
        session = self.cancelled_session(
            db, Session.model_validate_json(row["body"]), presentation_id, closed_at_ms=closed_at_ms,
        )
        db.execute(
            "UPDATE presentation_status SET status='invalidated',accepted_answer_id=NULL,closed_at_ms=? WHERE presentation_id=?",
            (closed_at_ms, presentation_id),
        )
        db.execute(
            "UPDATE app_sessions SET body=?,open_presentation_id=NULL,reason=? WHERE session_id=?",
            (encoded(session), reason, row["session_id"]),
        )

    def cancelled_session(self, db, session, presentation_id, *, closed_at_ms):
        """Project cancellation accounting without acknowledging feedback or writing."""
        row = db.execute(
            "SELECT ap.selection,r.body AS result FROM app_presentations ap "
            "LEFT JOIN answers a USING(presentation_id) LEFT JOIN app_results r USING(answer_id) "
            "WHERE ap.presentation_id=?",
            (presentation_id,),
        ).fetchone()
        require(row is not None, "Missing action accounting")
        if row["result"] is not None:
            selection = Selection.model_validate_json(row["selection"])
            require(session == selection.session, "Session accounting changed during the open action")
            result = json.loads(row["result"])
            session = Scheduler(self.reducer, []).complete(
                session, selection,
                ended_at_ms=max(closed_at_ms, selection.started_at_ms + result["elapsed_ms"] + result["interruption_ms"]),
                actual_active_seconds=result["elapsed_ms"] / 1000,
                interrupted_seconds=result["interruption_ms"] / 1000,
            )
        return session

    def pending_feedback_answer_ids(self, db, now_ms):
        # The evidence checkpoint retains unacknowledged historical outcomes;
        # only attached, answered presentations remain actionable in the app.
        return [row[0] for row in db.execute(
            "SELECT a.answer_id FROM answers a JOIN presentation_status ps USING(presentation_id) "
            "JOIN app_sessions s ON s.open_presentation_id=a.presentation_id "
            "WHERE ps.status='answered' AND s.status='active' "
            "AND json_extract(s.body,'$.horizon_at_ms')>? ORDER BY a.answer_id",
            (now_ms,),
        )]

    def result(self, answer_id):
        with self.connection() as db:
            row = db.execute(
                "SELECT body FROM app_results WHERE answer_id=?", (answer_id,)
            ).fetchone()
            if row is None:
                raise KeyError("answer")
            return json.loads(row[0])
