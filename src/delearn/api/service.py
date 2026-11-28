"""Restart-safe single-user learning loop. Selection and grading never use IO models."""

from __future__ import annotations

import json
import time
from pathlib import Path
from uuid import uuid4

from delearn.api import stacked
from delearn.api.models import (
    ALL_LABELS,
    KIND_LABELS,
    SKILL_LABELS,
    AckInput,
    AnswerInput,
    BankBundle,
    Material,
    SessionInput,
)
from delearn.api.repository import AppStore, dump
from delearn.api.summaries import save_skill_boundary, selection_availability
from delearn.api.wording import shown_instruction, wording_for
from delearn.domain.contracts import Exercise, LearnerAnswer, TaskBankItem, is_rule_cell, require
from delearn.domain.handlers import handlers
from delearn.domain.kinds import CURRENT as KINDS
from delearn.domain.kinds import LATEST
from delearn.domain.slot_credit import credit_task
from delearn.domain.supporting import Presentation
from delearn.domain.task import task_from_bank
from delearn.knowledge.pfa import propensity
from delearn.learning.duration import DurationHistory
from delearn.learning.forecast import Candidate
from delearn.learning.policy import Scheduler, Selection, Session
from delearn.learning.stacking import StackingScheduler, unit_streaks
from delearn.learning.state import Reducer, snapshot
from delearn.lexical.gates import lexical_gates
from delearn.lexical.models import Composite
from delearn.repro import digest
from delearn.storage.database import migrate, transaction
from delearn.storage.repository import (
    Conflict,
    ScoredTask,
    Store,
    encoded,
    payload_hash,
)
from delearn.trust import certify
from delearn.trust.standing import Standing, declare_author, servable


LOOKAHEAD = 3


class Application:
    def __init__(self, path: Path, predictor, *, clock=None, explanation=None, policy="learning_state_v1", serve_unjudged=False, dose=None):
        require(policy in {"learning_state_v1", "learning_state_v2"}, "Unknown learning policy")
        require(dose is None or policy == "learning_state_v2", "Dose shares belong to a stacked setup")
        migrate(path)
        self.path, self.predictor, self.policy = path, predictor, policy
        # Content that no judge of another model family has accepted is served only when the operator allows it.
        self.serve_unjudged = serve_unjudged
        # Shares of introduction time per family of units (a DoseShares), or None: the planner then ranks introductions alone.
        self.dose = dose
        # A stacked setup: credit policy v2 for every event, stacked lexical tasks in the bank.
        self.stacked = policy == "learning_state_v2"
        self.clock = clock or (lambda: time.time_ns() // 1_000_000)
        self.explanation = explanation
        # (fingerprint of the bank tables, reducer over their parsed content); see store().
        self._catalog = None
        self._check_policy()
        # Refuse a silent artifact/catalog change on an existing event stream.
        store = self.store()
        with store.connection() as db:
            cp = store.learning_checkpoint(db)
            require(
                cp.model.model_artifact_sha256 == predictor.artifact_sha256
                and cp.model.feature_schema_sha256 == predictor.feature_schema_sha256,
                "Database uses another predictor; explicit replay/migration required",
            )
        store.verify_replay()

    def _check_policy(self):
        """A database belongs to one learning policy from its first event; a setup of the other policy refuses it."""
        with Store(self.path).connection() as db, transaction(db):
            marked = db.execute("SELECT 1 FROM records WHERE family='AppPolicy' AND record_id='learning'").fetchone()
            written = {r[0] for r in db.execute("SELECT DISTINCT json_extract(body,'$.model_policy_version') FROM events")}
            tasks = db.execute("SELECT 1 FROM app_tasks LIMIT 1").fetchone()
            if not self.stacked:
                require(marked is None and tasks is None and written <= {"learning_state_v1"},
                        "Database was written under the stacked learning policy; use its setup")
                return
            require(written <= {"learning_state_v2"} and (marked is not None or not written),
                    "Database was written under another learning policy; use a new database")
            if marked is None:
                db.execute("INSERT INTO records VALUES ('AppPolicy','learning',?)", (dump({"learning_policy": self.policy}),))

    def store(self, **kwargs):
        """A store over the catalog of published material; the parsed catalog is reused while the bank is unchanged."""
        base = Store(self.path)
        with base.connection() as db:
            # The catalog tables are append-only: a changed bank always changes a row count or the highest rowid.
            # Status and quarantine live in active_items, which neither the keys nor the tasks depend on.
            fingerprint = db.execute(
                "SELECT (SELECT count(*)||':'||coalesce(max(rowid),0) FROM items), "
                "(SELECT count(*)||':'||coalesce(max(rowid),0) FROM app_materials), "
                "(SELECT count(*)||':'||coalesce(max(rowid),0) FROM app_tasks)"
            ).fetchone()
            cached = self._catalog
            if cached is not None and cached[0] == tuple(fingerprint):
                return AppStore(self.path, cached[1], **kwargs)
            if self.stacked:
                entries = [
                    (TaskBankItem.model_validate_json(r[0]), Exercise.model_validate_json(r[1]),
                     Composite.model_validate_json(r[2]) if r[2] is not None else None)
                    for r in db.execute(
                        "SELECT i.body,i.exercise,t.body FROM items i JOIN app_materials m USING(item_id,revision) "
                        "LEFT JOIN app_tasks t USING(item_id,revision) ORDER BY i.item_id,i.revision"
                    )
                ]
                tasks = [task for item, exercise, composite in entries for task in stacked.entry_tasks(item, exercise, composite)]
                keys = [item.answer_key for item, _, _ in entries]
                reducer = Reducer(self.predictor, keys, tasks, policy_version=self.policy)
            else:
                keys = [
                    TaskBankItem.model_validate_json(r[0]).answer_key
                    # Generation retains rejected drafts in the same database. Only
                    # atomically published app material admits a key to the learner
                    # catalog; retain it after flagging for historical replay.
                    for r in db.execute(
                        "SELECT i.body FROM items i JOIN app_materials m USING(item_id,revision) "
                        "ORDER BY i.item_id,i.revision"
                    )
                ]
                reducer = Reducer(self.predictor, keys)
        self._catalog = (tuple(fingerprint), reducer)
        return AppStore(self.path, reducer, **kwargs)

    def import_bank(self, bundle: BankBundle, authors=None):
        """Import entries; `authors` maps (item id, revision) to the model that wrote each, None when it is not stated."""
        # All linguistic/certificate validation is outside the write transaction.
        labels = ALL_LABELS if self.stacked else KIND_LABELS
        for entry in bundle.entries:
            require(entry.item.target_skill in labels, "Unknown skill")
            require(self.stacked or entry.composite is None, "A stacked task needs a stacked setup")
            entry.material.validate_for(entry.item, entry.exercise)
            for unit in [entry.item.answer_key.target_units[0]] + (
                [slot.unit for slot in entry.composite.task.slots] if entry.composite else []
            ):
                require(
                    unit.unit_id in self.predictor.encodings
                    and self.predictor.encodings[unit.unit_id].unit == unit,
                    "Bank unit differs from predictor catalog",
                )
        store = self.store()
        with store.connection() as db, transaction(db):
            existing_items = db.execute("SELECT 1 FROM items LIMIT 1").fetchone() is not None
            for entry in bundle.entries:
                item, exercise = entry.item, entry.exercise
                old = db.execute(
                    "SELECT body,exercise FROM items WHERE item_id=? AND revision=?",
                    (item.item_id, item.revision),
                ).fetchone()
                if old:
                    require(
                        tuple(old) == (encoded(item), encoded(exercise)),
                        "Item revision is immutable",
                    )
                    material = db.execute(
                        "SELECT body FROM app_materials WHERE item_id=? AND revision=?",
                        (item.item_id, item.revision),
                    ).fetchone()
                    require(
                        material is not None and material[0] == encoded(entry.material),
                        "Material revision is immutable",
                    )
                    task = db.execute(
                        "SELECT body FROM app_tasks WHERE item_id=? AND revision=?",
                        (item.item_id, item.revision),
                    ).fetchone()
                    require(
                        (task[0] if task else None) == (encoded(entry.composite) if entry.composite else None),
                        "Task revision is immutable",
                    )
                    if authors is not None and (item.item_id, item.revision) in authors:
                        declared = db.execute(
                            "SELECT author FROM app_item_authors WHERE item_id=? AND revision=?",
                            (item.item_id, item.revision),
                        ).fetchone()
                        require(
                            (declared[0] if declared else None) == authors[(item.item_id, item.revision)],
                            "author_conflict: the revision was imported with another author",
                        )
                    continue
                # Certificate-only rebinds carry old cascade approval forward;
                # they do not authorize upgrading an existing learner database.
                # Exact reimports above remain idempotent, and independently
                # validated new revisions can still restore unavailable content.
                certificate_only = any(
                    stage.revision.startswith("certificate_only_rebind_v1:")
                    or "certificate_only_rebind_v1" in stage.reason_codes
                    for stage in item.validation
                )
                require(
                    not existing_items or not certificate_only,
                    "Certificate-only revisions require a fresh application database",
                )
                active = db.execute(
                    "SELECT revision FROM active_items WHERE item_id=?", (item.item_id,)
                ).fetchone()
                require(
                    active is None or active[0] < item.revision,
                    "Active revision cannot decrease",
                )
                db.execute(
                    "INSERT INTO items VALUES (?,?,?,?,?,?)",
                    (
                        item.item_id,
                        item.revision,
                        item.answer_key.dictionary_manifest_sha256,
                        item.answer_key.contract_sha256,
                        encoded(item),
                        encoded(exercise),
                    ),
                )
                db.execute(
                    "INSERT INTO app_materials VALUES (?,?,?)",
                    (item.item_id, item.revision, encoded(entry.material)),
                )
                if entry.composite is not None:
                    db.execute(
                        "INSERT INTO app_tasks VALUES (?,?,?)",
                        (item.item_id, item.revision, encoded(entry.composite)),
                    )
                if authors is not None and (item.item_id, item.revision) in authors:
                    declare_author(db, item.item_id, item.revision, authors[(item.item_id, item.revision)])
                status = (
                    item.status
                    if item.status in {"ready", "quarantined", "retired"}
                    else "pending"
                )
                if active is None:
                    db.execute(
                        "INSERT INTO active_items VALUES (?,?,?)",
                        (item.item_id, item.revision, status),
                    )
                else:
                    db.execute(
                        "UPDATE active_items SET revision=?,status=? WHERE item_id=?",
                        (item.revision, status, item.item_id),
                    )
                # Resolve attached old actions before invalidating their revision.
                # An answered action contributes its reported duration, never an
                # acknowledgement or another exposure to the superseded key.
                cancelled = db.execute(
                    "SELECT p.presentation_id FROM presentations p JOIN app_sessions s "
                    "ON s.open_presentation_id=p.presentation_id WHERE p.item_id=? AND p.revision<>?",
                    (item.item_id, item.revision),
                ).fetchall()
                for row in cancelled:
                    store.cancel_action(db, row[0], closed_at_ms=self.clock(), reason="item_replaced")
                db.execute(
                    "UPDATE presentation_status SET status='invalidated',accepted_answer_id=NULL,closed_at_ms=? WHERE status IN ('open','answered') AND presentation_id IN (SELECT presentation_id FROM presentations WHERE item_id=? AND revision<>?)",
                    (self.clock(), item.item_id, item.revision),
                )
        return {"imported": len(bundle.entries)}

    def inventory(self, db):
        """The entries that may be served now: ready ones, and unjudged ones when the operator allows them."""
        return [entry for entry, permission in self.standing(db) if permission == "ready" or self.serve_unjudged]

    def standing(self, db):
        """Every active ready entry that is not quarantined, with its serving permission."""
        standing = Standing.load(db)
        result = []
        for entry in self._entries(db):
            permission = standing.permission(entry[0])
            if permission != "quarantined":
                result.append((entry, permission))
        return result

    def _entries(self, db):
        entries = []
        for row in db.execute(
            "SELECT i.body,i.exercise,m.body FROM items i JOIN active_items a USING(item_id,revision) JOIN app_materials m USING(item_id,revision) WHERE a.status='ready' ORDER BY CASE json_extract(i.body,'$.source_kind') WHEN 'tatoeba' THEN 0 ELSE 1 END,i.item_id"
        ):
            entries.append(
                (
                    TaskBankItem.model_validate_json(row[0]),
                    Exercise.model_validate_json(row[1]),
                    Material.model_validate_json(row[2]),
                )
            )
        return entries

    def composites(self, db):
        """The stacked task records of the active revisions, by item and revision."""
        if not self.stacked:
            return {}
        return {
            (row[0], row[1]): Composite.model_validate_json(row[2])
            for row in db.execute(
                "SELECT t.item_id,t.revision,t.body FROM app_tasks t JOIN active_items a USING(item_id,revision)"
            )
        }

    def scheduler(self, store, db, candidates):
        history = DurationHistory()
        # Composite actions have their own cost model and stay out of the one-slot duration strata.
        completed = [
            action
            for row in db.execute("SELECT body FROM app_sessions")
            for action in Session.model_validate_json(row[0]).completed
            if action.attached is None
        ]
        for action in sorted(
            completed, key=lambda a: (a.ended_at_ms, a.duration.action_id)
        ):
            history = history.add(action.duration)
        streaks = unit_streaks(e.event for e in store.envelopes(db))
        gates = lexical_gates(self.predictor.encodings) if self.stacked else None
        return StackingScheduler(store.reducer, candidates, history, streaks=streaks, gates=gates, dose=self.dose)

    def candidates(self, entries, composites=None):
        """Candidate actions of the entries and, per candidate identity, what presents it:
        (item, public exercise, material, task, composite). A stacked entry gives its anchor alone and its tasks."""
        candidates = []
        templates = {}
        for item, exercise, material in entries:
            # A certified MC key can also be used for typing without weakening its
            # contract. The immutable per-presentation public form is saved separately.
            kind = handlers(item.target_skill)
            kind.validate_key(item.answer_key, material)
            composite = (composites or {}).get((item.item_id, item.revision))
            if composite is not None:
                for task in stacked.entry_tasks(item, exercise, composite):
                    modes = [
                        ["multiple_choice", "type_form"] if slot.mode == "multiple_choice" else ["type_form"]
                        for slot in task.slots
                    ]
                    made = (
                        [Candidate.from_task(task, mode) for mode in modes[0]]
                        if len(task.slots) == 1
                        else [Candidate.composite(task, a, b) for a in modes[0] for b in modes[1]]
                    )
                    for candidate in made:
                        candidates.append(candidate)
                        templates[candidate.identity] = (item, exercise, material, task, composite)
                continue
            formats = [exercise]
            if exercise.format == "multiple_choice":
                typed = Exercise.model_validate(
                    {**exercise.model_dump(), "format": "type_form", "choices": []}
                )
                try:
                    certs = material.option_certificates()
                    for tag in item.answer_key.distractors:
                        require(tag.choice_id in certs, "Missing current certificate")
                        kind.certify(item.answer_key, tag, certs[tag.choice_id], material)
                except ValueError:
                    formats = [typed]
                else:
                    formats.append(typed)
            for public in formats:
                candidate = Candidate.from_task(task_from_bank(item, public))
                candidates.append(candidate)
                templates[candidate.identity] = (item, public, material, None, None)
        return candidates, templates

    def ranked_candidates(self, entries, db, session_id):
        last = dict(
            db.execute(
                "SELECT p.item_id,MAX(json_extract(p.body,'$.presented_at_ms')) FROM presentations p JOIN app_presentations a USING(presentation_id) WHERE a.session_id=? GROUP BY p.item_id",
                (session_id,),
            )
        )
        ordered = sorted(
            entries,
            key=lambda entry: (
                0 if entry[0].source_kind == "tatoeba" else 1,
                last.get(entry[0].item_id, -1),
                entry[0].item_id,
            ),
        )
        candidates, templates = self.candidates(ordered, self.composites(db))
        seen, result = set(), []
        for candidate in candidates:
            group = candidate.unit_id, candidate.target_skill, candidate.format
            # A two-slot action is a variant of its anchor's key, not another candidate for the unit.
            if candidate.attached is not None:
                result.append(candidate)
            elif group not in seen:
                seen.add(group)
                result.append(candidate)
        return result, templates

    def create_session(self, request: SessionInput):
        store = self.store()
        with store.connection() as db, transaction(db):
            checkpoint = store.learning_checkpoint(db)
            now = max(self.clock(), checkpoint.effective_at_ms)
            entries = self.scoped_entries(self.inventory(db), request)
            candidates, _ = self.candidates(entries, self.composites(db))
            units = set(request.unit_ids or self.predictor.encodings)
            require(units <= set(self.predictor.encodings), "Unknown scoped unit")
            # Only matching material contributes to this session's review backlog.
            # Keep the catalog scope separately for future bank arrivals.
            review_units = units & {
                item.answer_key.target_units[0].unit_id for item, _, _ in entries
            }
            session = self.scheduler(store, db, candidates).start(
                checkpoint,
                session_id=str(uuid4()),
                now_ms=now,
                budget_seconds=request.budget_seconds,
                scope_unit_ids=sorted(review_units),
                format_scope=request.format,
            )
            session = session.model_copy(update={"scope_unit_ids": sorted(units)})
            # Preserve the exact filters even when no ready bank item exists yet.
            db.execute(
                "INSERT INTO app_sessions VALUES (?,?,'active',NULL,NULL)",
                (session.id, encoded(session)),
            )
            db.execute(
                "INSERT INTO records VALUES ('AppScope',?,?)",
                (session.id, encoded(request)),
            )
            save_skill_boundary(db, session.id, "start", checkpoint, now)
        return self.session_status(session.id)

    @staticmethod
    def scoped_entries(entries, scope):
        """The entries a session may serve. A topic filter keeps only entries tagged with a chosen topic, so an entry tagged
        ``general`` is served only without a topic filter or when ``general`` is chosen."""
        return [
            (item, exercise, material)
            for item, exercise, material in entries
            if (not scope.skills or item.target_skill in scope.skills)
            and (not scope.topics or set(item.topics) & set(scope.topics))
            and (not scope.unit_ids or item.answer_key.target_units[0].unit_id in scope.unit_ids)
        ]

    def session_status(self, session_id):
        store = self.store()
        with store.connection() as db:
            row = db.execute(
                "SELECT * FROM app_sessions WHERE session_id=?", (session_id,)
            ).fetchone()
            if row is None:
                raise KeyError("session")
            session = Session.model_validate_json(row["body"])
            now = max(self.clock(), store.learning_checkpoint(db).effective_at_ms)
            status = (
                "expired" if row["status"] != "completed" and now >= session.horizon_at_ms else row["status"]
            )
            presentation_id = row["open_presentation_id"]
            if status == "expired" and presentation_id:
                session = store.cancelled_session(db, session, presentation_id, closed_at_ms=now)
                presentation_id = None
            pending = None
            if presentation_id:
                result = db.execute(
                    "SELECT r.body FROM answers a JOIN app_results r USING(answer_id) WHERE presentation_id=?",
                    (presentation_id,),
                ).fetchone()
                if result:
                    pending = json.loads(result[0])
            return {
                "id": session.id,
                "status": status,
                "reason": "session_expired" if status == "expired" else row["reason"],
                "budget_seconds": session.budget_seconds,
                "active_seconds": session.accounted_active_seconds,
                "remaining_seconds": session.remaining_seconds,
                "horizon_at_ms": session.horizon_at_ms,
                "items_done": len(session.completed),
                "presentation_id": presentation_id,
                "pending_feedback": pending,
            }

    @staticmethod
    def session_scope(db, session_id) -> SessionInput:
        return SessionInput.model_validate_json(
            db.execute("SELECT body FROM records WHERE family='AppScope' AND record_id=?", (session_id,)).fetchone()[0]
        )

    @staticmethod
    def shown_topic(exercise, chosen):
        """The topic on the task's badge: the first topic the session chose that the task carries, else the task's first topic."""
        return next((t for t in chosen if t in exercise.topics), exercise.topics[0] if exercise.topics else None)

    def _stacked_public(self, exercise, snapshot_data, selection, task, modes, issued, composite, chosen=()):
        """One exercise with a control per typed slot and per sub-choice; nothing of any key leaves the server."""
        skill = selection.action.candidate.target_skill
        public = exercise.model_dump(mode="json")
        for private in ("sentence_with_marker", "choices", "target_lemma"):
            del public[private]
        return {
            **public,
            "id": exercise.exercise_id,
            "type": "stacked",
            "kind": "Нове" if selection.action.action_kind == "introduction" else "Повторення",
            "situation": self.shown_topic(exercise, chosen),
            **stacked.payload(task, modes, issued, composite),
            "skill": {"id": skill, "label": ALL_LABELS[skill], "before": snapshot_data["skill_propensity"], "ci": None},
            "recall": snapshot_data["recall_probability"],
        }

    def _public(self, exercise, snapshot_data, selection, key, chosen=()):
        before, after = exercise.sentence_with_marker.split("{gap}")
        skill = selection.action.candidate.target_skill
        wording = wording_for(key)
        prompt_language, answer_language = wording.languages(key)
        labels = ALL_LABELS if self.stacked else KIND_LABELS
        return {
            **exercise.model_dump(mode="json"),
            "id": exercise.exercise_id,
            "type": "typed" if exercise.format == "type_form" else "multiple_choice",
            "kind": "Нове"
            if selection.action.action_kind == "introduction"
            else "Повторення",
            "situation": self.shown_topic(exercise, chosen),
            "before": before,
            "after": after,
            "hint": exercise.target_lemma,
            "instruction": shown_instruction(key, self.stacked),
            "prompt_lang": prompt_language,
            "answer_lang": answer_language,
            "options": [{"id": c.choice_id, "text": c.text} for c in exercise.choices],
            "skill": {
                "id": skill,
                "label": labels[skill],
                "before": snapshot_data["skill_propensity"],
                "ci": None,
            },
            "recall": snapshot_data["recall_probability"],
        }

    def next(self, session_id):
        store = self.store()
        with store.connection() as db, transaction(db):
            row = db.execute(
                "SELECT * FROM app_sessions WHERE session_id=?", (session_id,)
            ).fetchone()
            if row is None:
                raise KeyError("session")
            # Completion is terminal even if new content becomes eligible later.
            if row["status"] == "completed":
                return 204, None
            session = Session.model_validate_json(row["body"])
            cp = store.learning_checkpoint(db)
            now = max(self.clock(), cp.effective_at_ms)
            if now >= session.horizon_at_ms:
                store.expire_session(db, session_id, closed_at_ms=now)
                return 204, None
            if row["open_presentation_id"]:
                p = db.execute(
                    "SELECT ap.*,ps.status,pr.item_id,pr.revision FROM app_presentations ap JOIN presentation_status ps USING(presentation_id) JOIN presentations pr USING(presentation_id) WHERE presentation_id=?",
                    (row["open_presentation_id"],),
                ).fetchone()
                if p["status"] == "open" and servable(db, p["item_id"], p["revision"], self.serve_unjudged) is None:
                    # Its permission changed since it was shown: withdraw it like a learner flag and choose again.
                    self.withdraw(store, db, p["item_id"], p["revision"])
                    p = {"status": "withdrawn"}
                if p["status"] == "open":
                    public = Exercise.model_validate_json(p["exercise"])
                    chosen = self.session_scope(db, session_id).topics
                    shown = db.execute(
                        "SELECT task_id,modes,controls FROM app_task_presentations WHERE presentation_id=?",
                        (row["open_presentation_id"],),
                    ).fetchone()
                    if shown is not None:
                        return 200, self._marked(db, row["open_presentation_id"], self._stacked_public(
                            public,
                            json.loads(p["snapshot"]),
                            Selection.model_validate_json(p["selection"]),
                            store.reducer.tasks[(shown[0], public.revision)],
                            json.loads(shown[1]),
                            json.loads(shown[2]),
                            self.composites(db)[(public.exercise_id, public.revision)],
                            chosen,
                        ))
                    return 200, self._marked(db, row["open_presentation_id"], self._public(
                        public,
                        json.loads(p["snapshot"]),
                        Selection.model_validate_json(p["selection"]),
                        store.reducer.keys[(public.exercise_id, public.revision)],
                        chosen,
                    ))
                if p["status"] == "answered":
                    return 409, {
                        "code": "feedback_pending",
                        "message": "Підтвердьте перегляд результату останньої відповіді.",
                    }
                db.execute(
                    "UPDATE app_sessions SET open_presentation_id=NULL WHERE session_id=?",
                    (session_id,),
                )
            scope = self.session_scope(db, session_id)
            standing = self.standing(db)
            permissions = {(item.item_id, item.revision): permission for (item, _, _), permission in standing}
            entries = self.scoped_entries([entry for entry, _ in standing], scope)
            waiting, held = None, False
            if any(permissions[(item.item_id, item.revision)] == "unjudged" for item, _, _ in entries):
                waiting = self._certify_ahead(store, db, session, cp, now, session_id, entries, permissions)
                if not self.serve_unjudged:
                    held = True
                    entries = [e for e in entries if permissions[(e[0].item_id, e[0].revision)] == "ready"]
            candidates, templates = self.ranked_candidates(entries, db, session_id)
            scheduler = self.scheduler(store, db, candidates)
            selection = scheduler.choose(session, cp, now)
            db.execute(
                "UPDATE app_sessions SET body=? WHERE session_id=?",
                (encoded(selection.session), session_id),
            )
            decision = selection.decision
            # Repeated stopped polling has the same deterministic decision identity.
            prior_decision = db.execute(
                "SELECT body FROM scheduler_decisions WHERE decision_id=?",
                (decision.id,),
            ).fetchone()
            if prior_decision is None:
                db.execute(
                    "INSERT INTO scheduler_decisions VALUES (?,?)",
                    (decision.id, encoded(decision)),
                )
            else:
                require(
                    prior_decision[0] == encoded(decision),
                    "Conflicting scheduler decision identity",
                )
            if selection.action is None:
                reason = (
                    "budget_exhausted"
                    if session.remaining_seconds <= 0
                    else "no_eligible_item"
                )
                if (not (candidates or held) or waiting) and session.remaining_seconds > 0:
                    # Items held back for want of a judge come first; only a truly empty bank asks for new content.
                    job_id = waiting or digest(scope.model_dump(mode="json"))
                    if not waiting:
                        db.execute(
                            "INSERT OR IGNORE INTO app_content_jobs VALUES (?,?,?,'queued','bank_empty')",
                            (job_id, job_id, encoded(scope)),
                        )
                    db.execute(
                        "UPDATE app_sessions SET reason='content_pending' WHERE session_id=?",
                        (session_id,),
                    )
                    job = db.execute(
                        "SELECT status,reason FROM app_content_jobs WHERE job_id=?",
                        (job_id,),
                    ).fetchone()
                    return 202, {
                        "code": "content_pending",
                        "job_id": job_id,
                        "job_status": job["status"],
                        "reason": job["reason"],
                        "message": "Готуємо перевірені вправи.",
                    }
                db.execute(
                    "UPDATE app_sessions SET status='completed',reason=? WHERE session_id=?",
                    (reason, session_id),
                )
                db.execute(
                    "INSERT INTO records VALUES ('AppSessionAvailability',?,?)",
                    (session_id, dump(selection_availability(selection, cp, self.predictor, candidates, now))),
                )
                save_skill_boundary(db, session_id, "end", cp, now)
                return 204, None
            item, exercise, material, task, composite = templates[selection.action.candidate.identity]
            presentation = Presentation(
                id=str(uuid4()),
                item_id=item.item_id,
                revision=item.revision,
                presented_at_ms=now,
                status="open",
                scheduler_decision_id=decision.id,
                model_revision=cp.model.state_revision,
                expires_at_ms=session.horizon_at_ms,
            )
            # Resource choice IDs may be descriptive. Never reveal them or a fixed
            # accepted-first ordering: issue random, persisted presentation aliases.
            from secrets import SystemRandom

            choice_map = {str(uuid4()): c.choice_id for c in exercise.choices}
            by_id = {c.choice_id: c.text for c in exercise.choices}
            choices = [
                {"choice_id": alias, "text": by_id[internal]}
                for alias, internal in choice_map.items()
            ]
            SystemRandom().shuffle(choices)
            if composite is not None:
                # The public record of a stacked presentation is the entry's typed exercise; its controls are saved apart.
                action = selection.action
                modes = {task.slots[0].slot_id: action.candidate.format}
                if action.candidate.attached is not None:
                    modes[task.slots[1].slot_id] = action.candidate.attached.format
                issued = stacked.issue_controls(task, modes, lambda: str(uuid4()), SystemRandom().shuffle)
            public = Exercise.model_validate(
                {
                    **exercise.model_dump(),
                    "presentation_id": presentation.id,
                    "expires_at_ms": session.horizon_at_ms,
                    "estimated_seconds": selection.action.cost_seconds,
                    "choices": choices,
                }
            )
            prediction = snapshot(
                cp, self.predictor, selection.action.candidate.unit_id, now
            ).model_dump(mode="json")
            # Only tracked skills have a propensity; a translation task has none.
            prediction["skill_propensity"] = (
                propensity(next(s for s in cp.model.skills if s.skill == item.target_skill), now)
                if (LATEST if self.stacked else KINDS).slot(item.target_skill).skill_state
                else None
            )
            db.execute(
                "INSERT INTO presentations VALUES (?,?,?,?,?)",
                (
                    presentation.id,
                    item.item_id,
                    item.revision,
                    decision.id,
                    encoded(presentation),
                ),
            )
            db.execute(
                "INSERT INTO presentation_status VALUES (?,'open',NULL,NULL)",
                (presentation.id,),
            )
            db.execute(
                "INSERT INTO app_presentation_permission VALUES (?,?)",
                (presentation.id, permissions[(item.item_id, item.revision)]),
            )
            db.execute(
                "INSERT INTO app_presentations VALUES (?,?,?,?,?,?,?)",
                (
                    presentation.id,
                    session_id,
                    encoded(public),
                    encoded(selection),
                    dump(prediction),
                    digest(material.model_dump(mode="json")),
                    dump(choice_map),
                ),
            )
            if composite is not None:
                db.execute(
                    "INSERT INTO app_task_presentations VALUES (?,?,?,?)",
                    (presentation.id, task.task_id, dump(modes), dump(issued)),
                )
            db.execute(
                "UPDATE app_sessions SET open_presentation_id=?,reason=NULL WHERE session_id=?",
                (presentation.id, session_id),
            )
            if composite is not None:
                return 200, self._marked(db, presentation.id, self._stacked_public(public, prediction, selection, task, modes, issued, composite, scope.topics))
            return 200, self._marked(db, presentation.id, self._public(public, prediction, selection, item.answer_key, scope.topics))

    @staticmethod
    def _marked(db, presentation_id, payload):
        """Content no independent judge has accepted is shown as such."""
        row = db.execute("SELECT permission FROM app_presentation_permission WHERE presentation_id=?", (presentation_id,)).fetchone()
        return {**payload, "unjudged": True} if row is not None and row[0] == "unjudged" else payload

    def _certify_ahead(self, store, db, session, cp, now, session_id, entries, permissions):
        """Queue certification of the unjudged items the planner would reach first (at most three).
        Returns the job of the item it would choose when that is unjudged."""
        candidates, templates = self.ranked_candidates(entries, db, session_id)
        queued, waiting, standing = [], None, Standing.load(db)
        for rank, action in enumerate(self.scheduler(store, db, candidates).ranked(session, cp, now)):
            item = templates[action.candidate.identity][0]
            key = item.item_id, item.revision
            # A job that no judge can finish is never queued: such an item just stays unjudged.
            if permissions[key] == "unjudged" and key not in queued and certify.blocked(item, standing.authors(item)) is None:
                queued.append(key)
                job = certify.queue(db, *key, "chosen" if rank == 0 else "lookahead")
                if rank == 0:
                    waiting = job
                if len(queued) == LOOKAHEAD:
                    break
        return waiting

    def submit(self, request: AnswerInput, request_key: str):
        request_hash = digest(request.model_dump(mode="json"))
        store = self.store(submission=(request_hash, request))
        with store.connection() as db:
            prior = db.execute(
                "SELECT payload_sha256,answer_id FROM app_requests WHERE request_key=?",
                (request_key,),
            ).fetchone()
            if prior:
                if prior[0] != request_hash:
                    raise Conflict("Idempotency key reused with different content")
                return store.result(prior[1])
            row = db.execute(
                "SELECT exercise,selection,choice_map FROM app_presentations WHERE presentation_id=?",
                (request.presentation_id,),
            ).fetchone()
            if row is None:
                raise KeyError("presentation")
            exercise = Exercise.model_validate_json(row[0])
            require(
                (request.exercise_id, request.exercise_revision) == (exercise.exercise_id, exercise.revision),
                "Wrong item revision",
            )
            selection = Selection.model_validate_json(row[1])
            choice_map = json.loads(row[2])
            shown = db.execute(
                "SELECT task_id,modes,controls FROM app_task_presentations WHERE presentation_id=?",
                (request.presentation_id,),
            ).fetchone()
            # A stacked presentation takes one value per control, or a don't know; any other takes a text or a choice.
            require(
                (shown is not None and request.kind in {"slots", "dont_know"})
                or (shown is None and request.kind != "slots"),
                "The answer does not fit the presentation",
            )
            private_choice = None
            if request.kind == "choice":
                require(request.choice_id in choice_map, "Unknown presentation choice")
                private_choice = choice_map[request.choice_id]
                template_row = db.execute(
                    "SELECT exercise FROM items WHERE item_id=? AND revision=?",
                    (request.exercise_id, request.exercise_revision),
                ).fetchone()
                require(template_row is not None, "Unknown item revision")
                template = Exercise.model_validate_json(template_row[0])
                exercise = Exercise.model_validate(
                    {**exercise.model_dump(), "choices": template.choices}
                )
            material_row = db.execute(
                "SELECT body FROM app_materials WHERE item_id=? AND revision=?",
                (request.exercise_id, request.exercise_revision),
            ).fetchone()
            require(material_row is not None, "Unknown item revision")
            material = Material.model_validate_json(material_row[0])
            composite = None
            if shown is not None:
                composite = Composite.model_validate_json(
                    db.execute(
                        "SELECT body FROM app_tasks WHERE item_id=? AND revision=?",
                        (request.exercise_id, request.exercise_revision),
                    ).fetchone()[0]
                )
        now = self.clock()
        require(
            selection.started_at_ms <= request.submitted_at_ms <= now,
            "Invalid answer clock",
        )
        require(
            request.elapsed_ms + request.interruption_ms
            <= now - selection.started_at_ms,
            "Reported activity exceeds wall duration",
        )
        item = store.get_item(request.exercise_id, request.exercise_revision)
        if shown is not None:
            # Each slot is judged by its kind's dictionary handlers; the whole answer is credited together.
            graded = stacked.grade(
                request, request_key, str(uuid4()), store.reducer.tasks[(shown[0], item.revision)],
                json.loads(shown[1]), json.loads(shown[2]), item, exercise, material, composite,
            )
            store.stacked = graded
            saved, _, _ = store.submit(
                graded.answer,
                graded.diagnosis,
                expected_contract_hash=item.answer_key.contract_sha256,
                model_policy_version=store.reducer.policy_version,
                recorded_at_ms=now,
                scored=graded.scored,
            )
            return self._settled(store, saved, request_key, request_hash)
        answer = LearnerAnswer(
            answer_id=str(uuid4()),
            presentation_id=request.presentation_id,
            exercise_id=request.exercise_id,
            exercise_revision=request.exercise_revision,
            submitted_at_ms=request.submitted_at_ms,
            kind=request.kind,
            raw_text=request.raw_text,
            choice_id=private_choice if request.kind == "choice" else request.choice_id,
            elapsed_ms=request.elapsed_ms,
            idempotency_key=request_key,
            payload_sha256="0" * 64,
        )
        answer = LearnerAnswer.model_validate(
            {**answer.model_dump(), "payload_sha256": payload_hash(answer)}
        )
        # Pure dictionary diagnosis is outside BEGIN IMMEDIATE.
        kind = handlers(item.target_skill)
        diagnosis = kind.diagnose(item.answer_key, answer, material, exercise)
        answer = LearnerAnswer.model_validate({
            **answer.model_dump(),
            'acceptance': kind.accept(item.answer_key, answer, diagnosis, material),
        })
        scored = None
        if self.stacked:
            # Credit policy v2 for a one-slot task: the slot's own atoms, folded by the task credit rule.
            task = store.reducer.tasks[(item.item_id, item.revision)]
            dont_know = answer.kind == "dont_know"
            modes = {task.slots[0].slot_id: exercise.format}
            atoms = credit_task(
                answer.answer_id, task,
                [None if dont_know else [] if diagnosis.outcome == "invalid_item" else kind.credit(answer, diagnosis, item.answer_key, exercise)],
                dont_know=dont_know, modes=modes,
            )
            scored = ScoredTask(atoms, sorted({a.unit_id for a in atoms if a.skill is None and a.outcome == "success"}), modes)
        saved, _, _ = store.submit(
            answer,
            diagnosis,
            expected_contract_hash=item.answer_key.contract_sha256,
            model_policy_version=store.reducer.policy_version,
            recorded_at_ms=now,
            scored=scored,
        )
        return self._settled(store, saved, request_key, request_hash)

    @staticmethod
    def _settled(store, saved, request_key, request_hash):
        # A parallel duplicate must also match the supplementary timing payload.
        with store.connection() as db:
            persisted = db.execute(
                "SELECT payload_sha256 FROM app_requests WHERE request_key=?",
                (request_key,),
            ).fetchone()
            if persisted[0] != request_hash:
                raise Conflict("Idempotency key reused with different content")
        return store.result(saved.answer_id)

    def acknowledge(self, answer_id, request: AckInput):
        store = self.store(acknowledgement=request)
        with store.connection() as db:
            row = db.execute(
                "SELECT selection FROM app_presentations ap JOIN answers a USING(presentation_id) WHERE answer_id=?",
                (answer_id,),
            ).fetchone()
            if row is None:
                raise KeyError("answer")
            start = Selection.model_validate_json(row[0]).started_at_ms
        now = self.clock()
        require(start <= request.received_at_ms <= now, "Invalid feedback clock")
        require(
            request.elapsed_ms + request.interruption_ms <= now - start,
            "Reported activity exceeds wall duration",
        )
        event = store.acknowledge_feedback(
            answer_id, received_at_ms=request.received_at_ms, recorded_at_ms=now
        )
        return {
            "answer_id": answer_id,
            "feedback_acknowledged": True,
            "event_sequence": event.sequence,
        }

    def withdraw(self, store, db, item_id, revision):
        """Take a revision out of its open presentations and sessions, as a learner flag does."""
        db.execute(
            "UPDATE presentation_status SET status='invalidated',closed_at_ms=? WHERE status='open' AND presentation_id IN (SELECT presentation_id FROM presentations WHERE item_id=? AND revision=?)",
            (self.clock(), item_id, revision),
        )
        cancelled = db.execute(
            "SELECT s.session_id,ap.selection,r.body FROM app_sessions s JOIN app_presentations ap ON ap.presentation_id=s.open_presentation_id JOIN presentations p ON p.presentation_id=ap.presentation_id LEFT JOIN answers a ON a.presentation_id=p.presentation_id LEFT JOIN app_results r USING(answer_id) WHERE p.item_id=? AND p.revision=?",
            (item_id, revision),
        ).fetchall()
        for row in cancelled:
            selection = Selection.model_validate_json(row[1])
            if row[2]:
                result = json.loads(row[2])
                completed = Scheduler(store.reducer, []).complete(
                    selection.session,
                    selection,
                    ended_at_ms=max(
                        self.clock(),
                        selection.started_at_ms
                        + result["elapsed_ms"]
                        + result["interruption_ms"],
                    ),
                    actual_active_seconds=result["elapsed_ms"] / 1000,
                    interrupted_seconds=result["interruption_ms"] / 1000,
                )
                db.execute(
                    "UPDATE app_sessions SET body=? WHERE session_id=?",
                    (encoded(completed), row[0]),
                )
            db.execute(
                "UPDATE app_sessions SET open_presentation_id=NULL,reason='item_quarantined' WHERE session_id=?",
                (row[0],),
            )

    def flag(self, item_id, request):
        store = self.store()
        with store.connection() as db, transaction(db):
            current = db.execute(
                "SELECT revision,status FROM active_items WHERE item_id=?", (item_id,)
            ).fetchone()
            if (
                current is None
                or current["revision"] != request.revision
                or current["status"] not in {"ready", "quarantined"}
            ):
                raise Conflict("Item revision is unavailable")
            db.execute(
                "UPDATE active_items SET status='quarantined' WHERE item_id=?",
                (item_id,),
            )
            db.execute(
                "INSERT INTO app_flags VALUES (?,?,?,?,?)",
                (str(uuid4()), item_id, request.revision, request.reason, self.clock()),
            )
            # An explicit bad-content report can revoke prior evidence. Preserve the
            # full original chain and rebuild learning after every revocation.
            if request.void_evidence:
                events = db.execute(
                    "SELECT e.body FROM events e WHERE json_extract(e.body,'$.item_id')=? AND json_extract(e.body,'$.item_revision')=? AND kind='answer_scored' AND NOT EXISTS(SELECT 1 FROM events v WHERE v.supersedes_event_id=e.event_id)",
                    (item_id, request.revision),
                ).fetchall()
                from delearn.domain.contracts import LearningEvent

                for row in events:
                    scored = LearningEvent.model_validate_json(row[0])
                    store._append(
                        db,
                        occurred_at_ms=self.clock(),
                        recorded_at_ms=self.clock(),
                        kind="evidence_voided",
                        answer_id=scored.answer_id,
                        diagnosis_id=scored.diagnosis_id,
                        item_id=item_id,
                        item_revision=request.revision,
                        format=scored.format,
                        atoms=[],
                        exposure_unit_ids=[],
                        supersedes_event_id=scored.event_id,
                        model_policy_version=scored.model_policy_version,
                        credit_policy=scored.credit_policy,
                    )
            self.withdraw(store, db, item_id, request.revision)
        return {
            "item_id": item_id,
            "revision": request.revision,
            "status": "quarantined",
        }

    def progress(self):
        store = self.store()
        with store.connection() as db:
            cp = store.learning_checkpoint(db)
            now = max(self.clock(), cp.effective_at_ms)
            pending = store.pending_feedback_answer_ids(db, now)
        unit_skills = {}
        labels = ALL_LABELS if self.stacked else KIND_LABELS
        keys = list(store.reducer.keys.values()) + [
            slot.key for task in store.reducer.tasks.values() for slot in task.slots
        ]
        for key in keys:
            for constraint in key.tested_constraints:
                for unit in key.target_units:
                    if unit.lemma_id == constraint.target_lemma_id or is_rule_cell(unit):
                        unit_skills.setdefault(unit.unit_id, set()).add(
                            constraint.skill
                        )
        words = [
            {
                "unit_id": u.unit_id,
                "lexeme": self.predictor.encodings[u.unit_id].unit.lemma,
                # Units that share a lemma differ by the skill they train.
                "skill_label": ", ".join(
                    labels[skill] for skill in sorted(unit_skills.get(u.unit_id, ()))
                ),
                "recall": self.predictor.probability(cp.model, u.unit_id, now),
            }
            for u in cp.model.units
            if u.introduced
        ]
        skills = [
            {
                "id": s.skill,
                "label": SKILL_LABELS[s.skill],
                "mastery": propensity(s, now),
                "ci": None,
                "parameter_status": s.parameter_status,
                "answered": s.success_mass + s.failure_mass > 0,
            }
            for s in cp.model.skills
        ]
        return {
            "skills": skills,
            "words": words,
            "words_due": sum(w["recall"] <= 0.9 for w in words),
            "forecast": None,
            "state_revision": cp.model.state_revision,
            "pending_feedback_answer_ids": pending,
        }
