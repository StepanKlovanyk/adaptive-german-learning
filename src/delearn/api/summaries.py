"""Presentation-only session skill boundaries; immutable grading stays untouched."""

import json
import math
from decimal import ROUND_HALF_UP, Decimal

from delearn.api.models import SKILL_LABELS
from delearn.knowledge.pfa import propensity
from delearn.learning.policy import Session
from delearn.learning.state import Checkpoint, initial
from delearn.repro import canonical


def selection_availability(selection, checkpoint, predictor, candidates, now_ms):
    """Explain a frozen stop without changing the scheduler's eligibility rules."""
    decision = selection.decision
    known = {"time_infeasible", "new_dose_cap", "review_reservation", "unit_cap", "lemma_cap",
             "repeat_time_spacing", "repeat_exercise_spacing", "budget_exhausted"}
    constraints = {reason.rsplit(":", 1)[-1] for reason in decision.constraint_reasons} & known
    if decision.candidate_item_ids:
        constraints.add("gain_threshold")
    if not constraints and any(reason.endswith(":format_policy") for reason in decision.constraint_reasons):
        constraints.add("format_unavailable")
    blocked = {c.item_id for c in candidates if f"{c.item_id}:new_dose_cap" in decision.constraint_reasons}
    units = {c.unit_id for c in candidates if selection.session.format_scope in {"auto", c.format}}
    future = [predictor.due_at_ms(checkpoint.model, unit) for unit in units]
    future = [due for due in future if math.isfinite(due) and due > now_ms]
    return {"constraints": sorted(constraints), "new_material_blocked_count": len(blocked),
            "next_review_at_ms": math.ceil(min(future)) if future else None}


def _values(checkpoint, at_ms):
    return {s.skill: propensity(s, at_ms) for s in checkpoint.model.skills}


def save_skill_boundary(db, session_id, boundary, checkpoint, at_ms):
    body = {
        "at_ms": at_ms,
        "last_event_sequence": checkpoint.model.last_event_sequence,
        "skills": _values(checkpoint, at_ms),
    }
    db.execute(
        "INSERT OR IGNORE INTO records VALUES (?,?,?)",
        ("AppSessionSkill" + boundary.title(), session_id, canonical(body).decode("utf-8")),
    )


def _saved_values(db, session_id, boundary):
    row = db.execute(
        "SELECT body FROM records WHERE family=? AND record_id=?",
        ("AppSessionSkill" + boundary.title(), session_id),
    ).fetchone()
    return json.loads(row[0])["skills"] if row else None


def checkpoint_at(store, db, at_ms, revision_limit=None):
    row = db.execute(
        "SELECT body FROM app_checkpoints WHERE json_extract(body,'$.effective_at_ms')<=? "
        "AND (? IS NULL OR json_extract(body,'$.model.state_revision')<=?) ORDER BY sequence DESC LIMIT 1",
        (at_ms, revision_limit, revision_limit),
    ).fetchone()
    return Checkpoint.model_validate_json(row[0]) if row else initial(store.reducer.predictor)


def _historical_values(store, db, session, *, end, expired):
    # Older databases have no boundary receipts. Reconstruct from immutable
    # checkpoint/selection prefixes, never from today's learner state. Historical
    # terminal decisions did not record their polling time; use the final known
    # activity/checkpoint time rather than inventing one.
    if end and expired:
        at_ms = session.horizon_at_ms
        checkpoint = checkpoint_at(store, db, at_ms)
    elif end:
        decision = db.execute(
            "SELECT body FROM scheduler_decisions WHERE json_extract(body,'$.session_id')=? "
            "AND json_extract(body,'$.chosen_item_id') IS NULL ORDER BY rowid DESC LIMIT 1",
            (session.id,),
        ).fetchone()
        at_ms = max([session.start_at_ms, *[c.ended_at_ms for c in session.completed]])
        if decision:
            revision = json.loads(decision[0])["state_revision"]
            row = db.execute(
                "SELECT body FROM app_checkpoints WHERE json_extract(body,'$.model.state_revision')=? ORDER BY sequence DESC LIMIT 1",
                (revision,),
            ).fetchone()
            checkpoint = Checkpoint.model_validate_json(row[0]) if row else initial(store.reducer.predictor)
            at_ms = max(at_ms, checkpoint.effective_at_ms)
        else:
            checkpoint = checkpoint_at(store, db, at_ms)
    else:
        revision = db.execute(
            "SELECT MIN(json_extract(body,'$.state_revision')) FROM scheduler_decisions WHERE json_extract(body,'$.session_id')=?",
            (session.id,),
        ).fetchone()[0]
        at_ms = session.start_at_ms
        checkpoint = checkpoint_at(store, db, at_ms, revision)
    return _values(checkpoint, at_ms)


def skill_changes(store, db, session_id, status, now_ms):
    row = db.execute("SELECT body,status FROM app_sessions WHERE session_id=?", (session_id,)).fetchone()
    session = Session.model_validate_json(row[0])
    before = _saved_values(db, session_id, "start")
    if before is None:
        before = _historical_values(store, db, session, end=False, expired=False)
    after = _saved_values(db, session_id, "end")
    if after is None:
        if status == "active":
            checkpoint = store.learning_checkpoint(db)
            after = _values(checkpoint, max(now_ms, checkpoint.effective_at_ms))
        else:
            after = _historical_values(store, db, session, end=True, expired=status == "expired" and row["status"] != "completed")
    changes = {"strengthened": [], "weakened": []}
    for skill, label in SKILL_LABELS.items():
        # Match JavaScript toFixed(2), including exact half-cent ties. Decimal
        # from_float preserves the same binary input, unlike decimal text rounding.
        start = Decimal.from_float(before[skill]).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        end = Decimal.from_float(after[skill]).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if start == end:
            continue
        changes["strengthened" if end > start else "weakened"].append({
            "id": skill, "label": label, "before": before[skill], "after": after[skill], "ci": None,
        })
    return changes
