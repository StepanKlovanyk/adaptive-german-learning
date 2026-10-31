"""Certification jobs: a judge of another model family reads a stored item once and records its verdict."""

from __future__ import annotations

import re
from uuid import uuid4

from delearn.domain.contracts import TaskBankItem
from delearn.generation.llm import LLMFailure
from delearn.generation.models import Target
from delearn.repro import canonical, digest
from delearn.storage.database import transaction
from delearn.trust.families import family_of
from delearn.trust.permission import UNKNOWN_AUTHOR, has_judge_stage
from delearn.trust.standing import Standing, record_verdict

COHORT = "app-certify"
LEASE_MS = 900_000


def job_id(item_id: str, revision: int) -> str:
    return digest(["certify", item_id, revision])


def queue(db, item_id: str, revision: int, why: str) -> str:
    """Queue the certification of one item revision; asking again changes nothing."""
    identity = job_id(item_id, revision)
    db.execute("INSERT OR IGNORE INTO app_content_jobs VALUES (?,?,?,'queued',?)",
               (identity, identity, canonical({"certify": {"item_id": item_id, "revision": revision}}).decode(), "certify_" + why))
    return identity


def target_of(item: TaskBankItem) -> Target:
    """What the judge reads about a stored item; the facts it needs are those the key already fixes."""
    key = item.answer_key
    constraint = key.tested_constraints[0]
    facts = {}
    if constraint.auxiliary_license_id:
        facts["auxiliary"] = constraint.expected_morph.auxiliary
    if constraint.government_rule_id:
        facts["preposition"] = re.sub(r"\W+$", "", key.canonical_sentence[:key.gap_span.start].split()[-1])
    return Target.model_construct(unit=key.target_units[0], constraint=constraint, fixed_argument_facts=facts, content_policy=None)


def blocked(item: TaskBankItem, authors: set[str]) -> str | None:
    """Why no judge can ever certify this item, or None."""
    if not has_judge_stage(item):
        return "no_judge_for_kind"
    if UNKNOWN_AUTHOR in authors:
        return "author_unknown"
    return "author_family_unknown" if None in {family_of(a) for a in authors} else None


def refusal(item: TaskBankItem, authors: set[str], judge_identity: str) -> str | None:
    """Why this judge may not certify this item, or None."""
    reason = blocked(item, authors)
    if reason is not None:
        return reason
    families = {family_of(a) for a in authors}
    judge = family_of(judge_identity)
    if judge is None:
        return "judge_family_unknown"
    return "judge_family_matches_author" if judge in families else None


def certify(application, generation, item_id: str, revision: int) -> tuple[str, str | None]:
    """Judge one stored item and record the verdict; returns the job status and reason."""
    store = application.store()
    with store.connection() as db:
        row = db.execute("SELECT i.body,a.status FROM items i JOIN active_items a USING(item_id,revision) WHERE i.item_id=? AND i.revision=?",
                         (item_id, revision)).fetchone()
        standing = Standing.load(db)
    if row is None or row[1] != "ready":
        return "pending", "item_not_in_service"
    item = TaskBankItem.model_validate_json(row[0])
    if standing.permission(item) == "ready":
        return "ready", "already_certified"
    route = generation.judge_route
    reason = refusal(item, standing.authors(item), route.actual_model)
    if reason is not None:
        return "pending", reason
    ledger, clock, owner, identity = generation.ledger, generation.clock, str(uuid4()), job_id(item_id, revision)
    ledger.enqueue_record(identity, COHORT, {"certify": {"item_id": item_id, "revision": revision}})
    if not ledger.claim(identity, owner, clock(), LEASE_MS):
        return "pending", "job_already_claimed"
    if not ledger.reserve(identity, owner, clock(), 2 * route.maximum):
        ledger.terminal(identity, owner, clock(), "pending", "budget_exhausted")
        return "pending", "budget_exhausted"
    number = ledger.candidate(identity, owner, clock())
    try:
        result = generation.judge.evaluate(target_of(item), item.answer_key, identity, owner, number)
    except (LLMFailure, ValueError, OSError):
        ledger.terminal(identity, owner, clock(), "pending", "judge_unavailable")
        return "pending", "judge_unavailable"
    now = clock()
    with store.connection() as db, transaction(db):
        record_verdict(db, item, result.model_identity, result.result, result.reason_codes, result.call_id, now)
        if result.result == "fail":
            db.execute("UPDATE active_items SET status='quarantined' WHERE item_id=? AND revision=? AND status='ready'", (item_id, revision))
            application.withdraw(store, db, item_id, revision)
    if result.result == "pass":
        ledger.certified(identity, owner, now, item_id, revision)
        return "ready", None
    reason = "judge_rejected" if result.result == "fail" else "judge_" + result.result
    ledger.terminal(identity, owner, now, "quarantined" if result.result == "fail" else "pending", reason)
    return "pending", reason
