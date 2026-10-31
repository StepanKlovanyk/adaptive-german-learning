"""Reports: what each packaged bank maps to, and what a learner database has served."""

from __future__ import annotations

from collections import Counter
from importlib.resources import files
from pathlib import Path

from delearn.api.models import BankBundle
from delearn.repro import digest
from delearn.storage.repository import Store
from delearn.trust.standing import Standing

PACKAGED_BANKS = ("work", "dtz", "lexical", "translation", "balanced", "lexical-extra")


def keys_digest(identities) -> str:
    """One digest over (item id, revision, key contract digest) of a bank, whatever order it is read in."""
    return digest(sorted(identities))


def bank_report(name: str) -> dict:
    """Permission of every entry of a packaged bank, with a digest of its keys to show none was lost or changed."""
    bundle = BankBundle.model_validate_json(files("delearn").joinpath(f"data/{name}-bank.json").read_text(encoding="utf-8"))
    standing = Standing({}, {}, {})
    counts, authored, not_ready, items = Counter(), 0, [], []
    for entry in bundle.entries:
        permission = standing.permission(entry.item)
        authors = standing.authors(entry.item)
        counts[permission] += 1
        authored += bool(authors)
        items.append({"item_id": entry.item.item_id, "revision": entry.item.revision, "permission": permission,
                      "author": ", ".join(sorted(authors)) or None})
        if permission != "ready":
            not_ready.append({"item_id": entry.item.item_id, "permission": permission})
    return {"entries": len(bundle.entries), "model_authored": authored, "permissions": {k: counts.get(k, 0) for k in ("ready", "unjudged", "quarantined")},
            "not_ready": not_ready, "items": items,
            "keys_sha256": keys_digest([e.item.item_id, e.item.revision, e.item.answer_key.contract_sha256] for e in bundle.entries)}


def serving_report(path: Path) -> dict:
    """Presentations of a learner database by the permission they were served with; `unrecorded` predates the record."""
    with Store(path).connection() as db:
        recorded = db.execute("SELECT 1 FROM sqlite_master WHERE name='app_presentation_permission'").fetchone() is not None
        total = db.execute("SELECT count(*) FROM presentations").fetchone()[0]
        counts = dict(db.execute("SELECT permission,count(*) FROM app_presentation_permission GROUP BY permission")) if recorded else {}
    served = {"ready": counts.get("ready", 0), "unjudged": counts.get("unjudged", 0)}
    unrecorded = total - sum(served.values())
    # Presentations without a record say nothing about what was served: the history is then not established.
    verdict = "served_unjudged" if served["unjudged"] else "unknown" if unrecorded else "clean"
    return {"presentations": total, **served, "unrecorded": unrecorded, "served_unjudged": served["unjudged"] > 0, "verdict": verdict}
