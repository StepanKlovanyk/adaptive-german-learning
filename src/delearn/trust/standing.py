"""Who wrote an item and who judged it, read from a learner database and the packaged bank records."""

from __future__ import annotations

import json
from collections import defaultdict
from functools import lru_cache
from importlib.resources import files

from delearn.domain.contracts import TaskBankItem
from delearn.repro import canonical, digest
from delearn.trust.permission import UNKNOWN_AUTHOR, Permission, Verdict, content_hash, permission


def _data(name: str):
    return json.loads(files("delearn").joinpath("data/" + name).read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def packaged_llm_authors() -> dict[str, str]:
    """Item id -> the model that wrote the sentence, for the model-written items of the packaged work, general and balanced banks."""
    work = {e["item"]["item_id"]: _data("work-bank.provenance.json")["generator"]["returned_model"]
            for e in _data("work-bank.json")["entries"] if e["item"]["source_kind"] == "llm"}
    general = _data("dtz-bank.provenance.json")
    return {**work, **{i["item_id"]: general["generator"]["model"] for i in general["items"] if i["source"]["kind"] == "llm"},
            **_data("balanced-bank.provenance.json")["authors"]}


@lru_cache(maxsize=1)
def packaged_lexical_authors() -> frozenset[str]:
    """The models that wrote text in the lexical inventory; a lexical item is model-authored only where a judge had to accept it."""
    found = set()

    def walk(node):
        if isinstance(node, dict):
            if isinstance(node.get("ai_model"), str):
                found.add(node["ai_model"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(_data("lexical-inventory.json"))
    return frozenset(found)


class Standing:
    """The records that decide the permission of items in one database."""

    def __init__(self, declared: dict, verdicts: dict, calls: dict):
        self.declared, self.verdicts, self.calls = declared, verdicts, calls

    @classmethod
    def load(cls, db) -> Standing:
        verdicts = defaultdict(list)
        for row in db.execute("SELECT item_id,revision,judge_identity,result,content_sha256 FROM app_item_verdicts ORDER BY rowid"):
            verdicts[(row[0], row[1])].append(Verdict(row[2], row[3], row[4]))
        return cls(
            {(r[0], r[1]): r[2] for r in db.execute("SELECT item_id,revision,author FROM app_item_authors")},
            dict(verdicts),
            {r[0]: r[1] for r in db.execute("SELECT call_id,json_extract(request_json,'$.expected_model') FROM generation_calls WHERE component='context'")},
        )

    def authors(self, item: TaskBankItem) -> set[str]:
        """The models that wrote what the learner sees or what scores; empty when a dictionary, a corpus or rules did."""
        key = (item.item_id, item.revision)
        if key in self.declared:
            return {self.declared[key] or UNKNOWN_AUTHOR}
        if item.generator_call_id is not None and self.calls.get(item.generator_call_id):
            return {self.calls[item.generator_call_id]}
        if item.source_kind == "llm":
            return {packaged_llm_authors().get(item.item_id, UNKNOWN_AUTHOR)}
        if item.source_kind == "lexical_inventory" and item.judge_model_identity is not None:
            return set(packaged_lexical_authors())
        return set()

    def permission(self, item: TaskBankItem, *, quarantined: bool = False) -> Permission:
        return permission(item, self.authors(item), self.verdicts.get((item.item_id, item.revision), ()), quarantined=quarantined)


def servable(db, item_id: str, revision: int, serve_unjudged: bool) -> Permission | None:
    """The permission of the active ready revision when it may be served now, else None."""
    row = db.execute("SELECT i.body FROM items i JOIN active_items a USING(item_id,revision) WHERE a.status='ready' AND i.item_id=? AND i.revision=?",
                     (item_id, revision)).fetchone()
    if row is None:
        return None
    result = Standing.load(db).permission(TaskBankItem.model_validate_json(row[0]))
    return result if result == "ready" or (result == "unjudged" and serve_unjudged) else None


def declare_author(db, item_id: str, revision: int, author: str | None) -> None:
    db.execute("INSERT INTO app_item_authors VALUES (?,?,?)", (item_id, revision, author))


def record_verdict(db, item: TaskBankItem, judge_identity: str, result: str, reasons: list[str], call_id: str | None, now_ms: int) -> None:
    db.execute("INSERT INTO app_item_verdicts VALUES (?,?,?,?,?,?,?,?,?)", (
        digest([item.item_id, item.revision, judge_identity, call_id, now_ms]), item.item_id, item.revision, judge_identity,
        result, canonical(reasons).decode(), call_id, content_hash(item), now_ms))
