"""Every packaged bank maps to a serving permission without losing an item or changing a key."""

import json
from importlib.resources import files

import pytest

from delearn.repro import digest
from delearn.trust.report import PACKAGED_BANKS, bank_report, keys_digest

# Entries written by a model: the sentences of the work, general and balanced banks, and the judged prompts of the lexical bank.
MODEL_AUTHORED = {"work": 42, "dtz": 180, "lexical": 38, "translation": 0, "balanced": 513, "lexical-extra": 0}


@pytest.mark.parametrize("name", PACKAGED_BANKS)
def test_every_entry_of_a_packaged_bank_stays_ready(name):
    raw = json.loads(files("delearn").joinpath(f"data/{name}-bank.json").read_text(encoding="utf-8"))["entries"]
    report = bank_report(name)
    assert report["entries"] == len(raw)
    assert report["permissions"] == {"ready": len(raw), "unjudged": 0, "quarantined": 0} and report["not_ready"] == []
    assert report["model_authored"] == MODEL_AUTHORED[name]
    # The keys are those of the file itself, read without the models.
    assert report["keys_sha256"] == keys_digest(
        [e["item"]["item_id"], e["item"]["revision"], e["item"]["answer_key"]["contract_sha256"]] for e in raw)


@pytest.mark.parametrize("name", PACKAGED_BANKS)
def test_the_report_lists_every_entry(name):
    raw = json.loads(files("delearn").joinpath(f"data/{name}-bank.json").read_text(encoding="utf-8"))["entries"]
    items = bank_report(name)["items"]
    assert [(i["item_id"], i["revision"]) for i in items] == [(e["item"]["item_id"], e["item"]["revision"]) for e in raw]
    assert {i["permission"] for i in items} == {"ready"}
    assert sum(i["author"] is not None for i in items) == MODEL_AUTHORED[name]


def test_the_digest_depends_on_every_key():
    assert keys_digest([["a", 1, "x"], ["b", 1, "y"]]) == keys_digest([["b", 1, "y"], ["a", 1, "x"]])
    assert keys_digest([["a", 1, "x"]]) != keys_digest([["a", 1, "z"]]) != digest([])


def test_every_new_task_of_the_balanced_bank_names_its_author_and_a_judge_of_another_family():
    from delearn.domain.contracts import TaskBankItem
    from delearn.trust.families import family_of
    from delearn.trust.standing import Standing, packaged_llm_authors

    raw = json.loads(files("delearn").joinpath("data/balanced-bank.json").read_text(encoding="utf-8"))["entries"]
    recorded = json.loads(files("delearn").joinpath("data/balanced-bank.provenance.json").read_text(encoding="utf-8"))["authors"]
    standing = Standing({}, {}, {})
    assert recorded and set(recorded.values()) == {"claude-haiku-5-5"}
    for entry in raw:
        item = TaskBankItem.model_validate(entry["item"])
        if item.item_id not in recorded:
            continue
        # The author is recorded in the bank, not inferred from a generation call that the bank does not carry.
        assert standing.authors(item) == {"claude-haiku-5-5"} and packaged_llm_authors()[item.item_id] == "claude-haiku-5-5"
        assert item.source_kind == "llm" and family_of(item.judge_model_identity) == "openai"
        assert standing.permission(item) == "ready"
    assert {e["item"]["item_id"] for e in raw} >= set(recorded)


def test_the_tatoeba_tasks_of_the_balanced_bank_have_no_model_author():
    from delearn.domain.contracts import TaskBankItem
    from delearn.trust.standing import Standing

    raw = json.loads(files("delearn").joinpath("data/balanced-bank.json").read_text(encoding="utf-8"))["entries"]
    tatoeba = [TaskBankItem.model_validate(e["item"]) for e in raw if e["item"]["source_kind"] == "tatoeba"]
    assert tatoeba and all(Standing({}, {}, {}).authors(item) == set() for item in tatoeba)
