"""Every packaged bank maps to a serving permission without losing an item or changing a key."""

import json
from importlib.resources import files

import pytest

from delearn.repro import digest
from delearn.trust.report import PACKAGED_BANKS, bank_report, keys_digest

# Entries written by a model: the sentences of the work and general banks, and the judged prompts of the lexical bank.
MODEL_AUTHORED = {"work": 42, "dtz": 180, "lexical": 38, "translation": 0}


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
