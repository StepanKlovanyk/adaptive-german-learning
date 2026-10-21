"""Known focus fragments do not conceal unsupported parts of a request."""

import json
from pathlib import Path
from typing import get_args

import pytest

from delearn.domain.contracts import Exercise, TaskBankItem, Topic

from tests.e2e.support import setup

pytestmark = pytest.mark.e2e

EXPECTED_TOPICS = [
    "general", "appointments", "work", "housing", "shopping", "travel",
    "authorities", "health", "job_search", "education", "finance", "children",
    "media", "lessons", "mobility",
]


@pytest.mark.parametrize("text,topic", [
    ("Ämter und Behörden", "authorities"), ("Bürgeramt", "authorities"),
    ("органи влади", "authorities"), ("державні установи", "authorities"),
    ("Gesundheit", "health"), ("health", "health"), ("лікарня", "health"),
    ("здоров’я", "health"), ("здоров'я", "health"), ("здоровʼя", "health"),
    ("Arbeit", "work"), ("робота", "work"), ("Jobcenter", "work"),
    ("Arzt", "appointments"),
    ("Arbeitssuche", "job_search"), ("пошук роботи", "job_search"),
    ("Aus- und Weiterbildung", "education"), ("освіта та підвищення кваліфікації", "education"),
    ("Banken und Versicherungen", "finance"), ("банки та страхування", "finance"),
    ("Betreuung und Ausbildung der Kinder", "children"), ("догляд та освіта дітей", "children"),
    ("догляд і навчання дітей", "children"),
    ("Einkaufen", "shopping"), ("покупки", "shopping"),
    ("Mediennutzung", "media"), ("використання медіа", "media"),
    ("Mobilität", "mobility"), ("мобільність", "mobility"),
    ("Unterricht", "lessons"), ("заняття", "lessons"),
    ("Wohnen", "housing"), ("житло", "housing"),
    ("подорож", "travel"),
])
def test_topic_aliases_preserve_skill_focus(tmp_path, text, topic):
    _, client, _, _ = setup(tmp_path / "app.sqlite")
    parsed = client.post("/scope/parse", json={"text": text + ", більше Passiv"}).json()
    assert parsed["topics"] == [topic]
    assert parsed["allowed_topics"] == EXPECTED_TOPICS
    assert parsed["skills"] == ["passive_aux"]
    assert parsed["unrecognized_fragments"] == []
    assert parsed["unresolved"] is False


@pytest.mark.parametrize("topic", EXPECTED_TOPICS)
def test_canonical_topics_are_in_focus_allowlist(tmp_path, topic):
    _, client, _, _ = setup(tmp_path / "app.sqlite")
    parsed = client.post("/scope/parse", json={"text": topic + ", Passiv"}).json()
    assert parsed["allowed_topics"] == EXPECTED_TOPICS
    assert parsed["topics"] == [topic]
    assert parsed["skills"] == ["passive_aux"]
    assert parsed["unrecognized_fragments"] == []
    assert parsed["unresolved"] is False


@pytest.mark.parametrize("contract", [Exercise, TaskBankItem])
def test_topic_allowlist_matches_exported_schemas(contract):
    assert list(get_args(Topic)) == EXPECTED_TOPICS
    assert contract.model_json_schema()["properties"]["topics"]["items"]["enum"] == EXPECTED_TOPICS
    schema_path = Path(__file__).resolve().parents[2] / "schemas" / (contract.__name__ + ".schema.json")
    exported = json.loads(schema_path.read_text(encoding="utf-8"))
    assert exported["properties"]["topics"]["items"]["enum"] == EXPECTED_TOPICS


def test_topic_aliases_leave_unsupported_fragments_visible(tmp_path):
    _, client, _, _ = setup(tmp_path / "app.sqlite")
    parsed = client.post("/scope/parse", json={"text": "Gesundheit, B1"}).json()
    assert parsed["topics"] == ["health"]
    assert parsed["unrecognized_fragments"] == ["B1"]
    assert parsed["unresolved"] is True


@pytest.mark.parametrize("text,skill", [
    ("Genus", "noun_gender"), ("noun gender", "noun_gender"), ("рід іменника", "noun_gender"),
    ("Präpositionen", "prep_case"), ("prepositional case", "prep_case"), ("прийменники", "prep_case"),
    ("Perfekt Hilfsverb", "perfekt_aux"), ("perfect auxiliary", "perfekt_aux"), ("допоміжне дієслово в Perfekt", "perfekt_aux"),
    ("Partizip II", "partizip_ii"), ("past participle", "partizip_ii"), ("дієприкметник II", "partizip_ii"),
    ("Präteritum", "praeteritum_strong"), ("strong preterite", "praeteritum_strong"), ("неправильні форми Präteritum", "praeteritum_strong"),
    ("Präsens", "praesens_form"), ("present tense", "praesens_form"), ("теперішній час", "praesens_form"),
    ("Passiv", "passive_aux"), ("passive", "passive_aux"), ("пасив", "passive_aux"),
])
def test_explicit_skill_aliases(tmp_path, text, skill):
    _, client, _, _ = setup(tmp_path / "app.sqlite")
    parsed = client.post("/scope/parse", json={"text": text}).json()
    assert parsed["skills"] == [skill]
    assert parsed["unrecognized_fragments"] == []
    assert parsed["unresolved"] is False


@pytest.mark.parametrize("text,fragments", [
    ("Jobcenter, more Passiv", []),
    ("Jobcenter, more Konjunktiv II", ["Konjunktiv II"]),
    ("Jobcenter, Passiv, B1", ["B1"]),
    ("Jobcenterish", ["Jobcenterish"]),
    ("noun_gendered", ["noun_gendered"]),
    ("PASSİV", ["PASSİV"]),
])
def test_partial_parse_returns_every_unknown_fragment(tmp_path, text, fragments):
    app, client, _, _ = setup(tmp_path / "app.sqlite")
    parsed = client.post("/scope/parse", json={"text": text}).json()
    assert parsed["unrecognized_fragments"] == fragments
    assert parsed["unresolved"] is bool(fragments)
    if "Jobcenter," in text:
        assert parsed["topics"] == ["work"]
    if "Passiv" in text:
        assert parsed["skills"] == ["passive_aux"]
    assert not app.store().events()
