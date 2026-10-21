"""Known focus fragments do not conceal unsupported parts of a request."""

import pytest

from tests.e2e.support import setup

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("text,topic", [
    ("Ämter und Behörden", "authorities"), ("Bürgeramt", "authorities"),
    ("органи влади", "authorities"), ("державні установи", "authorities"),
    ("Gesundheit", "health"), ("health", "health"), ("лікарня", "health"),
    ("здоров’я", "health"), ("здоров'я", "health"), ("здоровʼя", "health"),
])
def test_new_topic_aliases_preserve_skill_focus(tmp_path, text, topic):
    _, client, _, _ = setup(tmp_path / "app.sqlite")
    parsed = client.post("/scope/parse", json={"text": text + ", більше Passiv"}).json()
    assert parsed["topics"] == [topic]
    assert {"authorities", "health"} <= set(parsed["allowed_topics"])
    assert parsed["skills"] == ["passive_aux"]
    assert parsed["unrecognized_fragments"] == []
    assert parsed["unresolved"] is False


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
