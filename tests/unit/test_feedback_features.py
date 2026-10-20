"""Feedback never confuses absence of a certified error with agreement."""

import pytest

from delearn.api.facts import feedback_features
from delearn.diagnosis.engine import diagnose, diagnose_text
from delearn.diagnosis.rules import RuleBook
from tests.diagnosis_cases import all_tasks
from tests.unit.test_diagnosis_contracts import (
    answer_for,
    custom_same_skill,
    malformed_rule,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("fahre", ["ok", "ok", "ok", "ok"]),
        ("fuhr", ["ok", "unknown", "error", "ok"]),
        ("fährst", ["ok", "error", "ok", "ok"]),
        ("???", ["unknown"] * 4),
    ],
)
def test_feature_statuses_from_real_dictionary_diagnosis(raw, expected):
    key, lexicon, *_ = all_tasks()["praesens_form"][0]
    result = diagnose_text(key, raw, lexicon)
    features = feedback_features(key, result)
    assert [f["status"] for f in features] == expected
    assert [f["feature"] for f in features] == [
        "число", "особа", "час", "форма дієслова"
    ]
    assert [f["expected"] for f in features] == [
        "однина", "1-ша особа", "Präsens", "особова форма"
    ]


@pytest.mark.parametrize("kind", ["dont_know", "invalid_item"])
def test_no_recall_and_invalid_item_do_not_blame_features(kind):
    key, lexicon, *_ = all_tasks()["praesens_form"][0]
    answer = answer_for(key, kind="dont_know" if kind == "dont_know" else "text")
    if kind == "invalid_item":
        answer = answer.model_copy(update={"exercise_revision": key.revision + 1})
    result = diagnose(key, answer, lexicon)
    if kind == "dont_know":
        assert result.evidence_kind == "explicit_dont_know"
    else:
        assert result.outcome == "invalid_item"
    assert [f["status"] for f in feedback_features(key, result)] == ["unknown"] * 4


@pytest.mark.parametrize(
    "analyses,expected",
    [
        ([{"person": 2, "number": "Sing"}, {"person": 3, "number": "Plur"}],
         ["unknown", "unknown"]),
        ([{"person": 2, "number": "Sing"}, {"person": 1, "number": "Plur"}],
         ["unknown", "error"]),
        ([{"person": 2, "number": "Sing"}, {"person": 1, "number": "Sing"}],
         ["ok", "error"]),
        ([{"person": 2, "number": None}], ["unknown", "error"]),
    ],
)
def test_all_observed_readings_must_positively_agree(analyses, expected):
    key, lexicon = custom_same_skill([{**a, "tense": "Pres"} for a in analyses])
    result = diagnose_text(key, "testform", lexicon)
    assert result.outcome == "incorrect"
    assert [f["status"] for f in feedback_features(key, result)] == expected


def test_partial_lookup_abstains_even_with_matching_observations():
    key, lexicon = custom_same_skill(
        [{"person": 2, "number": "Sing", "tense": "Pres"}], complete=False
    )
    result = diagnose_text(key, "testform", lexicon)
    assert result.outcome == "unknown"
    assert [f["status"] for f in feedback_features(key, result)] == ["unknown"] * 2


def test_malformed_form_rule_does_not_invent_observed_features():
    key, lexicon, rule = malformed_rule()
    result = diagnose_text(key, rule.malformed_surface, lexicon, rules=RuleBook(rules=[rule]))
    assert result.outcome == "incorrect" and result.grammaticality == "invalid"
    assert not result.certain_features
    assert all(f["status"] == "unknown" for f in feedback_features(key, result))
