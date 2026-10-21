"""Amended certainty, snapshots, calibrated config and bank lifecycle integration."""

import json

import pytest
from fastapi.testclient import TestClient

from delearn.api.http import create_app
from delearn.api.models import BankBundle, BankEntry, Material, PredictorConfig
from delearn.api.service import Application
from delearn.diagnosis import approved_rules
from delearn.diagnosis.resources import FrozenLexicon, SlotLicense
from delearn.domain.boundaries import template_hash
from delearn.domain.contracts import (
    Constraint,
    Exercise,
    Morph,
    TaskBankItem,
    ValidationStage,
)
from delearn.learning.predictor import FrozenHLR, UnitEncoding
from delearn.repro import digest
from tests.diagnosis_cases import SOURCE, all_tasks
from tests.e2e.support import SECRET, Clock, ack, bundle, session, setup, submit
from tests.unit.test_diagnosis_contracts import (
    custom_same_skill,
    malformed_rule,
    reseal,
)

pytestmark = pytest.mark.e2e


def custom_app(tmp_path, key, lexicon, rulebook=None):
    fixture, _, _ = bundle()
    base = next(
        e
        for e in fixture.entries
        if e.item.target_skill == key.tested_constraints[0].skill
    )
    public = Exercise.model_validate(
        {
            **base.exercise.model_dump(),
            "exercise_id": key.exercise_id,
            "format": "type_form",
            "choices": [],
            "sentence_with_marker": key.masked_sentence(),
            "target_lemma": key.target_units[0].lemma,
        }
    )
    th = template_hash(public)
    item = TaskBankItem.model_validate(
        {
            **base.item.model_dump(),
            "item_id": key.exercise_id,
            "answer_key": key,
            "exercise_template_sha256": th,
            "validation": [
                ValidationStage.model_validate(
                    {
                        **v.model_dump(),
                        "contract_sha256": key.contract_sha256,
                        "resource_manifest_sha256": lexicon.manifest_sha256,
                        "exercise_template_sha256": th,
                    }
                )
                for v in base.item.validation
            ],
        }
    )
    scope = sorted({l for c in key.tested_constraints for l in c.lookup_lemma_ids})
    material = Material(
        cells=lexicon.cells(scope),
        manifest_sha256=lexicon.manifest_sha256,
        licenses=[lexicon.license(c) for c in key.tested_constraints],
        enumeration=lexicon._enumeration,
        rules=rulebook or approved_rules(lexicon),
    )
    # One shared government license may serve more than one assessed constraint.
    material = material.model_copy(
        update={"licenses": list({l.license_id: l for l in material.licenses}.values())}
    )
    predictor = FrozenHLR(
        ("bias", "unit_success", "unit_failure"),
        (0.0, 1.0, -0.5),
        [UnitEncoding(unit=key.target_units[0])],
        model_sha256=digest("authored"),
    )
    clock = Clock()
    app = Application(tmp_path / "app.sqlite", predictor, clock=clock)
    app.import_bank(
        BankBundle(entries=[BankEntry(item=item, exercise=public, material=material)])
    )
    return (
        app,
        TestClient(
            create_app(app, SECRET), headers={"Authorization": "Bearer " + SECRET}
        ),
        clock,
    )


def test_ambiguous_article_answer_is_neutral_but_ack_teaches_key(tmp_path):
    key, lexicon, *_ = all_tasks()["prep_case"][6]
    c = key.tested_constraints[0]
    case = Constraint.model_validate(
        {
            **c.model_dump(),
            "hard_context_morph": Morph(pos="DET", number="Sing").model_dump(),
        }
    )
    gender = Constraint.model_validate(
        {
            **case.model_dump(),
            "constraint_id": "gender",
            "kind": "noun_gender",
            "skill": "noun_gender",
            "assessed_feature_names": ["gender"],
            "government_rule_id": None,
        }
    )
    licenses = [
        SlotLicense(
            license_id=x.government_rule_id or x.constraint_id,
            target_lemma_id=x.target_lemma_id,
            construction=x.construction,
            lookup_lemma_ids=x.lookup_lemma_ids,
            expected_morph=x.expected_morph,
            context_sha256=digest(key.masked_sentence()),
            sources=[SOURCE],
        )
        for x in (case, gender)
    ]
    resource = FrozenLexicon(
        lexicon.cells(c.lookup_lemma_ids),
        lexicon.manifest_sha256,
        licenses=licenses,
        enumeration=lexicon._enumeration,
    )
    key = reseal(key, tested_constraints=[case.model_dump(), gender.model_dump()])
    app, client, clock = custom_app(tmp_path, key, resource)
    sid = session(client)
    exercise = client.get(f"/sessions/{sid}/next").json()
    result, _ = submit(client, clock, exercise, raw="der")
    assert result.status_code == 200, result.text
    result = result.json()
    assert result["verdict"] == "incorrect"
    assert result['feature_diagnosis']['outcome'] == 'ambiguous'
    assert {p['namespace'] for p in result['projections']} == {'unit', 'lemma'}
    assert result["features"] == [
        {"feature": "відмінок", "expected": "давальний", "status": "unknown"},
        {"feature": "рід", "expected": "чоловічий", "status": "unknown"},
    ]
    assert result["unit_scoreable"] and not result["skill_scoreable"]
    assert ack(client, clock, result).status_code == 200
    state = app.store().model_state()
    assert state.units[0].introduced and state.units[0].weighted_failures == 1
    assert app.store().verify_replay()["equal"]


def test_certain_skill_without_certain_primitive_reaches_learning_reducer(tmp_path):
    key, lexicon = custom_same_skill(
        [
            {"person": 2, "number": "Sing", "tense": "Pres"},
            {"person": 3, "number": "Plur", "tense": "Pres"},
        ]
    )
    app, client, clock = custom_app(tmp_path, key, lexicon)
    sid = session(client)
    exercise = client.get(f"/sessions/{sid}/next").json()
    response, _ = submit(client, clock, exercise, raw="testform")
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["verdict"] == "incorrect" and result["certain_features"] == []
    assert {p["namespace"] for p in result["projections"]} == {"unit", "skill", "lemma"}
    support = next(
        p["support"] for p in result["projections"] if p["namespace"] == "skill"
    )
    assert support and support[0]["assessed_atom_name"] == "skill_incompatibility"
    assert ack(client, clock, result).status_code == 200
    assert app.store().verify_replay()["equal"]


def test_saved_rule_target_mapping_is_not_inferred_observed_morphology(tmp_path):
    from delearn.diagnosis.rules import RuleBook

    key, lexicon, rule = malformed_rule("partizip_ii")
    rule = rule.model_copy(
        update={"approved_expected_history_targets": ["verb_form:Part"]}
    )
    app, client, clock = custom_app(tmp_path, key, lexicon, RuleBook(rules=[rule]))
    sid = session(client)
    exercise = client.get(f"/sessions/{sid}/next").json()
    result, _ = submit(client, clock, exercise, raw=rule.malformed_surface)
    assert result.status_code == 200, result.text
    result = result.json()
    fact = next(f for f in result["facts"] if f["fact_id"].startswith("rule-"))
    assert fact["rule_id"] == rule.rule_id and fact["rule_sha256"] == rule.sha256
    assert (
        rule.malformed_surface in fact["statement"]
        and rule.source_surface in fact["statement"]
    )
    assert fact["statement"] in result["explanation"]
    assert {
        p["target"] for p in result["projections"] if p["namespace"] == "morph"
    } == {"verb_form:Part"}
    assert app.store().verify_replay()["equal"]


def test_two_open_presentations_reverse_submission_freezes_same_time_prefix(tmp_path):
    app, client, clock, _ = setup(tmp_path / "app.sqlite")
    first = session(client, "partizip_ii")
    second = session(client, "noun_gender")
    a = client.get(f"/sessions/{first}/next").json()
    b = client.get(f"/sessions/{second}/next").json()
    with app.store().connection() as db:
        snapshots = list(
            db.execute(
                "SELECT snapshot FROM app_presentations ORDER BY presentation_id"
            )
        )
    rb, _ = submit(client, clock, b, raw="der", key="second")
    ra, _ = submit(client, clock, a, raw="gemacht", key="first")
    assert rb.status_code == ra.status_code == 200
    assert ack(client, clock, ra.json()).status_code == 200
    assert ack(client, clock, rb.json()).status_code == 200
    with app.store().connection() as db:
        assert (
            list(
                db.execute(
                    "SELECT snapshot FROM app_presentations ORDER BY presentation_id"
                )
            )
            == snapshots
        )
        assert all(
            json.loads(r[0])["prediction_last_event_sequence"] == 0 for r in snapshots
        )
    assert app.store().verify_replay()["equal"]


def test_same_millisecond_subsequent_presentation_uses_committed_sequence(tmp_path):
    from delearn.api.models import AnswerInput

    app, client, clock, _ = setup(tmp_path / "app.sqlite")
    sid = session(client, "partizip_ii")
    exercise = client.get(f"/sessions/{sid}/next").json()
    result = app.submit(
        AnswerInput(
            presentation_id=exercise["presentation_id"],
            exercise_id=exercise["exercise_id"],
            exercise_revision=1,
            kind="text",
            raw_text="gemacht",
            submitted_at_ms=clock(),
            elapsed_ms=0,
        ),
        "same-time",
    )
    other = session(client, "noun_gender")
    next_public = client.get(f"/sessions/{other}/next").json()
    with app.store().connection() as db:
        saved = json.loads(
            db.execute(
                "SELECT snapshot FROM app_presentations WHERE presentation_id=?",
                (next_public["presentation_id"],),
            ).fetchone()[0]
        )
    assert (
        saved["prediction_last_event_sequence"] == 1
        and saved["prediction_at_ms"] == clock()
    )
    assert result["state_revision"] == 1
    assert app.store().verify_replay()["equal"]


def test_predictor_engineering_default_is_configurable_and_finite():
    assert (
        PredictorConfig(model_sha256="0" * 64, encodings=[]).calibration.parameter
        == 2.5030548448775112
    )
    assert (
        PredictorConfig(
            model_sha256="0" * 64,
            encodings=[],
            calibration={"kind": "identity", "parameter": 1},
        ).calibration.kind
        == "identity"
    )
    with pytest.raises(ValueError):
        PredictorConfig(
            model_sha256="0" * 64,
            encodings=[],
            calibration={"kind": "logit_temperature", "parameter": float("nan")},
        )
