"""Authored integration bank; stage passes are fixture declarations, not a live cascade."""

from pathlib import Path

from fastapi.testclient import TestClient

from delearn.api.http import create_app
from delearn.api.models import BankBundle, BankEntry, Material
from delearn.api.service import Application
from delearn.diagnosis import approved_rules
from delearn.diagnosis.distractors import attach_choices, build_choices
from delearn.domain.boundaries import template_hash
from delearn.domain.contracts import Exercise, TaskBankItem, ValidationStage
from delearn.learning.predictor import FrozenHLR, UnitEncoding
from delearn.repro import digest
from delearn.translation.build import build_bundle
from tests.diagnosis_cases import all_tasks

SECRET = "authored-test-secret-not-a-credential"


class Clock:
    def __init__(self, now=1_000_000):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, ms=1000):
        self.now += ms
        return self.now


def bundle():
    entries = []
    encodings = {}
    surfaces = {}
    for skill, tasks in all_tasks().items():
        key, lexicon, good, bad = tasks[0]
        rulebook = approved_rules(lexicon)
        choices = build_choices(key, lexicon, rules=rulebook)
        key = attach_choices(key, choices)
        instruction = {
            "noun_gender": "fill_gender",
            "prep_case": "fill_case",
            "perfekt_aux": "fill_perfekt_aux",
            "partizip_ii": "fill_participle",
            "praeteritum_strong": "fill_preterite",
            "praesens_form": "fill_present",
            "passive_aux": "fill_process_passive_aux",
        }[skill]
        exercise = Exercise(
            exercise_id=key.exercise_id,
            revision=1,
            presentation_id="template",
            format=choices.format,
            sentence_with_marker=key.masked_sentence(),
            instruction_code=instruction,
            target_lemma=key.target_units[0].lemma,
            choices=choices.choices,
            topics=["general"],
            attribution=["Authored software fixture"],
            estimated_seconds=60,
            expires_at_ms=None,
        )
        th = template_hash(exercise)
        stages = [
            ValidationStage(
                stage=name,
                revision="authored-fixture-not-live-validation",
                result="pass",
                reason_codes=[],
                elapsed_ms=0,
                llm_call_id=None,
                evidence_artifact_sha256=None,
                item_revision=1,
                contract_sha256=key.contract_sha256,
                resource_manifest_sha256=lexicon.manifest_sha256,
                exercise_template_sha256=th,
            )
            for name in ("contract", "analyzer", "languagetool", "judge")
        ]
        item = TaskBankItem(
            item_id=key.exercise_id,
            revision=1,
            exercise_template_sha256=th,
            answer_key=key,
            source_kind="curated_fixture",
            sources=[],
            status="ready",
            validation=stages,
            target_skill=skill,
            topics=["general"],
            source_sentence_cluster_id=key.exercise_id,
            generator_call_id=None,
            judge_model_identity="authored-fixture",
            created_at_ms=0,
            updated_at_ms=0,
            quarantine_reason=None,
        )
        c = key.tested_constraints[0]
        material = Material(
            cells=lexicon.cells(c.lookup_lemma_ids),
            manifest_sha256=lexicon.manifest_sha256,
            licenses=[lexicon.license(c)],
            enumeration=lexicon._enumeration,
            rules=rulebook,
            certificates=choices.certificates,
        )
        entries.append(BankEntry(item=item, exercise=exercise, material=material))
        unit = key.target_units[0]
        encodings[unit.unit_id] = UnitEncoding(unit=unit)
        surfaces[skill] = good, bad
    predictor = FrozenHLR(
        ("bias", "unit_success", "unit_failure", "lemma_success", "lemma_failure"),
        (-1.0, 1.3, -0.25, 0.15, -0.1),
        list(encodings.values()),
        model_sha256=digest("authored-control-coefficients"),
    )
    return BankBundle(entries=entries), predictor, surfaces


TRANSLATION_SENSES = ("Bildschirm#screen", "Computer#computer", "lüften#ventilate")


def bundle_with_translation():
    """The grammar fixtures plus the translation tasks of three senses; no unit of either kind has history."""
    grammar, _, surfaces = bundle()
    tasks, _, _ = build_bundle()
    chosen = [e for e in tasks.entries if e.material.translation.sense_id in TRANSLATION_SENSES]
    assert len(chosen) == 6
    bank = BankBundle(entries=[*grammar.entries, *chosen])
    encodings = {e.item.answer_key.target_units[0].unit_id: UnitEncoding(unit=e.item.answer_key.target_units[0]) for e in bank.entries}
    predictor = FrozenHLR(
        ("bias", "unit_success", "unit_failure", "lemma_success", "lemma_failure"),
        (-1.0, 1.3, -0.25, 0.15, -0.1),
        list(encodings.values()),
        model_sha256=digest("authored-control-coefficients"),
    )
    return bank, predictor, surfaces


def setup(path: Path, clock=None):
    bank, predictor, surfaces = bundle()
    clock = clock or Clock()
    application = Application(path, predictor, clock=clock)
    application.import_bank(bank)
    client = TestClient(create_app(application, SECRET))
    client.headers["Authorization"] = "Bearer " + SECRET
    return application, client, clock, surfaces


def session(client, skill=None, format="type_form", budget=600):
    response = client.post(
        "/sessions",
        json={
            "budget_seconds": budget,
            "skills": [skill] if skill else [],
            "format": format,
        },
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def submit(client, clock, exercise, *, raw=None, choice=None, kind=None, key="request"):
    now = clock.advance()
    body = {
        "presentation_id": exercise["presentation_id"],
        "exercise_id": exercise["exercise_id"],
        "exercise_revision": exercise["revision"],
        "kind": kind or ("choice" if choice else "text"),
        "raw_text": raw,
        "choice_id": choice,
        "submitted_at_ms": now,
        "elapsed_ms": 1000,
    }
    return client.post("/answers", json=body, headers={"Idempotency-Key": key}), body


def ack(client, clock, result):
    return client.post(
        "/feedback/" + result["answer_id"] + "/ack",
        json={"received_at_ms": clock.advance(), "elapsed_ms": 2000},
    )


STACKED_LEMMAS = ("Bildschirm", "suchen", "vorbereiten", "warten")


def bundle_stacked():
    """The packaged lexical tasks of three lemmas, two-slot ones included, for a stacked setup (credit policy v2)."""
    from importlib.resources import files

    packaged = BankBundle.model_validate_json(files("delearn").joinpath("data/lexical-bank.json").read_text(encoding="utf-8"))
    bank = BankBundle(entries=[e for e in packaged.entries if e.item.answer_key.target_units[0].lemma in STACKED_LEMMAS])
    units = {}
    for entry in bank.entries:
        for unit in [entry.item.answer_key.target_units[0], *(s.unit for s in (entry.composite.task.slots if entry.composite else ()))]:
            units[unit.unit_id] = UnitEncoding(unit=unit)
    predictor = FrozenHLR(
        ("bias", "unit_success", "unit_failure", "lemma_success", "lemma_failure"),
        (-1.0, 1.3, -0.25, 0.15, -0.1),
        list(units.values()),
        model_sha256=digest("authored-control-coefficients"),
    )
    return bank, predictor


def stacked_setup(path: Path, clock=None):
    bank, predictor = bundle_stacked()
    clock = clock or Clock()
    application = Application(path, predictor, clock=clock, policy="learning_state_v2")
    application.import_bank(bank)
    client = TestClient(create_app(application, SECRET))
    client.headers["Authorization"] = "Bearer " + SECRET
    return application, client, clock, bank
