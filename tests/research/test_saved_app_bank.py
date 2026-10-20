"""Authenticated external application bank, not an authored substitute.

Defaults to data/processed/app-bank.json; set DELEARN_APP_BANK to test another
copy. Missing private content is an explicit skip, never a smaller passing bank.
"""
import json
import os
from pathlib import Path

import pytest

from delearn.api.models import AckInput, AnswerInput, BankBundle, SessionInput
from delearn.api.service import Application
from delearn.app_setup.bank_recertify import recertify_bundle
from delearn.diagnosis.engine import POLICY_SHA256, diagnose
from delearn.domain.contracts import LearnerAnswer
from delearn.learning.predictor import FrozenHLR, UnitEncoding
from delearn.repro import ROOT, digest, sha256


LOCK = json.loads((ROOT / "configs/app-bank.lock.json").read_text(encoding="utf-8"))


def test_saved_bank_lock_uses_current_policy_and_environment():
    assert LOCK["diagnosis_policy_sha256"] == POLICY_SHA256
    assert LOCK["uv_lock_hash"] == sha256(ROOT / "uv.lock")
    assert len(LOCK["multiple_choice_item_ids"]) == LOCK["stored_formats"]["multiple_choice"] == 13


@pytest.mark.real_data
def test_saved_bank_imports_all_entries_and_serves_original_multiple_choice(tmp_path):
    configured = os.environ.get("DELEARN_APP_BANK")
    path = Path(configured) if configured else ROOT / "data/processed/app-bank.json"
    if not path.exists() and configured is None:
        pytest.skip("Private application bank not installed; see docs/bank-setup.md")
    assert sha256(path) == LOCK["output_sha256"]
    bank = BankBundle.model_validate_json(path.read_bytes())
    assert len(bank.entries) == LOCK["entries"] == 54
    mc = [e for e in bank.entries if e.exercise.format == "multiple_choice"]
    assert sorted(e.item.item_id for e in mc) == LOCK["multiple_choice_item_ids"]
    assert sum(len(e.material.certificates) for e in mc) == 26
    assert recertify_bundle(bank) == (bank, [])
    units = {e.item.answer_key.target_units[0].unit_id: e.item.answer_key.target_units[0]
             for e in bank.entries}
    # Controlled predictor isolates bank compatibility from private fitted weights.
    predictor = FrozenHLR(
        ("bias", "unit_success", "unit_failure"), (0.0, 1.0, -0.1),
        [UnitEncoding(unit=u) for u in units.values()],
        model_sha256=digest("bank-import-control-not-experiment"),
    )
    app = Application(tmp_path / "app.sqlite", predictor, clock=lambda: 1_000_000)
    assert app.import_bank(bank) == {"imported": 54}
    assert app.import_bank(bank) == {"imported": 54}
    with app.store().connection() as db:
        entries = app.inventory(db)
        assert len(entries) == 54
    candidates, _ = app.candidates(entries)
    assert sum(c.format == "multiple_choice" for c in candidates) == 13
    assert sum(c.format == "type_form" for c in candidates) == 54
    for entry in mc:
        key = entry.item.answer_key
        session = app.create_session(SessionInput(
            unit_ids=[key.target_units[0].unit_id], skills=[entry.item.target_skill],
            format="multiple_choice",
        ))
        status, public = app.next(session["id"])
        assert status == 200
        assert public["exercise_id"] == entry.item.item_id
        assert public["format"] == "multiple_choice"
        assert sorted(c["text"] for c in public["choices"]) == sorted(c.text for c in entry.exercise.choices)
        # Every original foil remains gradeable with its freshly recomputed proof.
        for choice in entry.exercise.choices:
            answer = LearnerAnswer(
                answer_id="saved-bank-check", presentation_id=entry.exercise.presentation_id,
                exercise_id=entry.item.item_id, exercise_revision=entry.item.revision,
                kind="choice", choice_id=choice.choice_id, raw_text=None,
                submitted_at_ms=0, elapsed_ms=0,
                idempotency_key="saved-bank-check", payload_sha256=digest(choice.choice_id),
            )
            result = diagnose(key, answer, entry.material.lexicon(), exercise=entry.exercise,
                              rules=entry.material.rules,
                              certificates={c.choice_id: c for c in entry.material.certificates})
            assert result.outcome == ("correct" if choice.text in key.accepted_answers else "incorrect")


@pytest.mark.real_data
@pytest.mark.parametrize('format', ['type_form', 'multiple_choice'])
def test_saved_bank_earns_skill_credit_through_application_without_key_rewrite(tmp_path, format):
    configured = os.environ.get('DELEARN_APP_BANK')
    path = Path(configured) if configured else ROOT / 'data/processed/app-bank.json'
    if not path.exists() and configured is None:
        pytest.skip('Private application bank not installed; see docs/bank-setup.md')
    original = path.read_bytes()
    assert sha256(path) == LOCK['output_sha256']
    bank = BankBundle.model_validate_json(original)
    assert bank.model_dump(mode='json') == json.loads(original)
    assert all(not c.contrasts for e in bank.entries for c in e.item.answer_key.tested_constraints)
    units = {e.item.answer_key.target_units[0].unit_id: e.item.answer_key.target_units[0]
             for e in bank.entries}
    predictor = FrozenHLR(
        ('bias', 'unit_success', 'unit_failure'), (0.0, 1.0, -0.1),
        [UnitEncoding(unit=u) for u in units.values()],
        model_sha256=digest('bank-evidence-control-not-experiment'),
    )
    now = [1_000_000]
    app = Application(tmp_path / 'app.sqlite', predictor, clock=lambda: now[0])
    assert app.import_bank(bank) == {'imported': 54}
    answered = 0
    for entry in bank.entries:
        if format == 'multiple_choice' and entry.exercise.format != format:
            continue
        key = entry.item.answer_key
        session = app.create_session(SessionInput(
            unit_ids=[key.target_units[0].unit_id], skills=[entry.item.target_skill], format=format))
        status, public = app.next(session['id'])
        assert status == 200 and public['exercise_id'] == entry.item.item_id
        choice = next((c['id'] for c in public['options'] if c['text'] in key.accepted_answers), None)
        now[0] += 1000
        result = app.submit(AnswerInput(
            presentation_id=public['presentation_id'], exercise_id=public['exercise_id'],
            exercise_revision=public['revision'], kind='text' if format == 'type_form' else 'choice',
            raw_text=key.canonical_answer if format == 'type_form' else None,
            choice_id=choice, submitted_at_ms=now[0], elapsed_ms=1000,
        ), 'correct-' + entry.item.item_id)
        assert result['verdict'] == 'correct'
        weight = 1.0 if format == 'type_form' else 1 - 1 / len(public['options'])
        assert any(p['namespace'] == 'skill' and p['target'] == entry.item.target_skill
                   and p['outcome'] == 'success' and p['weight'] == weight for p in result['projections'])
        assert next(s for s in app.store().model_state().skills
                    if s.skill == entry.item.target_skill).success_mass > 0
        assert app.store().get_item(entry.item.item_id, entry.item.revision) == entry.item
        now[0] += 1000
        app.acknowledge(result['answer_id'], AckInput(received_at_ms=now[0], elapsed_ms=2000))
        answered += 1
    assert answered == (54 if format == 'type_form' else 13)
    assert app.store().verify_replay()['equal']
    assert bank.model_dump(mode='json') == json.loads(original)
    assert path.read_bytes() == original
