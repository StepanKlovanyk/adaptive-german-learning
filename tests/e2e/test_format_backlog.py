"""Review reservations include only formats the session can serve."""

import json
from importlib.resources import files

import pytest
from fastapi.testclient import TestClient

from delearn.api.http import create_app
from delearn.api.models import BankBundle
from delearn.api.service import Application
from delearn.app_setup.model import catalog
from delearn.knowledge.pfa import DAY_MS
from delearn.learning.predictor import FrozenHLR
from delearn.repro import digest
from tests.e2e.support import SECRET, Clock, ack, submit

pytestmark = pytest.mark.e2e


def test_typing_backlog_does_not_block_new_multiple_choice(tmp_path):
    bank = BankBundle.model_validate_json(files("delearn.data").joinpath("work-bank.json").read_bytes())
    predictor = FrozenHLR(
        ("bias", "unit_success", "unit_failure"), (0., 1., -.25), catalog(bank, []),
        model_sha256=digest("authored-format-control"),
    )
    clock = Clock()
    app = Application(tmp_path / "app.sqlite", predictor, clock=clock)
    app.import_bank(bank)
    client = TestClient(create_app(app, SECRET), headers={"Authorization": "Bearer " + SECRET})
    mc_units = {
        e.item.answer_key.target_units[0].unit_id
        for e in bank.entries if e.exercise.format == "multiple_choice"
    }
    learned = set()
    for entry in bank.entries:
        unit = entry.item.answer_key.target_units[0].unit_id
        if unit in mc_units or unit in learned:
            continue
        sid = client.post("/sessions", json={
            "budget_seconds": 3600, "unit_ids": [unit], "format": "type_form",
        }).json()["id"]
        exercise = client.get(f"/sessions/{sid}/next").json()
        response, _ = submit(client, clock, exercise, raw=entry.item.answer_key.canonical_answer, key=f"teach-{len(learned)}")
        assert response.status_code == 200
        assert ack(client, clock, response.json()).status_code == 200
        learned.add(unit)
        if len(learned) == 6:
            break
    assert len(learned) == 6
    clock.advance(2 * DAY_MS)
    with app.store().connection() as db:
        before = app.store().learning_checkpoint(db)
    assert all(predictor.due_at_ms(before.model, unit, .9) <= clock.now for unit in learned)

    for format_scope in ("multiple_choice", "type_form", "auto"):
        created = client.post("/sessions", json={
            "budget_seconds": 300, "topics": ["work"], "format": format_scope,
        })
        assert created.status_code == 201
        sid = created.json()["id"]
        with app.store().connection() as db:
            state = json.loads(db.execute("SELECT body FROM app_sessions WHERE session_id=?", (sid,)).fetchone()[0])
        if format_scope == "multiple_choice":
            assert state["initial_reservations"] == {}
            assert state["initial_backlog_seconds"] == 0
            assert state["new_cap_seconds"] == 90
        else:
            assert set(state["initial_reservations"]) == learned
            assert state["initial_backlog_seconds"] > 0
        response = client.get(f"/sessions/{sid}/next")
        assert response.status_code == 200, response.text
        assert response.json()["kind"] == ("Нове" if format_scope == "multiple_choice" else "Повторення")
    with app.store().connection() as db:
        after = app.store().learning_checkpoint(db)
    assert after == before
    assert all(predictor.due_at_ms(after.model, unit, .9) <= clock.now for unit in learned)
