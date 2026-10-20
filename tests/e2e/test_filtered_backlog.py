"""Filtered sessions reserve only reviews that match the requested material."""

import json

import pytest
from fastapi.testclient import TestClient

from delearn.api.http import create_app
from delearn.api.service import Application
from delearn.knowledge.pfa import DAY_MS
from tests.e2e.support import SECRET, Clock, ack, bundle, session, submit

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("filter_name", ["skills", "topics"])
def test_filtered_backlog_matches_explicit_units(tmp_path, filter_name):
    bank, predictor, surfaces = bundle()
    if filter_name == "topics":
        bank = bank.model_copy(update={"entries": [
            entry.model_copy(update={"item": entry.item.model_copy(update={"topics": ["travel"]})})
            if entry.item.target_skill == "passive_aux" else entry for entry in bank.entries
        ]})
    clock = Clock()
    app = Application(tmp_path / "app.sqlite", predictor, clock=clock)
    app.import_bank(bank)
    client = TestClient(create_app(app, SECRET), headers={"Authorization": "Bearer " + SECRET})
    for n, skill in enumerate(s for s in surfaces if s != "passive_aux"):
        sid = session(client, skill)
        exercise = client.get(f"/sessions/{sid}/next").json()
        result, _ = submit(client, clock, exercise, raw=surfaces[skill][0], key=f"learn-{n}")
        assert result.status_code == 200
        assert ack(client, clock, result.json()).status_code == 200
    clock.advance(2 * DAY_MS)
    with app.store().connection() as db:
        entries = app.inventory(db)
        target = next(i for i, _, _ in entries if i.target_skill == "passive_aux")
        unit = target.answer_key.target_units[0].unit_id
    scope = {"budget_seconds": 300, "format": "type_form", filter_name: ["passive_aux" if filter_name == "skills" else "travel"]}
    states = []
    for request in (scope, {**scope, "unit_ids": [unit]}):
        created = client.post("/sessions", json=request)
        assert created.status_code == 201, created.text
        sid = created.json()["id"]
        response = client.get(f"/sessions/{sid}/next")
        assert response.status_code == 200, response.text
        assert response.json()["exercise_id"] == target.item_id
        with app.store().connection() as db:
            states.append(json.loads(db.execute("SELECT body FROM app_sessions WHERE session_id=?", (sid,)).fetchone()[0]))
    assert states[0]["initial_reservations"] == states[1]["initial_reservations"] == {}
    assert states[0]["initial_backlog_seconds"] == states[1]["initial_backlog_seconds"] == 0
    assert states[0]["new_cap_seconds"] == states[1]["new_cap_seconds"] == 90
