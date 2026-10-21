"""Filtered sessions reserve only reviews that match the requested material."""

import json

import pytest
from fastapi.testclient import TestClient

from delearn.api.http import create_app
from delearn.api.service import Application
from delearn.knowledge.pfa import DAY_MS
from delearn.learning.policy import Session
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


def saved_session(app, sid):
    with app.store().connection() as db:
        return Session.model_validate_json(db.execute(
            "SELECT body FROM app_sessions WHERE session_id=?", (sid,),
        ).fetchone()[0])


@pytest.mark.parametrize("filter_name", ["skills", "topics", "intersection"])
def test_single_unrequested_due_review_preserves_noun_introduction(tmp_path, filter_name):
    bank, predictor, _ = bundle()
    bank = bank.model_copy(update={"entries": [
        entry.model_copy(update={"item": entry.item.model_copy(update={"topics": ["travel"]})})
        if entry.item.target_skill == "noun_gender" else entry for entry in bank.entries
    ]})
    clock = Clock()
    app = Application(tmp_path / "app.sqlite", predictor, clock=clock)
    app.import_bank(bank)
    client = TestClient(create_app(app, SECRET), headers={"Authorization": "Bearer " + SECRET})
    learned = session(client, "partizip_ii")
    exercise = client.get(f"/sessions/{learned}/next").json()
    answer, _ = submit(client, clock, exercise, raw="gemacht")
    assert answer.status_code == 200
    assert ack(client, clock, answer.json()).status_code == 200
    clock.advance(DAY_MS)
    noun = next(e.item for e in bank.entries if e.item.target_skill == "noun_gender")
    unit = noun.answer_key.target_units[0].unit_id
    filters = {"skills": ["noun_gender"]} if filter_name == "skills" else {"topics": ["travel"]}
    if filter_name == "intersection":
        filters["skills"] = ["noun_gender"]
    for scope in (filters, {**filters, "unit_ids": [unit]}):
        response = client.post("/sessions", json={"budget_seconds": 220, "format": "type_form", **scope})
        assert response.status_code == 201
        sid = response.json()["id"]
        state = saved_session(app, sid)
        assert state.initial_backlog_seconds == 0 and state.initial_reservations == {}
        assert state.new_cap_seconds == 66 and state.remaining_seconds == 220
        exercise = client.get(f"/sessions/{sid}/next")
        assert exercise.status_code == 200, exercise.text
        assert exercise.json()["exercise_id"] == noun.item_id
        assert saved_session(app, sid).new_cap_seconds == 66

    response = client.post("/sessions", json={
        "budget_seconds": 220, "format": "type_form", "skills": ["partizip_ii"],
    })
    sid = response.json()["id"]
    state = saved_session(app, sid)
    assert state.initial_backlog_seconds == 35
    assert state.new_cap_seconds == 55.5
    assert client.get(f"/sessions/{sid}/next").json()["kind"] == "Повторення"


@pytest.mark.parametrize("initial_bank", ["empty", "unrelated"])
def test_missing_filtered_material_keeps_catalog_scope_for_later_arrival(tmp_path, initial_bank):
    bank, predictor, _ = bundle()
    clock = Clock()
    app = Application(tmp_path / "app.sqlite", predictor, clock=clock)
    if initial_bank == "unrelated":
        app.import_bank(bank.model_copy(update={"entries": [
            e for e in bank.entries if e.item.target_skill != "noun_gender"
        ]}))
    client = TestClient(create_app(app, SECRET), headers={"Authorization": "Bearer " + SECRET})
    response = client.post("/sessions", json={
        "budget_seconds": 220, "format": "type_form", "skills": ["noun_gender"],
    })
    assert response.status_code == 201
    sid = response.json()["id"]
    before = saved_session(app, sid)
    assert set(before.scope_unit_ids) == set(predictor.encodings)
    assert before.initial_reservations == {} and before.new_cap_seconds == 220
    assert client.get(f"/sessions/{sid}/next").status_code == 202
    app.import_bank(bank)
    exercise = client.get(f"/sessions/{sid}/next")
    assert exercise.status_code == 200, exercise.text
    assert exercise.json()["skill"]["id"] == "noun_gender"
    assert saved_session(app, sid).new_cap_seconds == before.new_cap_seconds
