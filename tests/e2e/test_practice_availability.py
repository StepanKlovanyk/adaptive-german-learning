"""A stopped follow-up exposes the actual gate and a model review time."""

import json
import math

import pytest
from fastapi.testclient import TestClient

from delearn.api.http import create_app
from delearn.api.service import Application
from delearn.learning.predictor import FrozenHLR
from delearn.repro import digest
from tests.e2e.support import SECRET, Clock, ack, bundle, session, submit

pytestmark = pytest.mark.e2e


def recent_learner(path):
    bank, original, _ = bundle()
    # A declared control fit makes extra early practice have negative gain;
    # the real scheduler, forecast and due-time calculation remain in use.
    predictor = FrozenHLR(("bias", "unit_success", "unit_failure"), (0., -1., -1.),
        list(original.encodings.values()), model_sha256=digest("early-practice-control"))
    clock = Clock()
    app = Application(path, predictor, clock=clock)
    app.import_bank(bank)
    client = TestClient(create_app(app, SECRET), headers={"Authorization": "Bearer " + SECRET})
    sid = session(client, "partizip_ii")
    exercise = client.get(f"/sessions/{sid}/next").json()
    result, _ = submit(client, clock, exercise, raw="gemacht")
    assert result.status_code == 200
    assert ack(client, clock, result.json()).status_code == 200
    return app, client, clock, exercise


def test_followup_summary_records_gain_gate_and_next_model_review(tmp_path):
    app, client, clock, exercise = recent_learner(tmp_path / "app.sqlite")
    sid = session(client, "partizip_ii")
    before = app.store().events()
    assert client.get(f"/sessions/{sid}/next").status_code == 204
    summary = client.get(f"/sessions/{sid}/summary").json()
    assert summary["items_done"] == 0 and summary["reason"] == "no_eligible_item"
    assert summary["availability"]["constraints"] == ["gain_threshold"]
    assert summary["availability"]["new_material_blocked_count"] == 0
    unit = app.store().reducer.keys[(exercise["exercise_id"], exercise["revision"])].target_units[0].unit_id
    with app.store().connection() as db:
        state = app.store().learning_checkpoint(db).model
    expected = math.ceil(app.predictor.due_at_ms(state, unit))
    assert summary["availability"]["next_review_at_ms"] == expected > clock.now
    clock.advance(1000)
    assert client.get(f"/sessions/{sid}/summary").json() == summary
    assert app.store().events() == before


@pytest.mark.parametrize("stop", ["cap", "gain", "mixed"])
def test_stop_preserves_all_constraints_and_blocked_new_count(tmp_path, stop):
    app, client, clock, _ = recent_learner(tmp_path / "app.sqlite")
    skill = "noun_gender" if stop == "cap" else "partizip_ii" if stop == "gain" else None
    sid = session(client, skill, budget=600 if stop == "gain" else 120)
    before = app.store().events()
    assert client.get(f"/sessions/{sid}/next").status_code == 204
    summary = client.get(f"/sessions/{sid}/summary").json()
    expected = {"cap": ["new_dose_cap"], "gain": ["gain_threshold"],
                "mixed": ["gain_threshold", "new_dose_cap"]}[stop]
    assert summary["availability"]["constraints"] == expected
    assert summary["availability"]["new_material_blocked_count"] == {"cap": 1, "gain": 0, "mixed": 6}[stop]
    with app.store().connection() as db:
        saved = db.execute("SELECT body FROM records WHERE family='AppSessionAvailability' AND record_id=?", (sid,)).fetchone()
    assert json.loads(saved[0]) == summary["availability"]
    app = Application(app.path, app.predictor, clock=clock)
    with TestClient(create_app(app, SECRET), headers={"Authorization": "Bearer " + SECRET}) as restarted:
        assert restarted.get(f"/sessions/{sid}/next").status_code == 204
        assert restarted.get(f"/sessions/{sid}/summary").json() == summary
    assert app.store().events() == before
