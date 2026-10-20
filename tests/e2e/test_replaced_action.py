"""Replacing material cancels its open action without acknowledging an old key."""

import pytest
from fastapi.testclient import TestClient

from delearn.api.http import create_app
from delearn.api.models import BankBundle
from delearn.api.service import Application
from tests.e2e.support import SECRET, ack, bundle, session, setup, submit
from tests.e2e.test_missing_content_scope import typed_revision

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("answered", [False, True])
def test_replacement_cancels_action_once_and_survives_restart(tmp_path, answered):
    app, client, clock, surfaces = setup(tmp_path / "app.sqlite")
    sid = session(client, "partizip_ii")
    exercise = client.get(f"/sessions/{sid}/next").json()
    if answered:
        response, _ = submit(client, clock, exercise, raw=surfaces["partizip_ii"][0])
        assert response.status_code == 200
        result = response.json()
    original = next(e for e in bundle()[0].entries if e.item.item_id == exercise["exercise_id"])
    replacement = BankBundle(entries=[typed_revision(original, 2)])
    before = app.store().events()
    app.import_bank(replacement)
    status = client.get(f"/sessions/{sid}").json()
    assert status["presentation_id"] is None
    assert status["pending_feedback"] is None
    assert status["active_seconds"] == (1 if answered else 0)
    assert status["items_done"] == (1 if answered else 0)
    assert client.get("/progress").json()["pending_feedback_answer_ids"] == []
    assert app.store().get_presentation(exercise["presentation_id"]).status == "invalidated"
    if answered:
        rejected = ack(client, clock, result)
        assert rejected.status_code == 409
        assert "accepted" not in rejected.json()
    else:
        rejected, _ = submit(client, clock, exercise, raw=surfaces["partizip_ii"][0])
        assert rejected.status_code == 409
    app.import_bank(replacement)
    assert client.get(f"/sessions/{sid}").json() == status
    assert app.store().events() == before
    restarted = Application(app.path, app.predictor, clock=clock)
    resumed = TestClient(create_app(restarted, SECRET), headers={"Authorization": "Bearer " + SECRET})
    next_item = resumed.get(f"/sessions/{sid}/next")
    if answered:
        # The already completed action still enforces ordinary repeat spacing.
        assert next_item.status_code == 204
    else:
        assert next_item.status_code == 200, next_item.text
        assert next_item.json()["revision"] == 2
    assert restarted.store().verify_replay()["equal"]
