"""An expired action cannot commit new feedback or exposure."""

import pytest
from fastapi.testclient import TestClient

from delearn.api.http import create_app
from delearn.api.service import Application
from tests.e2e.support import SECRET, ack, session, setup, submit

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("poll_first", [False, True])
def test_expired_ack_cancels_accounting_without_learning(tmp_path, poll_first):
    app, client, clock, _ = setup(tmp_path / "app.sqlite")
    sid = session(client, "partizip_ii")
    exercise = client.get(f"/sessions/{sid}/next").json()
    response, _ = submit(client, clock, exercise, kind="dont_know")
    assert response.status_code == 200
    before = app.store().events()
    with app.store().connection() as db:
        model = app.store().learning_checkpoint(db).model
    clock.now = client.get(f"/sessions/{sid}").json()["horizon_at_ms"] + 1
    if poll_first:
        assert client.get(f"/sessions/{sid}/next").status_code == 204
    for _ in range(2):
        rejected = ack(client, clock, response.json())
        assert rejected.status_code == 409
        assert "accepted" not in rejected.json()
    status = client.get(f"/sessions/{sid}").json()
    assert status["status"] == "expired"
    assert status["presentation_id"] is None and status["pending_feedback"] is None
    assert status["active_seconds"] == 1 and status["items_done"] == 1
    assert client.get("/progress").json()["pending_feedback_answer_ids"] == []
    assert app.store().events() == before
    with app.store().connection() as db:
        assert app.store().learning_checkpoint(db).model == model
    restarted = Application(app.path, app.predictor, clock=clock)
    resumed = TestClient(create_app(restarted, SECRET), headers={"Authorization": "Bearer " + SECRET})
    assert ack(resumed, clock, response.json()).status_code == 409
    assert resumed.get(f"/sessions/{sid}").json() == status
    assert restarted.store().verify_replay()["equal"]


def test_committed_ack_retry_remains_idempotent_after_expiry(tmp_path):
    app, client, clock, _ = setup(tmp_path / "app.sqlite")
    sid = session(client, "partizip_ii")
    exercise = client.get(f"/sessions/{sid}/next").json()
    response, _ = submit(client, clock, exercise, kind="dont_know")
    first = ack(client, clock, response.json())
    assert first.status_code == 200
    before = app.store().events()
    clock.now = client.get(f"/sessions/{sid}").json()["horizon_at_ms"] + 1
    assert client.get(f"/sessions/{sid}/next").status_code == 204
    retry = ack(client, clock, response.json())
    assert retry.status_code == 200 and retry.json() == first.json()
    assert app.store().events() == before
    assert client.get(f"/sessions/{sid}").json()["items_done"] == 1
