"""Open presentations share the session's half-open lifetime."""

import pytest
from fastapi.testclient import TestClient

from delearn.api.http import create_app
from delearn.api.service import Application
from tests.e2e.support import SECRET, session, setup

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("offset_ms", [-1, 0, 1])
@pytest.mark.parametrize("poll_first", [False, True])
def test_resumed_open_presentation_submission_at_session_boundary(tmp_path, offset_ms, poll_first):
    app, client, clock, _ = setup(tmp_path / "app.sqlite")
    sid = session(client, "partizip_ii")
    exercise = client.get(f"/sessions/{sid}/next").json()
    horizon = client.get(f"/sessions/{sid}").json()["horizon_at_ms"]
    restarted = Application(app.path, app.predictor, clock=clock)
    client = TestClient(create_app(restarted, SECRET), headers={"Authorization": "Bearer " + SECRET})
    clock.now = horizon + offset_ms
    if poll_first:
        next_response = client.get(f"/sessions/{sid}/next")
        assert next_response.status_code == (200 if offset_ms < 0 else 204)
        if offset_ms < 0:
            assert next_response.json()["presentation_id"] == exercise["presentation_id"]
    status = client.get(f"/sessions/{sid}").json()
    assert status["status"] == ("active" if offset_ms < 0 else "expired")
    response = client.post("/answers", headers={"Idempotency-Key": "boundary-answer"}, json={
        "presentation_id": exercise["presentation_id"],
        "exercise_id": exercise["exercise_id"], "exercise_revision": exercise["revision"],
        "kind": "text", "raw_text": "gemacht", "choice_id": None,
        "submitted_at_ms": clock.now, "elapsed_ms": 0, "interruption_ms": 0,
    })
    assert response.status_code == (200 if offset_ms < 0 else 409), response.text
    with app.store().connection() as db:
        assert db.execute("SELECT count(*) FROM presentations").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM answers").fetchone()[0] == int(offset_ms < 0)
    assert len(app.store().events()) == int(offset_ms < 0)
    if offset_ms >= 0:
        assert client.get(f"/sessions/{sid}/next").status_code == 204
