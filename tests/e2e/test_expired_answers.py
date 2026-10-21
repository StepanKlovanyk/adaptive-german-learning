"""Answer commits use the durable effective clock across wall-clock rollback."""

import pytest
from fastapi.testclient import TestClient

from delearn.api.http import create_app
from delearn.api.service import Application
from tests.e2e.support import SECRET, session, setup, submit

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("poll_first", [False, True])
def test_expired_answer_after_clock_rollback_preserves_knowledge(tmp_path, poll_first):
    app, client, clock, surfaces = setup(tmp_path / "app.sqlite")
    old_id = session(client, "passive_aux")
    old_item = client.get(f"/sessions/{old_id}/next").json()
    horizon = client.get(f"/sessions/{old_id}").json()["horizon_at_ms"]
    clock.now = horizon + 1000
    other_id = session(client, "noun_gender")
    other_item = client.get(f"/sessions/{other_id}/next").json()
    response, _ = submit(client, clock, other_item, raw=surfaces["noun_gender"][0])
    assert response.status_code == 200
    store = app.store()
    with store.connection() as db:
        before = store.learning_checkpoint(db)
    events = store.events()
    assert before.effective_at_ms == horizon + 2000
    assert before.model.state_revision == 1
    assert sum(u.weighted_successes for u in before.model.units) == 1

    # Both browser and server wall clocks move back four seconds.
    clock.now = horizon - 2000
    if poll_first:
        assert client.get(f"/sessions/{old_id}").json()["status"] == "expired"
    body = {
        "presentation_id": old_item["presentation_id"],
        "exercise_id": old_item["exercise_id"],
        "exercise_revision": old_item["revision"],
        "kind": "text",
        "raw_text": surfaces["passive_aux"][0],
        "submitted_at_ms": clock.now,
        "elapsed_ms": 1000,
    }
    for active_client, active_app in [(client, app), (None, None)]:
        if active_client is None:
            client.close()
            active_app = Application(app.path, app.predictor, clock=clock)
            active_client = TestClient(
                create_app(active_app, SECRET),
                headers={"Authorization": "Bearer " + SECRET},
            )
        with active_client:
            rejected = active_client.post(
                "/answers", json=body, headers={"Idempotency-Key": "expired-answer"}
            )
            assert rejected.status_code == 409
            assert rejected.json()["code"] == "stale_presentation"
            active_store = active_app.store()
            assert active_store.events() == events
            with active_store.connection() as db:
                assert active_store.learning_checkpoint(db) == before
                for table in ("answers", "diagnoses", "app_results"):
                    assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 1
                assert db.execute(
                    "SELECT 1 FROM app_requests WHERE request_key='expired-answer'"
                ).fetchone() is None
            assert active_client.get(f"/sessions/{old_id}").json()["status"] == "expired"
            assert active_store.verify_replay()["equal"]
