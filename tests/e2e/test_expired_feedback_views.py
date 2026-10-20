"""Read projections resolve expiry without changing durable application state."""

import pytest

from tests.e2e.support import ack, session, setup, submit

pytestmark = pytest.mark.e2e


def database_snapshot(app):
    with app.store().connection() as db:
        return tuple(db.iterdump())


@pytest.mark.parametrize("answered", [False, True])
@pytest.mark.parametrize("offset_ms", [0, 1])
def test_expired_views_match_cleanup_without_writes(tmp_path, answered, offset_ms):
    app, client, clock, _ = setup(tmp_path / "app.sqlite")
    sid = session(client, "partizip_ii")
    exercise = client.get(f"/sessions/{sid}/next").json()
    result = None
    if answered:
        response, _ = submit(client, clock, exercise, kind="dont_know")
        assert response.status_code == 200
        result = response.json()
    horizon = client.get(f"/sessions/{sid}").json()["horizon_at_ms"]
    clock.now = horizon - 1
    before = database_snapshot(app)
    active = client.get(f"/sessions/{sid}").json()
    assert active["status"] == "active"
    assert active["presentation_id"] == exercise["presentation_id"]
    assert active["pending_feedback"] == result
    assert client.get("/progress").json()["pending_feedback_answer_ids"] == ([result["answer_id"]] if answered else [])
    assert database_snapshot(app) == before

    clock.now = horizon + offset_ms
    for _ in range(2):
        expired = client.get(f"/sessions/{sid}").json()
        assert expired["status"] == "expired"
        assert expired["reason"] == "session_expired"
        assert expired["presentation_id"] is None
        assert expired["pending_feedback"] is None
        assert expired["active_seconds"] == (1 if answered else 0)
        assert expired["items_done"] == (1 if answered else 0)
        assert client.get("/progress").json()["pending_feedback_answer_ids"] == []
        assert database_snapshot(app) == before
    events = app.store().events()
    assert client.get(f"/sessions/{sid}/next").status_code == 204
    assert client.get(f"/sessions/{sid}").json() == expired
    assert client.get("/progress").json()["pending_feedback_answer_ids"] == []
    assert app.store().events() == events
    if answered:
        assert ack(client, clock, result).status_code == 409


def test_expiry_views_use_effective_clock_after_server_rollback(tmp_path):
    app, client, clock, _ = setup(tmp_path / "app.sqlite")
    sid = session(client, "partizip_ii")
    exercise = client.get(f"/sessions/{sid}/next").json()
    response, _ = submit(client, clock, exercise, kind="dont_know")
    assert response.status_code == 200
    horizon = client.get(f"/sessions/{sid}").json()["horizon_at_ms"]
    clock.now = horizon + 1
    later = session(client, "passive_aux")
    exercise = client.get(f"/sessions/{later}/next").json()
    response, _ = submit(client, clock, exercise, kind="dont_know", key="later")
    assert response.status_code == 200
    later_result = response.json()
    clock.now = horizon - 1
    before = database_snapshot(app)
    status = client.get(f"/sessions/{sid}").json()
    assert status["status"] == "expired"
    assert status["pending_feedback"] is None and status["presentation_id"] is None
    assert status["active_seconds"] == 1 and status["items_done"] == 1
    assert client.get("/progress").json()["pending_feedback_answer_ids"] == [later_result["answer_id"]]
    assert client.get(f"/sessions/{later}").json()["pending_feedback"] == later_result
    assert database_snapshot(app) == before
    assert client.get(f"/sessions/{sid}/next").status_code == 204
    assert client.get(f"/sessions/{sid}").json() == status
