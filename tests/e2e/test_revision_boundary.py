"""Revision input is bounded before SQLite binding."""

import pytest

from tests.e2e.support import session, setup

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("revision", [2**63, 10**100])
def test_answer_revision_overflow_is_rejected_and_valid_retry_works(tmp_path, revision):
    app, client, clock, _ = setup(tmp_path / "app.sqlite")
    sid = session(client, "partizip_ii")
    exercise = client.get(f"/sessions/{sid}/next").json()
    payload = {"presentation_id": exercise["presentation_id"], "exercise_id": exercise["exercise_id"], "exercise_revision": revision, "kind": "dont_know", "submitted_at_ms": clock.advance(), "elapsed_ms": 0}
    response = client.post("/answers", json=payload, headers={"Idempotency-Key": "boundary"})
    assert response.status_code == 422
    assert not app.store().events()
    response = client.post("/answers", json={**payload, "exercise_revision": exercise["revision"]}, headers={"Idempotency-Key": "boundary"})
    assert response.status_code == 200
