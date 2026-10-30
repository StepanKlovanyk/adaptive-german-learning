"""The application plans its sessions with planner v2 and records which planner chose."""
import json

import pytest

from tests.e2e.support import session, setup, submit

pytestmark = pytest.mark.e2e


def test_persisted_decisions_name_the_planner(tmp_path):
    app, client, clock, surfaces = setup(tmp_path / "app.sqlite")
    sid = session(client)
    exercise = client.get(f"/sessions/{sid}/next").json()
    result, _ = submit(client, clock, exercise, raw="x")
    assert result.status_code == 200
    with app.store().connection() as db:
        bodies = [json.loads(row[0]) for row in db.execute("SELECT body FROM scheduler_decisions")]
    assert bodies and {body["policy_version"] for body in bodies} == {"direct_gain_v2"}
