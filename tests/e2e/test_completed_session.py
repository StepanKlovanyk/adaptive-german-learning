"""Terminal session polling must not reserve newly imported content."""

import pytest
from fastapi.testclient import TestClient

from delearn.api.http import create_app
from delearn.api.models import BankBundle
from delearn.api.service import Application
from tests.e2e.support import SECRET, Clock, ack, bundle, session, setup, submit

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("zero_budget", [False, True])
def test_completed_status_and_summary_survive_horizon(tmp_path, zero_budget):
    _, client, clock, _ = setup(tmp_path / "app.sqlite")
    sid = session(client, "partizip_ii", budget=0 if zero_budget else 600)
    if not zero_budget:
        exercise = client.get(f"/sessions/{sid}/next").json()
        result, _ = submit(client, clock, exercise, raw="gemacht")
        assert result.status_code == 200
        assert ack(client, clock, result.json()).status_code == 200
    assert client.get(f"/sessions/{sid}/next").status_code == 204
    status = client.get(f"/sessions/{sid}").json()
    summary = client.get(f"/sessions/{sid}/summary").json()
    assert status["status"] == "completed"
    clock.now = status["horizon_at_ms"] + 1
    for _ in range(2):
        assert client.get(f"/sessions/{sid}").json() == status
        assert client.get(f"/sessions/{sid}/summary").json() == summary
        assert client.get(f"/sessions/{sid}/next").status_code == 204


def test_completed_session_stays_terminal_after_bank_expansion(tmp_path):
    bank, predictor, _ = bundle()
    clock = Clock()
    app = Application(tmp_path / 'terminal.sqlite', predictor, clock=clock)
    first = next(entry for entry in bank.entries if entry.item.target_skill == 'partizip_ii')
    app.import_bank(BankBundle(entries=[first]))
    with TestClient(create_app(app, SECRET), headers={'Authorization': 'Bearer ' + SECRET}) as client:
        sid = session(client)
        exercise = client.get(f'/sessions/{sid}/next').json()
        result, _ = submit(client, clock, exercise, raw='gemacht')
        assert result.status_code == 200
        assert ack(client, clock, result.json()).status_code == 200
        assert client.get(f'/sessions/{sid}/next').status_code == 204
        completed = client.get(f'/sessions/{sid}').json()
        assert completed['status'] == 'completed'
        assert completed['presentation_id'] is None
        app.import_bank(bank)
        with app.store().connection() as db:
            presentations = db.execute('SELECT COUNT(*) FROM presentations').fetchone()[0]
            decisions = db.execute('SELECT COUNT(*) FROM scheduler_decisions').fetchone()[0]
        for _ in range(2):
            response = client.get(f'/sessions/{sid}/next')
            assert response.status_code == 204
            assert not response.content
            assert client.get(f'/sessions/{sid}').json() == completed
        with app.store().connection() as db:
            assert db.execute('SELECT COUNT(*) FROM presentations').fetchone()[0] == presentations
            assert db.execute('SELECT COUNT(*) FROM scheduler_decisions').fetchone()[0] == decisions
