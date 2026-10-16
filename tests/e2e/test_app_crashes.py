"""No exception simulation: each worker exits without closing its SQLite handle."""

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from delearn.api.models import AckInput, AnswerInput, FlagInput
from delearn.api.service import Application
from tests.e2e.support import Clock, bundle, session, setup

pytestmark = pytest.mark.e2e


def backup(source, destination):
    with sqlite3.connect(source) as db, sqlite3.connect(destination) as target:
        db.backup(target)


@pytest.mark.parametrize("action", ["session", "next", "answer", "ack", "flag"])
def test_hard_restart_at_every_sql_write_and_transaction_boundary(tmp_path, action):
    app, client, clock, _ = setup(tmp_path / "source.sqlite")
    sid = session(client, "partizip_ii")
    context = {"action": action, "session_id": sid, "now": clock()}
    if action in {"answer", "ack", "flag"}:
        exercise = client.get(f"/sessions/{sid}/next").json()
        context["item_id"] = exercise["exercise_id"]
        clock.advance()
        context["request"] = {
            "presentation_id": exercise["presentation_id"],
            "exercise_id": exercise["exercise_id"],
            "exercise_revision": 1,
            "kind": "text",
            "raw_text": "gemacht",
            "submitted_at_ms": clock(),
            "elapsed_ms": 1000,
        }
        if action in {"ack", "flag"}:
            result = app.submit(
                AnswerInput.model_validate(context["request"]), "crash-request"
            )
            context["answer_id"] = result["answer_id"]
            clock.advance()
    context["now"] = clock()
    context_file = tmp_path / "operation.json"
    context_file.write_text(json.dumps(context), encoding="utf-8")
    control = tmp_path / "control.sqlite"
    backup(app.path, control)
    trace = tmp_path / "control-trace.txt"
    command = [
        sys.executable,
        "-m",
        "tests.e2e.crash_worker",
        str(control),
        str(context_file),
        "-1",
        str(trace),
    ]
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=30, check=False
    )
    assert result.returncode == 0, result.stderr
    boundaries = len(trace.read_text(encoding="utf-8").splitlines())
    assert boundaries >= 3
    _, predictor, _ = bundle()
    for number in range(1, boundaries + 1):
        killed = tmp_path / f"killed-{number}.sqlite"
        backup(app.path, killed)
        result = subprocess.run(
            [
                *command[:3],
                str(killed),
                str(context_file),
                str(number),
                str(tmp_path / f"trace-{number}.txt"),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert result.returncode == 87, (number, boundaries, result.stderr)
        restarted = Application(killed, predictor, clock=Clock(context["now"]))
        if action == "answer":
            first = restarted.submit(
                AnswerInput.model_validate(context["request"]), "crash-request"
            )
            assert (
                restarted.submit(
                    AnswerInput.model_validate(context["request"]), "crash-request"
                )
                == first
            )
            assert len(restarted.store().events()) == 1
        elif action == "ack":
            restarted.acknowledge(
                context["answer_id"],
                AckInput(received_at_ms=context["now"], elapsed_ms=2000),
            )
            restarted.acknowledge(
                context["answer_id"],
                AckInput(received_at_ms=context["now"], elapsed_ms=2000),
            )
            assert len(restarted.store().events()) == 2
            assert restarted.session_status(sid)["items_done"] == 1
        elif action == "next":
            public = restarted.next(sid)
            assert public[0] == 200
            assert restarted.next(sid) == public
            with restarted.store().connection() as db:
                assert (
                    db.execute("SELECT COUNT(*) FROM presentations").fetchone()[0] == 1
                )
        elif action == "flag":
            with restarted.store().connection() as db:
                status = db.execute(
                    "SELECT status FROM active_items WHERE item_id=?",
                    (context["item_id"],),
                ).fetchone()[0]
            if status == "ready":
                restarted.flag(
                    context["item_id"],
                    FlagInput(
                        revision=1, reason="Authored crash control", void_evidence=True
                    ),
                )
            assert len(restarted.store().events()) == 2
        assert restarted.store().verify_replay()["equal"]
    # Saved outside source control by the self-test runner, with exact killed positions.
    Path(tmp_path / "boundaries.json").write_text(
        json.dumps({"action": action, "positions": boundaries, "all_recovered": True}),
        encoding="utf-8",
    )
