"""Hard process termination at actual SQLite statement/commit boundaries."""

import json
import os
import sys
from pathlib import Path

from delearn.api.models import AckInput, AnswerInput, FlagInput, SessionInput
from delearn.api.service import Application
from tests.e2e.support import Clock, bundle


def main():
    db_path, context_path, kill_at, trace_path = sys.argv[1:]
    context = json.loads(Path(context_path).read_text(encoding="utf-8"))
    _, predictor, _ = bundle()
    app = Application(Path(db_path), predictor, clock=Clock(context["now"]))
    from delearn.storage import database, repository

    original = database.connect
    seen = 0
    last = None

    def boundary(sql):
        nonlocal seen, last
        verb = sql.lstrip().split(" ", 1)[0].upper()
        if verb not in {"BEGIN", "COMMIT", "INSERT", "UPDATE", "DELETE"} or sql == last:
            return
        last = sql
        seen += 1
        with Path(trace_path).open("a", encoding="utf-8") as output:
            output.write(verb + "\n")
            output.flush()
        if seen == int(kill_at):
            os._exit(87)

    def connection(path):
        db = original(path)
        db.set_trace_callback(boundary)
        return db

    database.connect = connection
    repository.connect = connection
    action = context["action"]
    if action == "session":
        app.create_session(SessionInput())
    elif action == "next":
        app.next(context["session_id"])
    elif action == "answer":
        app.submit(AnswerInput.model_validate(context["request"]), "crash-request")
    elif action == "ack":
        app.acknowledge(
            context["answer_id"],
            AckInput(received_at_ms=context["now"], elapsed_ms=2000),
        )
    elif action == "flag":
        app.flag(
            context["item_id"],
            FlagInput(revision=1, reason="Authored crash control", void_evidence=True),
        )
    else:
        raise ValueError("Unknown crash operation")
    boundary("COMPLETED_RESPONSE")  # Explicitly include the lost-response boundary.
    seen += 1
    with Path(trace_path).open("a", encoding="utf-8") as output:
        output.write("RESPONSE\n")
    if seen == int(kill_at):
        os._exit(87)


if __name__ == "__main__":
    main()
