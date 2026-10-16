"""Authored protocol recording/replay, not prior-live model-quality evidence."""

import json
import sqlite3

import pytest

from delearn.api.explanations import Explanations
from delearn.generation.ledger import Ledger, Tariff
from delearn.generation.llm import PortableClient, ReplayCache, Route
from tests.e2e.support import session, setup, submit

pytestmark = pytest.mark.e2e


def route():
    return Route(
        alias="authored-explanation",
        actual_model="authored-explanation-v1",
        family="authored",
        tariff=Tariff(
            snapshot_id="authored-price",
            billing_kind="metered_api",
            rates={"input_uncached": "1", "input_cache_read": "1", "output_total": "1"},
        ),
        max_input_tokens=16000,
    )


def test_explanation_recorded_protocol_replay_outage_and_evidence_isolation(tmp_path):
    app, client, clock, _ = setup(tmp_path / "app.sqlite")
    sid = session(client, "partizip_ii")
    exercise = client.get(f"/sessions/{sid}/next").json()
    response, _ = submit(client, clock, exercise, raw="gemacht")
    result = response.json()
    # Two copies of the same saved answer bind exactly the same prompt/IDs.
    clone = tmp_path / "clone.sqlite"
    with sqlite3.connect(app.path) as source, sqlite3.connect(clone) as target:
        source.backup(target)
    cache = ReplayCache(tmp_path / "private-cache")
    ledger = Ledger(app.store())
    ledger.configure("1")
    calls = []

    def authored_transport(payload):
        calls.append(payload)
        return {
            "id": "authored-call",
            "model": "authored-explanation-v1",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {
                                "diagnosis_id": result["diagnosis_id"],
                                "used_fact_ids": ["key", "outcome"],
                                "language": "uk",
                                "explanation_uk": "Очікувана форма — gemacht. Відповідь відповідає завданню.",
                            },
                            ensure_ascii=False,
                        )
                    },
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }

    explainer = Explanations(
        app.store(),
        route(),
        PortableClient(
            ledger, authored_transport, mode="record", cache=cache, clock=clock
        ),
    )
    live_fixture = explainer.explain(result)
    assert live_fixture["source"] == "llm", live_fixture
    assert len(calls) == 1
    assert len(app.store().events()) == 1
    from delearn.api.service import Application

    replay_app = Application(clone, app.predictor, clock=clock)
    replay_ledger = Ledger(replay_app.store())
    replay_ledger.configure("1")

    def forbidden(payload):
        raise AssertionError("Replay must not dispatch")

    replay = Explanations(
        replay_app.store(),
        route(),
        PortableClient(
            replay_ledger, forbidden, mode="replay_only", cache=cache, clock=clock
        ),
    )
    replay_result = replay.explain(result)
    assert replay_result["explanation_uk"] == live_fixture["explanation_uk"]
    with replay_app.store().connection() as db:
        records = [
            json.loads(r[0])
            for r in db.execute("SELECT record_json FROM generation_calls")
        ]
    assert (
        len(records) == 1
        and records[0]["billing_kind"] == "replay"
        and records[0]["accrued_usd"] == "0"
    )
    assert replay_app.store().verify_replay()["equal"]
    assert len(replay_app.store().events()) == 1


@pytest.mark.parametrize(
    "fault", ["timeout", "invalid_json", "wrong_language", "wrong_id", "contradiction"]
)
def test_provider_failure_uses_ukrainian_authoritative_fallback(tmp_path, fault):
    app, client, clock, _ = setup(tmp_path / "app.sqlite")
    sid = session(client, "partizip_ii")
    exercise = client.get(f"/sessions/{sid}/next").json()
    response, _ = submit(client, clock, exercise, raw="machen")
    result = response.json()
    ledger = Ledger(app.store())
    ledger.configure("1")

    def transport(payload):
        if fault == "timeout":
            raise TimeoutError()
        text = {
            "diagnosis_id": result["diagnosis_id"],
            "used_fact_ids": ["key"],
            "language": "uk",
            "explanation_uk": "Потрібна форма gemacht. Відповідь не відповідає завданню.",
        }
        if fault == "wrong_language":
            text["language"] = "ru"
        if fault == "wrong_id":
            text["diagnosis_id"] = "another"
        if fault == "contradiction":
            text["explanation_uk"] = "Відповідь правильна. Потрібна форма gemacht."
        content = (
            "garbage"
            if fault == "invalid_json"
            else json.dumps(text, ensure_ascii=False)
        )
        return {
            "model": "authored-explanation-v1",
            "choices": [{"finish_reason": "stop", "message": {"content": content}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }

    app.explanation = Explanations(
        app.store(),
        route(),
        PortableClient(ledger, transport, mode="live", clock=clock),
    )
    explanation = client.post("/answers/" + result["answer_id"] + "/explanation")
    assert explanation.status_code == 200, explanation.text
    assert explanation.json()["source"] == "deterministic"
    assert "Очікувана форма" in explanation.json()["deterministic"]
    assert len(app.store().events()) == 1
    with app.store().connection() as db:
        calls = list(db.execute("SELECT record_json FROM generation_calls"))
        assert calls and all(r[0] for r in calls)
        assert (
            db.execute(
                "SELECT COALESCE(SUM(unspent),0) FROM generation_reservations"
            ).fetchone()[0]
            == 0
        )
