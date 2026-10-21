import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from fastapi.testclient import TestClient

from delearn.api.http import create_app
from delearn.api.service import Application
from tests.e2e.support import SECRET, ack, bundle, session, setup, submit

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("format", ["type_form", "multiple_choice"])
@pytest.mark.parametrize("skill", list(bundle()[2]))
def test_seven_skills_both_formats_restart_feedback_replay(tmp_path, skill, format):
    app, client, clock, surfaces = setup(tmp_path / "app.sqlite")
    sid = session(client, skill, format)
    response = client.get(f"/sessions/{sid}/next")
    assert response.status_code == 200, response.text
    exercise = response.json()
    assert exercise["format"] == format
    assert all(
        o["id"] != "accepted" and not o["id"].startswith("d-")
        for o in exercise["options"]
    )
    assert not {
        "answer_key",
        "accepted",
        "correct_option_id",
        "distractors",
        "certificates",
        "features",
        "expected_morph",
    } & set(exercise)
    assert all(
        "certificate" not in json.dumps(option) for option in exercise["options"]
    )
    assert client.get(f"/sessions/{sid}/next").json() == exercise
    good, _bad = surfaces[skill]
    choice = next((o["id"] for o in exercise["options"] if o["text"] == good), None)
    result, body = submit(
        client,
        clock,
        exercise,
        raw=good if format == "type_form" else None,
        choice=choice,
    )
    assert result.status_code == 200, result.text
    result = result.json()
    assert result["verdict"] == "correct"
    assert result["features"] and all(f["status"] == "ok" for f in result["features"])
    assert all(set(f) == {"feature", "expected", "status"} for f in result["features"])
    assert result["skill"]["ci"] is None
    assert any(
        f["fact_id"].startswith("constraint-") and f["source_cell_ids"]
        for f in result["facts"]
    )
    expected = 1.0 if format == "type_form" else 1 - 1 / len(exercise["options"])
    assert (
        next(p["weight"] for p in result["projections"] if p["namespace"] == "unit")
        == expected
    )
    resumed = Application(app.path, app.predictor, clock=clock)
    client2 = TestClient(
        create_app(resumed, SECRET), headers={"Authorization": "Bearer " + SECRET}
    )
    assert (
        client2.get(f"/sessions/{sid}").json()["pending_feedback"]["answer_id"]
        == result["answer_id"]
    )
    assert client2.get(f"/sessions/{sid}/next").status_code == 409
    assert (
        client2.post(
            "/answers", json=body, headers={"Idempotency-Key": "request"}
        ).json()
        == result
    )
    acknowledged = ack(client2, clock, result)
    assert acknowledged.status_code == 200, acknowledged.text
    again = ack(client2, clock, result)
    assert again.json() == acknowledged.json()
    assert client2.post("/state/replay").json()["equal"] is True
    assert len(resumed.store().events()) == 2
    explanation = client2.post(
        "/answers/" + result["answer_id"] + "/explanation"
    ).json()
    assert (
        explanation["source"] == "deterministic"
        and good in explanation["deterministic"]
    )
    assert len(resumed.store().events()) == 2


@pytest.mark.parametrize("skill", list(bundle()[2]))
def test_wrong_certified_choice_is_graded_for_each_skill(tmp_path, skill):
    app, client, clock, surfaces = setup(tmp_path / "app.sqlite")
    sid = session(client, skill, "multiple_choice")
    public = client.get(f"/sessions/{sid}/next").json()
    choice = next(o["id"] for o in public["options"] if o["text"] != surfaces[skill][0])
    response, _ = submit(client, clock, public, choice=choice)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["verdict"] == "incorrect" and result["certain_skills"] == [skill]
    assert result["unit_scoreable"] and result["skill_scoreable"]
    assert (
        next(p["weight"] for p in result["projections"] if p["namespace"] == "unit")
        == 1.0
    )
    assert ack(client, clock, result).status_code == 200
    assert app.store().verify_replay()["equal"]


def test_wrong_unknown_and_dont_know_conservative_projections(tmp_path):
    for kind, raw, expected in [
        ("text", "machen", "incorrect"),
        ("text", "???", "incorrect"),
        ("dont_know", None, "incorrect"),
    ]:
        app, client, clock, _ = setup(
            tmp_path / (kind + str(len(raw or "")) + ".sqlite")
        )
        sid = session(client, "partizip_ii")
        exercise = client.get(f"/sessions/{sid}/next").json()
        result, _ = submit(client, clock, exercise, raw=raw, kind=kind)
        assert result.status_code == 200, result.text
        result = result.json()
        assert result["verdict"] == expected
        assert result["answer_kind"] == kind
        assert client.get(f"/sessions/{sid}").json()["pending_feedback"] == result
        assert result["features"] == [{
            "feature": "форма дієслова", "expected": "Partizip II",
            "status": "error" if raw == "machen" else "unknown",
        }]
        if kind == "dont_know":
            assert {p["namespace"] for p in result["projections"]} == {"unit", "lemma"}
            assert result["diagnosis"][0]["status"] == "unknown"
            assert result["diagnosis"][0]["note"] == (
                "відповідь не пригадано; помилку в навичці не оцінено"
            )
        elif raw == "machen":
            assert result["diagnosis"][0]["status"] == "error"
            assert result["diagnosis"][0]["note"] == "є помилка"
        if raw == "???":
            assert result['acceptance']['outcome'] == 'not_accepted'
            assert result['feature_diagnosis']['outcome'] == 'unknown'
            assert {p['namespace'] for p in result['projections']} == {'unit', 'lemma'}
            assert all(p['outcome'] == 'failure' for p in result['projections'])
            assert not result['skill_scoreable']
            assert result["diagnosis"][0]["note"] == "замало даних, помилку не зараховано"
        assert ack(client, clock, result).status_code == 200
        assert app.store().verify_replay()["equal"]


def test_concurrent_duplicates_conflicts_and_no_key_in_feedback_pending(tmp_path):
    app, client, clock, _ = setup(tmp_path / "app.sqlite")
    sid = session(client, "partizip_ii")
    exercise = client.get(f"/sessions/{sid}/next").json()
    body = {
        "presentation_id": exercise["presentation_id"],
        "exercise_id": exercise["exercise_id"],
        "exercise_revision": 1,
        "kind": "text",
        "raw_text": "gemacht",
        "submitted_at_ms": clock.advance(),
        "elapsed_ms": 1000,
    }
    # Real HTTP boundary and SQLite engine; neither grading nor transactions mocked.
    with ThreadPoolExecutor(max_workers=20) as pool:
        results = list(
            pool.map(
                lambda _: client.post(
                    "/answers", json=body, headers={"Idempotency-Key": "request"}
                ),
                range(100),
            )
        )
    response = results[0]
    assert all(r.status_code == 200 and r.json() == response.json() for r in results)
    assert len(app.store().events()) == 1
    acknowledgement = {"received_at_ms": clock.advance(), "elapsed_ms": 2000}
    with ThreadPoolExecutor(max_workers=20) as pool:
        acknowledgements = list(
            pool.map(
                lambda _: client.post(
                    "/feedback/" + response.json()["answer_id"] + "/ack",
                    json=acknowledgement,
                ),
                range(100),
            )
        )
    assert all(
        r.status_code == 200 and r.json() == acknowledgements[0].json()
        for r in acknowledgements
    )
    assert len(app.store().events()) == 2 and app.session_status(sid)["items_done"] == 1
    conflict = client.post(
        "/answers",
        json={**body, "raw_text": "machen"},
        headers={"Idempotency-Key": "request"},
    )
    assert conflict.status_code == 409
    assert (
        client.post(
            "/answers", json=body, headers={"Idempotency-Key": "another"}
        ).status_code
        == 409
    )
    assert (
        client.post(
            "/answers",
            json={**body, "interruption_ms": 1},
            headers={"Idempotency-Key": "request"},
        ).status_code
        == 409
    )


def test_concurrent_different_keys_score_one_presentation_once(tmp_path):
    app, client, clock, _ = setup(tmp_path / "app.sqlite")
    sid = session(client, "partizip_ii")
    exercise = client.get(f"/sessions/{sid}/next").json()
    body = {
        "presentation_id": exercise["presentation_id"],
        "exercise_id": exercise["exercise_id"],
        "exercise_revision": exercise["revision"],
        "kind": "text",
        "raw_text": "gemacht",
        "submitted_at_ms": clock.advance(),
        "elapsed_ms": 1000,
    }
    workers = 8
    barrier = Barrier(workers)

    def answer(number):
        barrier.wait(timeout=10)
        return client.post(
            "/answers", json=body, headers={"Idempotency-Key": f"request-{number}"}
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        responses = list(pool.map(answer, range(workers)))
    assert sorted(r.status_code for r in responses) == [200] + [409] * (workers - 1)
    winner = next(r.json() for r in responses if r.status_code == 200)
    assert client.get(f"/sessions/{sid}").json()["pending_feedback"] == winner
    with app.store().connection() as db:
        for table in ("answers", "diagnoses", "events", "checkpoints",
                      "app_checkpoints", "app_results", "app_requests"):
            assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 1
    assert ack(client, clock, winner).status_code == 200
    assert len(app.store().events()) == 2
    assert app.session_status(sid)["items_done"] == 1
    assert app.store().verify_replay()["equal"]


def test_concurrent_next_reserves_one_persisted_presentation(tmp_path):
    app, client, _, _ = setup(tmp_path / "app.sqlite")
    sid = session(client, "partizip_ii", "multiple_choice")
    workers = 8
    barrier = Barrier(workers)

    def get_next(_):
        barrier.wait(timeout=10)
        return client.get(f"/sessions/{sid}/next")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        responses = list(pool.map(get_next, range(workers)))
    first = responses[0].json()
    assert all(r.status_code == 200 and r.json() == first for r in responses)
    assert app.session_status(sid)["presentation_id"] == first["presentation_id"]
    with app.store().connection() as db:
        for table in ("presentations", "presentation_status", "app_presentations",
                      "scheduler_decisions"):
            assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 1
    assert not app.store().events()
    assert app.store().verify_replay()["equal"]


@pytest.mark.parametrize("method", ["GET", "HEAD", "OPTIONS"])
@pytest.mark.parametrize("path", ["/", "/static/index.html", "/progress"])
@pytest.mark.parametrize(
    "headers",
    [{"Origin": "https://evil.invalid"}, {"Sec-Fetch-Site": "cross-site"}],
)
def test_safe_requests_bypass_origin_guard(tmp_path, method, path, headers):
    _, client, _, _ = setup(tmp_path / "app.sqlite")
    response = client.request(method, path, headers=headers)
    expected = 200 if method == "GET" or (
        method == "HEAD" and path.startswith("/static/")
    ) else 405
    assert response.status_code == expected, response.text
    if method == "GET" and path == "/":
        assert response.headers["content-type"].startswith("text/html")
    assert client.request(
        method, "/progress", headers={**headers, "Authorization": ""}
    ).status_code == 401


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "https://evil.invalid"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Origin": "http://testserver", "Sec-Fetch-Site": "cross-site"},
    ],
)
def test_unsafe_cross_site_requests_remain_blocked(tmp_path, method, headers):
    _, client, _, _ = setup(tmp_path / "app.sqlite")
    response = client.request(
        method, "/scope/parse", json={"text": "Jobcenter"}, headers=headers
    )
    assert response.status_code == 403
    assert response.json()["code"] == "cross_origin"


def test_same_origin_post_is_allowed(tmp_path):
    _, client, _, _ = setup(tmp_path / "app.sqlite")
    response = client.post(
        "/scope/parse",
        json={"text": "Jobcenter"},
        headers={"Origin": "http://testserver", "Sec-Fetch-Site": "same-origin"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["topics"] == ["work"]


@pytest.mark.parametrize(
    "headers",
    [{"Origin": "https://evil.invalid"}, {"Sec-Fetch-Site": "cross-site"}],
)
@pytest.mark.parametrize("suffix", ["", "/"])
def test_stateful_next_get_keeps_origin_guard(tmp_path, headers, suffix):
    app, client, _, _ = setup(tmp_path / "app.sqlite")
    sid = session(client, "partizip_ii")
    response = client.get(f"/sessions/{sid}/next{suffix}", headers=headers)
    assert response.status_code == 403
    assert response.json()["code"] == "cross_origin"
    assert app.session_status(sid)["presentation_id"] is None
    assert client.get(
        f"/sessions/{sid}/next", headers={"Origin": "http://testserver"}
    ).status_code == 200


def test_auth_origin_input_revision_empty_bank_and_expiry(tmp_path):
    app, client, clock, _ = setup(tmp_path / "app.sqlite")
    assert client.get("/health", headers={"Authorization": ""}).status_code == 200
    assert client.get("/progress", headers={"Authorization": ""}).status_code == 401
    assert (
        client.post(
            "/sessions", json={}, headers={"Origin": "https://evil.invalid"}
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/sessions", json={}, headers={"Sec-Fetch-Site": "cross-site"}
        ).status_code
        == 403
    )
    assert client.post("/sessions", json={"extra": 1}).status_code == 422
    assert client.get("/answers/missing").status_code == 404
    sid = session(client, "partizip_ii")
    exercise = client.get(f"/sessions/{sid}/next").json()
    response, body = submit(client, clock, exercise, raw="gemacht")
    assert response.status_code == 200
    assert (
        client.post(
            "/answers",
            json={**body, "exercise_revision": 2},
            headers={"Idempotency-Key": "wrong-revision"},
        ).status_code
        == 422
    )
    flag = client.post(
        "/bank/" + exercise["exercise_id"] + "/flag",
        json={"revision": 1, "reason": "Перевірити вправу"},
    )
    assert flag.status_code == 200, flag.text
    assert len(app.store().events()) == 1
    flag = client.post(
        "/bank/" + exercise["exercise_id"] + "/flag",
        json={
            "revision": 1,
            "reason": "Підтверджено хибний контент",
            "void_evidence": True,
        },
    )
    assert flag.status_code == 200, flag.text
    assert client.post("/state/replay").json()["equal"]
    assert all(u.weighted_successes == 0 for u in app.store().model_state().units)
    zero = session(client, budget=0)
    assert client.get(f"/sessions/{zero}/next").status_code == 204
    clock.advance(8 * 86400 * 1000)
    assert client.get(f"/sessions/{sid}/next").status_code == 204
    assert client.get(f"/sessions/{sid}").json()["status"] == "expired"
    _, predictor, _ = bundle()
    empty = Application(tmp_path / "empty.sqlite", predictor, clock=clock)
    empty_client = TestClient(
        create_app(empty, SECRET), headers={"Authorization": "Bearer " + SECRET}
    )
    empty_id = session(empty_client)
    pending = empty_client.get(f"/sessions/{empty_id}/next")
    assert pending.status_code == 202, pending.text
    assert (
        empty_client.get(f"/sessions/{empty_id}/next").json()["job_id"]
        == pending.json()["job_id"]
    )
    assert empty_client.post(
        "/scope/parse", json={"text": "<script> Jobcenter nonsense"}
    ).json()["topics"] == ["work"]


def test_learner_text_names_the_skill_and_separates_progress_states(tmp_path):
    app, client, clock, surfaces = setup(tmp_path / "app.sqlite")
    skill = "praeteritum_strong"
    sid = session(client, skill, "type_form")
    exercise = client.get(f"/sessions/{sid}/next").json()
    assert exercise["skill"]["label"] == "Неправильні форми Präteritum"
    assert all(not s["answered"] for s in client.get("/progress").json()["skills"])
    good, bad = surfaces[skill]
    result, _ = submit(client, clock, exercise, raw=bad)
    result = result.json()
    assert result["diagnosis"][0]["note"] == "є помилка"
    statements = " ".join(f["statement"] for f in result["facts"])
    assert "Сильний" not in statements and "ліцензована" not in statements
    assert "Підтверджені суперечності" not in statements
    assert good in statements and result["explanation"] == statements
    assert ack(client, clock, result).status_code == 200
    progress = client.get("/progress").json()
    assert {s["id"] for s in progress["skills"] if s["answered"]} == {skill}
    assert progress["words"]
    assert all(
        "Неправильні форми Präteritum" in w["skill_label"] for w in progress["words"]
    )
