"""Missing requested material queues work; present but infeasible material does not."""

import json

import pytest
from fastapi.testclient import TestClient

from delearn.api.http import create_app
from delearn.api.models import BankBundle, BankEntry
from delearn.api.service import Application
from delearn.domain.boundaries import contract_hash, template_hash
from delearn.domain.contracts import AnswerKey, Exercise, TaskBankItem
from tests.e2e.support import SECRET, Clock, ack, bundle, setup, submit

pytestmark = pytest.mark.e2e


def typed_revision(entry, revision):
    key = AnswerKey.model_validate({**entry.item.answer_key.model_dump(), "revision": revision, "distractors": []})
    key = key.model_copy(update={"contract_sha256": contract_hash(key)})
    exercise = Exercise.model_validate({**entry.exercise.model_dump(), "revision": revision, "format": "type_form", "choices": []})
    th = template_hash(exercise)
    item = TaskBankItem.model_validate({
        **entry.item.model_dump(), "revision": revision, "answer_key": key,
        "exercise_template_sha256": th,
        "validation": [{**stage.model_dump(), "item_revision": revision, "contract_sha256": key.contract_sha256, "exercise_template_sha256": th} for stage in entry.item.validation],
    })
    return BankEntry(item=item, exercise=exercise, material=entry.material.model_copy(update={"certificates": []}))


def create(client, scope):
    response = client.post("/sessions", json=scope)
    assert response.status_code == 201, response.text
    return response.json()["id"]


def jobs(app):
    with app.store().connection() as db:
        return list(db.execute("SELECT job_id,body FROM app_content_jobs ORDER BY job_id"))


def test_quarantined_requested_unit_queues_original_scopes_and_recovers(tmp_path):
    app, client, clock, _ = setup(tmp_path / "app.sqlite")
    bank, _, _ = bundle()
    entry = next(e for e in bank.entries if e.item.target_skill == "partizip_ii")
    unit = entry.item.answer_key.target_units[0].unit_id
    flag = client.post(f"/bank/{entry.item.item_id}/flag", json={"revision": 1, "reason": "Authored quarantine control", "void_evidence": False})
    assert flag.status_code == 200
    with app.store().connection() as db:
        assert app.inventory(db)  # Unrelated ready inventory must not hide the gap.
    scope = {"budget_seconds": 600, "format": "type_form", "unit_ids": [unit]}
    scopes = [scope, {**scope, "skills": ["partizip_ii"]}, {**scope, "topics": ["general"]}, {**scope, "budget_seconds": 601}]
    sessions = []
    job_ids = []
    for request in scopes:
        sid = create(client, request)
        sessions.append(sid)
        response = client.get(f"/sessions/{sid}/next")
        assert response.status_code == 202, response.text
        job_ids.append(response.json()["job_id"])
        assert response.json()["job_status"] == "queued"
        assert client.get(f"/sessions/{sid}/next").json()["job_id"] == job_ids[-1]
    duplicate = create(client, scope)
    assert client.get(f"/sessions/{duplicate}/next").json()["job_id"] == job_ids[0]
    assert len(set(job_ids)) == len(scopes) == len(jobs(app))
    for _, body in jobs(app):
        saved = json.loads(body)
        assert saved["unit_ids"] == [unit]
        assert saved in [{"skills": [], "topics": [], **request} for request in scopes]
    with app.store().connection() as db:
        assert db.execute("SELECT count(*) FROM presentations").fetchone()[0] == 0
    app.import_bank(BankBundle(entries=[typed_revision(entry, 2)]))
    # Reopen the database/application; the original session scope is durable.
    restarted = Application(app.path, app.predictor, clock=clock)
    resumed = TestClient(create_app(restarted, SECRET), headers={"Authorization": "Bearer " + SECRET})
    response = resumed.get(f"/sessions/{sessions[0]}/next")
    assert response.status_code == 200, response.text
    exercise = response.json()
    assert exercise["exercise_id"] == entry.item.item_id and exercise["revision"] == 2
    answer, _ = submit(resumed, clock, exercise, raw="gemacht")
    assert answer.status_code == 200
    assert ack(resumed, clock, answer.json()).status_code == 200
    assert restarted.store().verify_replay()["equal"]


@pytest.mark.parametrize("blocked", ["spacing", "quota", "budget"])
def test_present_requested_unit_infeasibility_does_not_queue(tmp_path, blocked):
    app, client, clock, _ = setup(tmp_path / "app.sqlite")
    bank, _, _ = bundle()
    entry = next(e for e in bank.entries if e.item.target_skill == "partizip_ii")
    unit = entry.item.answer_key.target_units[0].unit_id
    if blocked == "quota":
        established = create(client, {"skills": ["noun_gender"], "format": "type_form"})
        exercise = client.get(f"/sessions/{established}/next").json()
        answer, _ = submit(client, clock, exercise, raw="der")
        assert answer.status_code == 200
        assert ack(client, clock, answer.json()).status_code == 200
    scope = {"budget_seconds": 600 if blocked == "spacing" else 100 if blocked == "quota" else 0, "format": "type_form", "unit_ids": [unit]}
    sid = create(client, scope)
    if blocked == "spacing":
        exercise = client.get(f"/sessions/{sid}/next").json()
        answer, _ = submit(client, clock, exercise, raw="gemacht")
        assert answer.status_code == 200
        assert ack(client, clock, answer.json()).status_code == 200
    response = client.get(f"/sessions/{sid}/next")
    assert response.status_code == 204 and response.content == b""
    status = client.get(f"/sessions/{sid}").json()
    assert status["status"] == "completed"
    assert status["reason"] == ("budget_exhausted" if blocked == "budget" else "no_eligible_item")
    if blocked == "quota":
        assert status["remaining_seconds"] == 100
    assert not jobs(app)
    assert app.store().verify_replay()["equal"]


def test_typing_only_and_certified_choice_are_distinct_from_missing_content(tmp_path):
    bank, predictor, _ = bundle()
    original = next(e for e in bank.entries if e.item.target_skill == "partizip_ii")
    typed = typed_revision(original, 1)
    certified = next(e for e in bank.entries if e.exercise.format == "multiple_choice" and e.item.item_id != typed.item.item_id)
    app = Application(tmp_path / "app.sqlite", predictor, clock=Clock())
    app.import_bank(BankBundle(entries=[typed, certified]))
    client = TestClient(create_app(app, SECRET), headers={"Authorization": "Bearer " + SECRET})
    scope = {"unit_ids": [typed.item.answer_key.target_units[0].unit_id]}
    sid = create(client, {**scope, "format": "multiple_choice"})
    assert client.get(f"/sessions/{sid}/next").status_code == 204
    assert client.get(f"/sessions/{sid}").json()["reason"] == "no_eligible_item"
    for form in ("auto", "type_form"):
        sid = create(client, {**scope, "format": form})
        response = client.get(f"/sessions/{sid}/next")
        assert response.status_code == 200
        public = response.json()
        assert public["format"] == "type_form" and public["choices"] == []
        assert not {"answer_key", "accepted_answers", "certificates", "distractors"} & public.keys()
    sid = create(client, {"unit_ids": [certified.item.answer_key.target_units[0].unit_id], "format": "multiple_choice"})
    response = client.get(f"/sessions/{sid}/next")
    assert response.status_code == 200 and response.json()["format"] == "multiple_choice"
    assert not jobs(app)
