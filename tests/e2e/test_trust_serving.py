"""Serving of unjudged content: the flag, the learner flag, certification jobs and the permission record."""

import json
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from delearn.api.content import process_content
from delearn.api.http import create_app
from delearn.api.models import BankBundle, SessionInput
from delearn.api.service import Application
from delearn.domain.supporting import Presentation
from delearn.learning.policy import Session
from delearn.domain.contracts import TaskBankItem
from delearn.generation.ledger import Tariff
from delearn.generation.llm import PortableClient, Route
from delearn.generation.service import GenerationService
from delearn.trust import certify
from delearn.trust.report import serving_report
from tests.e2e.support import SECRET, bundle, session
from tests.e2e.test_missing_content_scope import typed_revision
from tests.integration.test_cascade import JUDGMENT, response
from tests.trust_support import trust_setup, unjudged

pytestmark = pytest.mark.e2e

TARIFF = Tariff(snapshot_id="authored-tariff", rates={"input_uncached": "1", "input_cache_read": ".2", "output_total": "2"})
AUTHOR = "deepseek-flash"
UNJUDGED = ("praesens_form", "noun_gender")


def client_of(app):
    return TestClient(create_app(app, SECRET), headers={"Authorization": "Bearer " + SECRET})


def route(alias, model, family):
    return Route(alias=alias, actual_model=model, family=family, max_input_tokens=8000, tariff=TARIFF)


class Judge:
    """A recorded judge endpoint answering with one fixed judgment."""

    def __init__(self, model, judgment=JUDGMENT):
        self.model, self.judgment, self.requests = model, judgment, []

    def __call__(self, payload):
        self.requests.append(payload)
        return response(self.model, self.judgment)


def worker(app, judge_model="gpt-6.1-sol", family="openai", judgment=JUDGMENT):
    """A content worker whose judge route is `judge_model`; its generator route is never called."""
    generator = route("generator", "claude-haiku-5-5", "anthropic") if family != "anthropic" else route("generator", "gpt-6.1-sol", "openai")
    service = GenerationService(app.store(), None, None, None, None, generator, route("judge", judge_model, family), reserved_ids=set(), clock=app.clock)
    service.ledger.configure("1")
    transport = Judge(judge_model, judgment)
    service.client = PortableClient(service.ledger, transport, mode="live", clock=app.clock)
    service.judge.client = service.client
    return service, transport


def first_item(app, skill):
    with app.store().connection() as db:
        return TaskBankItem.model_validate_json(db.execute(
            "SELECT body FROM items WHERE json_extract(body,'$.target_skill')=?", (skill,)).fetchone()[0])


def permissions(app):
    with app.store().connection() as db:
        return dict(db.execute("SELECT p.item_id,a.permission FROM presentations p JOIN app_presentation_permission a USING(presentation_id)"))


def jobs(app):
    with app.store().connection() as db:
        return {r[0]: (json.loads(r[1]), r[2], r[3]) for r in db.execute("SELECT job_id,body,status,reason FROM app_content_jobs")}


def test_flag_off_never_serves_an_unjudged_item(tmp_path):
    app, client, _, _ = trust_setup(tmp_path / "a.sqlite", skills=UNJUDGED, author=AUTHOR)
    held = {first_item(app, s).item_id for s in UNJUDGED}
    for skill in UNJUDGED:
        waiting = client.get(f"/sessions/{session(client, skill)}/next")
        assert waiting.status_code == 202 and waiting.json()["code"] == "content_pending"
        assert jobs(app)[waiting.json()["job_id"]][1:] == ("queued", "certify_chosen")
    served = client.get(f"/sessions/{session(client, 'perfekt_aux')}/next")
    assert served.status_code == 200 and "unjudged" not in served.json()
    # Unscoped, the planner chooses among what may be served.
    unscoped = client.get(f"/sessions/{session(client)}/next")
    assert unscoped.status_code == 200 and unscoped.json()["exercise_id"] not in held
    assert set(permissions(app).values()) == {"ready"} and not serving_report(app.path)["served_unjudged"]
    assert client.get("/readiness").json()["ready_items"] == 5


def test_flag_on_serves_unjudged_items_and_marks_them(tmp_path):
    app, client, _, _ = trust_setup(tmp_path / "a.sqlite", skills=UNJUDGED, author=AUTHOR, serve_unjudged=True)
    assert client.get(f"/sessions/{session(client, 'praesens_form')}/next").json()["unjudged"] is True
    assert client.get(f"/sessions/{session(client, 'noun_gender')}/next").json()["unjudged"] is True
    assert "unjudged" not in client.get(f"/sessions/{session(client, 'perfekt_aux')}/next").json()
    assert sorted(permissions(app).values()) == ["ready", "unjudged", "unjudged"]
    assert client.get("/readiness").json()["ready_items"] == 7
    report = serving_report(app.path)
    assert (report["unjudged"], report["ready"], report["unrecorded"], report["served_unjudged"]) == (2, 1, 0, True)


def test_the_open_presentation_keeps_its_mark_on_reload(tmp_path):
    app, client, _, _ = trust_setup(tmp_path / "a.sqlite", skills=UNJUDGED, author=AUTHOR, serve_unjudged=True)
    sid = session(client, "praesens_form")
    assert client.get(f"/sessions/{sid}/next").json()["unjudged"] is True
    assert client.get(f"/sessions/{sid}/next").json()["unjudged"] is True


@pytest.mark.parametrize("on", [False, True])
def test_a_learner_flag_makes_the_planner_choose_again(tmp_path, on):
    app, client, _, _ = trust_setup(tmp_path / "a.sqlite", skills=UNJUDGED, author=AUTHOR, serve_unjudged=on)
    sid = session(client)
    first = client.get(f"/sessions/{sid}/next").json()
    flagged = client.post(f"/bank/{first['exercise_id']}/flag", json={"revision": first["revision"], "reason": "Authored report", "void_evidence": False})
    assert flagged.status_code == 200
    again = client.get(f"/sessions/{sid}/next").json()
    assert again["exercise_id"] != first["exercise_id"]
    with app.store().connection() as db:
        assert first["exercise_id"] not in {i.item_id for i, _, _ in app.inventory(db)}


def test_certification_before_display_just_in_time(tmp_path):
    app, client, _, _ = trust_setup(tmp_path / "a.sqlite", skills=("praesens_form",), author=AUTHOR)
    item = first_item(app, "praesens_form")
    sid = session(client, "praesens_form")
    waiting = client.get(f"/sessions/{sid}/next")
    assert waiting.status_code == 202 and waiting.json()["job_id"] == certify.job_id(item.item_id, 1)
    service, judge = worker(app)
    assert process_content(app, service, []) == [{"job_id": waiting.json()["job_id"], "status": "ready", "reason": None}]
    assert len(judge.requests) == 1
    with app.store().connection() as db:
        verdicts = [tuple(v) for v in db.execute("SELECT judge_identity,result FROM app_item_verdicts")]
    assert verdicts == [("gpt-6.1-sol", "pass")]
    shown = client.get(f"/sessions/{sid}/next")
    assert shown.status_code == 200 and "unjudged" not in shown.json()
    assert permissions(app) == {item.item_id: "ready"}
    # Asking again changes nothing: a revision is certified once.
    assert certify.certify(app, service, item.item_id, 1) == ("ready", "already_certified")
    assert process_content(app, service, []) == [] and len(judge.requests) == 1


def test_lookahead_queues_the_top_three_unjudged_candidates(tmp_path):
    skills = ("praesens_form", "noun_gender", "prep_case", "partizip_ii", "passive_aux")
    app, client, _, _ = trust_setup(tmp_path / "a.sqlite", skills=skills, author=AUTHOR)
    sid = session(client)
    assert client.get(f"/sessions/{sid}/next").status_code == 200
    queued = jobs(app)
    assert len(queued) == 3 and all("certify" in body for body, _, _ in queued.values())
    assert {why for _, _, why in queued.values()} <= {"certify_chosen", "certify_lookahead"}
    # The same decision queues nothing new.
    client.get(f"/sessions/{sid}/next")
    assert len(jobs(app)) == 3
    service, judge = worker(app)
    assert {r["status"] for r in process_content(app, service, [])} == {"ready"} and len(judge.requests) == 3


def test_a_rejecting_judge_quarantines_and_an_abstaining_one_does_not(tmp_path):
    app, client, _, _ = trust_setup(tmp_path / "a.sqlite", skills=UNJUDGED, author=AUTHOR)
    praesens, noun = (first_item(app, s) for s in UNJUDGED)
    rejecting, _ = worker(app, judgment={**JUDGMENT, "key_unique": "no", "reason_codes": ["ambiguous_key"]})
    assert certify.certify(app, rejecting, praesens.item_id, 1) == ("pending", "judge_rejected")
    abstaining, _ = worker(app, judgment={**JUDGMENT, "task_fit": "unknown"})
    assert certify.certify(app, abstaining, noun.item_id, 1) == ("pending", "judge_abstain")
    with app.store().connection() as db:
        status = dict(db.execute("SELECT item_id,status FROM active_items"))
        assert status[praesens.item_id] == "quarantined" and status[noun.item_id] == "ready"
        assert {i.item_id for i, _, _ in app.inventory(db)}.isdisjoint({praesens.item_id, noun.item_id})
    # A rejected item is gone; an abstained one stays unjudged and unserved.
    assert client.get(f"/sessions/{session(client, 'praesens_form')}/next").status_code == 202
    assert client.get(f"/sessions/{session(client, 'noun_gender')}/next").json()["reason"] == "certify_chosen"


@pytest.mark.parametrize("model,family,author,reason", [
    ("deepseek-pro", "deepseek", AUTHOR, "judge_family_matches_author"),
    ("jud-model", "other", AUTHOR, "judge_family_unknown"),
    ("gpt-6.1-sol", "openai", "gen-model", "author_family_unknown"),
    ("gpt-6.1-sol", "openai", None, "author_unknown"),
])
def test_a_judge_of_the_same_or_unknown_family_is_refused_before_any_call(tmp_path, model, family, author, reason):
    app, client, _, _ = trust_setup(tmp_path / "a.sqlite", skills=("praesens_form",), author=author)
    item = first_item(app, "praesens_form")
    service, judge = worker(app, model, family)
    assert certify.certify(app, service, item.item_id, 1) == ("pending", reason)
    assert judge.requests == []
    with app.store().connection() as db:
        assert db.execute("SELECT count(*) FROM app_item_verdicts").fetchone()[0] == 0
    # Only a job a judge could finish is ever queued; the others wait unjudged without one.
    assert client.get(f"/sessions/{session(client, 'praesens_form')}/next").status_code == (204 if reason.startswith("author") else 202)


def test_a_revision_written_by_a_family_is_never_certified_by_it(tmp_path):
    app, client, _, _ = trust_setup(tmp_path / "a.sqlite", skills=("praesens_form",), author=AUTHOR)
    entry = next(e for e in bundle()[0].entries if e.item.target_skill == "praesens_form")
    second = unjudged(typed_revision(entry, 2))
    app.import_bank(BankBundle(entries=[second]), authors={(second.item.item_id, 2): "gpt-6.1-sol"})
    openai, transport = worker(app, "gpt-6.1-sol", "openai")
    assert certify.certify(app, openai, second.item.item_id, 2) == ("pending", "judge_family_matches_author")
    assert transport.requests == []
    anthropic, transport = worker(app, "claude-sonnet-5-5", "anthropic")
    assert certify.certify(app, anthropic, second.item.item_id, 2) == ("ready", None)
    assert len(transport.requests) == 1


def test_a_kind_without_a_judge_refuses_the_job():
    from delearn.translation.build import build_bundle

    entry = build_bundle()[0].entries[0]
    assert certify.refusal(entry.item, {"claude-sonnet-5-5"}, "gpt-6.1-sol") == "no_judge_for_kind"


def presentation_status(app, presentation_id):
    with app.store().connection() as db:
        return db.execute("SELECT status FROM presentation_status WHERE presentation_id=?", (presentation_id,)).fetchone()[0]


def test_a_resumed_presentation_is_withdrawn_when_unjudged_is_no_longer_served(tmp_path):
    app, client, clock, _ = trust_setup(tmp_path / "a.sqlite", skills=("praesens_form",), author=AUTHOR, serve_unjudged=True)
    sid = session(client, "praesens_form")
    shown = client.get(f"/sessions/{sid}/next").json()
    assert shown["unjudged"] is True
    off = Application(app.path, app.predictor, clock=clock, serve_unjudged=False)
    again = client_of(off).get(f"/sessions/{sid}/next")
    assert again.status_code == 202 and again.json()["reason"] == "certify_chosen"
    assert presentation_status(off, shown["presentation_id"]) == "invalidated"
    # The record of what was served stays as it was.
    assert permissions(off) == {shown["exercise_id"]: "unjudged"}


def test_a_rejection_withdraws_the_open_presentations_of_the_item(tmp_path):
    app, client, _, _ = trust_setup(tmp_path / "a.sqlite", skills=("praesens_form",), author=AUTHOR, serve_unjudged=True)
    sid = session(client, "praesens_form")
    shown = client.get(f"/sessions/{sid}/next").json()
    service, _ = worker(app, judgment={**JUDGMENT, "key_unique": "no", "reason_codes": ["ambiguous_key"]})
    assert certify.certify(app, service, shown["exercise_id"], 1) == ("pending", "judge_rejected")
    assert presentation_status(app, shown["presentation_id"]) == "invalidated"
    with app.store().connection() as db:
        assert db.execute("SELECT open_presentation_id FROM app_sessions WHERE session_id=?", (sid,)).fetchone()[0] is None
    assert client.get(f"/sessions/{sid}/next").json().get("exercise_id") != shown["exercise_id"]


def chosen_presentation(app, client, skill):
    """A presentation of the item the scheduler would pick, ready to be handed to the store."""
    sid = session(client, skill)
    store = app.store()
    with store.connection() as db:
        learning = store.learning_checkpoint(db)
        run = Session.model_validate_json(db.execute("SELECT body FROM app_sessions WHERE session_id=?", (sid,)).fetchone()[0])
        entries = app.scoped_entries(app._entries(db), SessionInput(skills=[skill]))
        candidates, templates = app.ranked_candidates(entries, db, sid)
        selection = app.scheduler(store, db, candidates).choose(run, learning, app.clock())
        item = templates[selection.action.candidate.identity][0]
    store.put_decision(selection.decision)
    return store, Presentation(id=str(uuid4()), item_id=item.item_id, revision=item.revision, presented_at_ms=app.clock(), status="open",
                               scheduler_decision_id=selection.decision.id, model_revision=learning.model.state_revision, expires_at_ms=run.horizon_at_ms)


def test_the_store_serves_unjudged_only_when_told_to_and_records_it(tmp_path):
    app, client, _, _ = trust_setup(tmp_path / "a.sqlite", skills=("praesens_form",), author=AUTHOR)
    store, presentation = chosen_presentation(app, client, "praesens_form")
    with pytest.raises(ValueError, match="independent judge"):
        store.present(presentation)
    assert serving_report(app.path)["presentations"] == 0
    assert store.present(presentation, serve_unjudged=True).presentation_id == presentation.id
    assert permissions(app) == {presentation.item_id: "unjudged"}
    assert serving_report(app.path)["verdict"] == "served_unjudged"


def test_a_database_with_unrecorded_presentations_is_not_reported_clean(tmp_path):
    app, client, _, _ = trust_setup(tmp_path / "a.sqlite", author=AUTHOR)
    assert serving_report(app.path)["verdict"] == "clean"
    store, presentation = chosen_presentation(app, client, "perfekt_aux")
    store.present(presentation)
    assert serving_report(app.path) == {"presentations": 1, "ready": 1, "unjudged": 0, "unrecorded": 0, "served_unjudged": False, "verdict": "clean"}
    with app.store().connection() as db:
        db.execute("DROP TABLE app_presentation_permission")
    report = serving_report(app.path)
    assert (report["unrecorded"], report["served_unjudged"], report["verdict"]) == (1, False, "unknown")


def test_a_task_no_judge_can_finish_is_held_back_without_a_job(tmp_path):
    app, client, _, _ = trust_setup(tmp_path / "a.sqlite", skills=("praesens_form",), author=None)
    reply = client.get(f"/sessions/{session(client, 'praesens_form')}/next")
    assert reply.status_code == 204 and jobs(app) == {}
    # With the flag on the same task is served.
    on = Application(app.path, app.predictor, clock=app.clock, serve_unjudged=True)
    assert client_of(on).get(f"/sessions/{session(client, 'praesens_form')}/next").json()["unjudged"] is True
