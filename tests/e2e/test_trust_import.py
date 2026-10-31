"""JSONL import: deterministic stages run, the judge never does, and only a declared author can be certified."""

import json

import pytest
from fastapi.testclient import TestClient

from delearn.api.http import create_app
from delearn.api.service import Application
from delearn.domain.contracts import TaskBankItem
from delearn.trust import certify
from delearn.trust.importer import import_tasks
from tests.e2e.support import SECRET, bundle, bundle_with_translation, session
from tests.e2e.test_trust_serving import jobs, worker
from tests.integration.test_cascade import RecordedCheck

pytestmark = pytest.mark.e2e


def line(entry, author=None, **changes):
    """The entry as an external author delivers it: unchecked, with the model that wrote it."""
    item = {**entry.item.model_dump(mode="json"), "status": "validating", "validation": [], "judge_model_identity": None, **changes}
    raw = {"item": item, "exercise": entry.exercise.model_dump(mode="json"), "material": entry.material.model_dump(mode="json")}
    return json.dumps({**raw, "author": author} if author is not None else raw)


@pytest.fixture
def fresh(tmp_path):
    bank, predictor, _ = bundle()
    app = Application(tmp_path / "a.sqlite", predictor, serve_unjudged=False)
    client = TestClient(create_app(app, SECRET), headers={"Authorization": "Bearer " + SECRET})
    return app, client, {e.item.target_skill: e for e in bank.entries}


def stored(app):
    with app.store().connection() as db:
        return [TaskBankItem.model_validate_json(r[0]) for r in db.execute("SELECT body FROM items ORDER BY item_id")]


def test_an_authored_import_enters_unjudged_and_can_be_certified(fresh):
    app, client, entries = fresh
    analyzer, languagetool = RecordedCheck(), RecordedCheck()
    entry = entries["praesens_form"]
    result = import_tasks(app, [line(entry, "deepseek-flash")], analyzer, languagetool)
    assert result == {"imported": 1, "authored": 1}
    assert len(analyzer.calls) == len(languagetool.calls) == 1
    (item,) = stored(app)
    assert [(s.stage, s.result) for s in item.validation] == [("contract", "pass"), ("analyzer", "pass"), ("languagetool", "pass"), ("judge", "not_run")]
    assert item.judge_model_identity is None and item.status == "ready"
    # Unjudged: held back while the flag is off, and a certification job is queued.
    waiting = client.get(f"/sessions/{session(client, 'praesens_form')}/next")
    assert waiting.status_code == 202 and waiting.json()["job_id"] == certify.job_id(item.item_id, 1)
    service, judge = worker(app)
    assert certify.certify(app, service, item.item_id, 1) == ("ready", None)
    assert client.get(f"/sessions/{session(client, 'praesens_form')}/next").status_code == 200
    assert len(judge.requests) == 1


def test_an_import_without_an_author_can_never_be_certified(fresh):
    app, client, entries = fresh
    # Even a corpus-kind item stays unjudged when its author is not stated.
    assert import_tasks(app, [line(entries["praesens_form"], source_kind="tatoeba")], RecordedCheck(), RecordedCheck()) == {"imported": 1, "authored": 0}
    (item,) = stored(app)
    service, judge = worker(app)
    assert certify.certify(app, service, item.item_id, 1) == ("pending", "author_unknown")
    assert judge.requests == []
    # No judge could ever finish it, so no job is queued and the session does not wait.
    assert client.get(f"/sessions/{session(client, 'praesens_form')}/next").status_code == 204
    assert jobs(app) == {}


def test_a_failing_stage_refuses_the_whole_file(fresh):
    app, _, entries = fresh
    lines = [line(entries["praesens_form"], "deepseek-flash"), line(entries["noun_gender"], "deepseek-flash")]
    with pytest.raises(ValueError, match="line 1: stage analyzer gave abstain"):
        import_tasks(app, lines, RecordedCheck("abstain", "unsupported_target_span"), RecordedCheck())
    assert stored(app) == []


def test_an_unavailable_checker_refuses_the_import(fresh):
    app, _, entries = fresh

    def down(target, key):
        raise ConnectionRefusedError("LanguageTool is not running")

    down.revision = "down"
    with pytest.raises(ConnectionRefusedError):
        import_tasks(app, [line(entries["praesens_form"], "deepseek-flash")], RecordedCheck(), down)
    assert stored(app) == []


@pytest.mark.parametrize("changes,author,message", [
    ({}, "gen-model", "known model identity"),
    ({"status": "ready"}, "deepseek-flash", "Ready requires"),
    ({"judge_model_identity": "gpt-6.1-sol"}, "deepseek-flash", "tasks arrive unchecked"),
])
def test_a_malformed_line_is_refused(fresh, changes, author, message):
    app, _, entries = fresh
    with pytest.raises(ValueError, match=message):
        import_tasks(app, [line(entries["praesens_form"], author, **changes)], RecordedCheck(), RecordedCheck())
    assert stored(app) == []


def test_importing_the_same_file_twice_changes_nothing(fresh):
    app, _, entries = fresh
    lines = [line(entries["praesens_form"], "deepseek-flash")]
    import_tasks(app, lines, RecordedCheck(), RecordedCheck())
    before = stored(app)
    import_tasks(app, lines, RecordedCheck(), RecordedCheck())
    assert stored(app) == before


def translation_line(author=None):
    bank, predictor, _ = bundle_with_translation()
    entry = next(e for e in bank.entries if e.item.target_skill == "translate_uk_de")
    return predictor, line(entry, author)


def test_a_model_written_task_of_a_kind_without_a_judge_is_refused(tmp_path):
    predictor, raw = translation_line("deepseek-flash")
    app = Application(tmp_path / "a.sqlite", predictor)
    with pytest.raises(ValueError, match="no_judge_for_kind"):
        import_tasks(app, [raw], RecordedCheck(), RecordedCheck())
    assert stored(app) == []


def test_a_task_of_a_kind_without_a_judge_and_without_an_author_never_makes_the_session_wait(tmp_path):
    predictor, raw = translation_line()
    app = Application(tmp_path / "a.sqlite", predictor)
    assert import_tasks(app, [raw], RecordedCheck(), RecordedCheck()) == {"imported": 1, "authored": 0}
    client = TestClient(create_app(app, SECRET), headers={"Authorization": "Bearer " + SECRET})
    assert client.get(f"/sessions/{session(client, 'translate_uk_de')}/next").status_code == 204
    assert jobs(app) == {}


def test_reimporting_a_revision_with_another_author_is_refused(fresh):
    app, client, entries = fresh
    first = line(entries["praesens_form"], "deepseek-flash")
    import_tasks(app, [first], RecordedCheck(), RecordedCheck())
    other = line(entries["noun_gender"], "deepseek-flash")
    with pytest.raises(ValueError, match="author_conflict"):
        import_tasks(app, [other, line(entries["praesens_form"], "gpt-6.1-sol")], RecordedCheck(), RecordedCheck())
    # Nothing of the refused file was kept, and the first declaration still decides.
    assert len(stored(app)) == 1
    with app.store().connection() as db:
        assert [tuple(r) for r in db.execute("SELECT author FROM app_item_authors")] == [("deepseek-flash",)]
    assert import_tasks(app, [first], RecordedCheck(), RecordedCheck()) == {"imported": 1, "authored": 1}
