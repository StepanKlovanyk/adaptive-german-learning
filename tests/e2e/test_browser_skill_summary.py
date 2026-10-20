"""Skill summaries compare session boundaries, not individual answer deltas."""

import pytest
from fastapi.testclient import TestClient
from playwright.sync_api import expect

from delearn.api.http import create_app
from delearn.api.models import BankBundle, BankEntry
from delearn.api.service import Application
from delearn.knowledge.pfa import propensity
from delearn.learning.predictor import FrozenHLR
from delearn.repro import digest
from tests.diagnosis_cases import all_tasks
from tests.e2e.support import SECRET, ack, session, setup, submit
from tests.e2e.test_browser_ui import browser_app
from tests.e2e.test_integration_edges import custom_app

pytestmark = pytest.mark.e2e


def _install_summary_bank(b, tmp_path):
    entries, encodings, answers = [], [], {}
    tasks = all_tasks()
    for index, task in enumerate([*tasks["noun_gender"][:2], tasks["praeteritum_strong"][0]]):
        key, lexicon, good, _ = task
        authored, client, _ = custom_app(tmp_path / str(index), key, lexicon)
        with authored.store().connection() as db:
            for item, exercise, material in authored.inventory(db):
                entries.append(BankEntry(item=item, exercise=exercise, material=material))
        encodings.extend(authored.predictor.encodings.values())
        answers[key.exercise_id] = good
        client.close()
    b.client.close()
    b.predictor = FrozenHLR(
        ("bias", "unit_success", "unit_failure"), (0.0, 1.0, -0.5),
        encodings, model_sha256=digest("authored-summary-bank"),
    )
    b.app = Application(tmp_path / "summary-browser.sqlite", b.predictor)
    b.app.import_bank(BankBundle(entries=entries))
    b.client = TestClient(create_app(b.app, SECRET), base_url="http://localhost")
    return answers


@pytest.mark.parametrize("legacy", [False, True], ids=["boundary-receipts", "historical-prefixes"])
@pytest.mark.parametrize("mixed", [False, True], ids=["strengthened", "weakened"])
def test_browser_summary_has_one_boundary_row_per_skill_and_no_rounded_equals(browser_app, tmp_path, monkeypatch, mixed, legacy):
    if legacy:
        # Simulate the old writer, without deleting or changing append-only evidence.
        monkeypatch.setattr("delearn.api.service.save_skill_boundary", lambda *args: None)
    b, page = browser_app, browser_app.page
    answers = _install_summary_bank(b, tmp_path)
    b.login()
    # Give the verb skill prior evidence, so a later unscored response has a
    # tiny passive decay that must not appear as an unchanged rounded row.
    b.scoped("praeteritum_strong")
    page.locator("#answer").fill("fuhr")
    page.locator("#submit-btn").click()
    expect(page.locator("#feedback-title")).to_have_text("Правильно")
    page.locator("#continue-btn").click()
    expect(page.locator("#summary-title")).to_be_visible()
    b.scoped(None)
    seen = []
    for _ in range(4):
        expect(page.locator("#answer")).to_be_visible()
        item = page.evaluate("JSON.parse(localStorage.getItem('delearn-local-action-v1')).item")
        seen.append(item["skill"]["id"])
        answer = "???" if item["skill"]["id"] == "praeteritum_strong" else answers[item["exercise_id"]]
        if mixed and item["skill"]["id"] == "noun_gender" and seen.count("noun_gender") == 2:
            answer = "die"
        page.locator("#answer").fill(answer)
        page.locator("#submit-btn").click()
        expect(page.locator("#feedback-title")).to_be_visible()
        page.locator("#continue-btn").click()
        page.wait_for_function("() => document.querySelector('#answer, #summary-title') !== null")
        if page.locator("#summary-title").count():
            break
    assert sorted(seen) == ["noun_gender", "noun_gender", "praeteritum_strong"]
    expect(page.locator("#summary-title")).to_be_visible()
    expect(page.locator(".delta-list li")).to_have_count(1)
    expect(page.locator(".delta-list li")).to_contain_text("Рід іменника")
    expected = "0,60 → 0,55" if mixed else "0,60 → 0,73"
    expect(page.locator(".delta")).to_have_text(expected)
    b.snap("summary-skill-boundaries")
    before = b.app.store().events()
    b.restart()
    page.reload()
    expect(page.locator(".delta-list li")).to_have_count(1)
    expect(page.locator(".delta")).to_have_text(expected)
    assert b.app.store().events() == before
    assert b.app.store().verify_replay()["equal"]


@pytest.mark.parametrize("legacy", [False, True], ids=["boundary-receipts", "historical-prefixes"])
def test_summary_uses_end_boundary_and_stays_frozen_after_later_learning(tmp_path, monkeypatch, legacy):
    if legacy:
        monkeypatch.setattr("delearn.api.service.save_skill_boundary", lambda *args: None)
    app, client, clock, _ = setup(tmp_path / "summary.sqlite")
    sid = session(client, "partizip_ii")
    item = client.get("/sessions/" + sid + "/next").json()
    response, _ = submit(client, clock, item, raw="gemacht")
    assert response.status_code == 200
    assert ack(client, clock, response.json()).status_code == 200
    # A delayed next request ends the session with genuine passive decay.
    clock.advance(3 * 86400 * 1000)
    assert client.get("/sessions/" + sid + "/next").status_code == 204
    with app.store().connection() as db:
        cp = app.store().learning_checkpoint(db)
    skill = next(s for s in cp.model.skills if s.skill == "partizip_ii")
    # Old terminal decisions lack a polling timestamp: use their final known
    # checkpoint/activity boundary, not an invented time or today's state.
    expected = propensity(skill, cp.effective_at_ms if legacy else clock())
    summary = client.get("/sessions/" + sid + "/summary").json()
    assert len(summary["strengthened"]) == 1
    assert summary["strengthened"][0]["before"] == pytest.approx(0.6)
    assert summary["strengthened"][0]["after"] == expected
    other = session(client, "partizip_ii")
    exercise = client.get("/sessions/" + other + "/next").json()
    result, _ = submit(client, clock, exercise, raw="machen", key="later-answer")
    assert result.status_code == 200
    clock.advance(86400 * 1000)
    assert client.get("/sessions/" + sid + "/summary").json() == summary
    clock.advance(8 * 86400 * 1000)
    expired = client.get("/sessions/" + sid + "/summary").json()
    assert expired["strengthened"] == summary["strengthened"]
    assert expired["weakened"] == summary["weakened"]
    assert app.store().verify_replay()["equal"]
