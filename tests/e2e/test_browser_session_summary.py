"""Session summaries distinguish actual activity, budget and selection stops."""

import json

import pytest
from playwright.sync_api import expect

from tests.e2e.support import ack, session, setup, submit
from tests.e2e.test_browser_ui import browser_app

pytestmark = pytest.mark.e2e


def test_summary_exposes_recorded_active_time_and_end_reason(tmp_path):
    app, client, clock, _ = setup(tmp_path / "summary.sqlite")
    sid = session(client, "partizip_ii")
    item = client.get("/sessions/" + sid + "/next").json()
    response, _ = submit(client, clock, item, raw="gemacht")
    assert response.status_code == 200
    assert ack(client, clock, response.json()).status_code == 200
    assert client.get("/sessions/" + sid + "/next").status_code == 204
    summary = client.get("/sessions/" + sid + "/summary").json()
    assert summary["active_seconds"] == 2
    assert summary["budget_seconds"] == 600
    assert summary["reason"] == "no_eligible_item"
    assert summary["items_done"] == 1
    assert app.store().verify_replay()["equal"]


@pytest.mark.parametrize("empty", [False, True], ids=["early", "empty"])
def test_browser_stopped_summary_explains_actual_time_and_next_step(browser_app, empty):
    b, page = browser_app, browser_app.page
    b.login()
    if empty:
        # This valid API budget is shorter than the fixture's feasible action;
        # the real scheduler stops without a mocked decision or policy change.
        sid = b.scoped("partizip_ii", budget=30)
        expect(page.locator("#summary-title")).to_have_text("Сесія без завдань")
    else:
        sid = b.scoped("partizip_ii")
        page.locator("#answer").fill("gemacht")
        page.locator("#submit-btn").click()
        expect(page.locator("#feedback-title")).to_have_text("Правильно")
        page.locator("#continue-btn").click()
        expect(page.locator("#summary-title")).to_have_text("Сесію завершено")
    with b.app.store().connection() as db:
        row = db.execute("SELECT body,reason FROM app_sessions WHERE session_id=?", (sid,)).fetchone()
    saved = json.loads(row[0])
    assert row[1] == "no_eligible_item"
    active = int(saved["accounted_active_seconds"])
    budget = "0,5" if empty else "10"
    expect(page.locator("#summary-time")).to_have_text(
        f"Активний час — {active // 60} хв {active % 60} с. Обраний бюджет — {budget} хв."
    )
    expect(page.locator("#summary-reason")).to_contain_text("немає завдання")
    expect(page.locator("#summary-reason")).to_contain_text("прогнозованої користі")
    expect(page.locator("#summary-reason")).to_contain_text("іншу навичку")
    expect(page.locator("#summary-reason")).to_contain_text("пізніше")
    expect(page.locator("#summary-reason")).to_contain_text("не означає, що банк порожній")
    b.snap("summary-stop-empty" if empty else "summary-stop-early")
    page.locator("#new-session").click()
    expect(page.locator("#start-title")).to_be_visible()
    expect(page.locator("#scope-toggle")).to_have_attribute("aria-expanded", "true" if empty else "false")
    assert b.app.store().verify_replay()["equal"]
