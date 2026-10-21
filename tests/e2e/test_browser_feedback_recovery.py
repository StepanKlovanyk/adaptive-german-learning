"""Recovered feedback retains reporting when its local exercise is unavailable."""

import json

import pytest
from playwright.sync_api import expect

from tests.e2e.test_browser_ui import _posts, browser_app

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("item_state", ["missing", "damaged"])
def test_recovered_feedback_reports_without_local_item(browser_app, item_state):
    b, page = browser_app, browser_app.page
    b.login()
    sid = b.scoped("partizip_ii")
    page.locator("#answer").fill(b.surfaces["partizip_ii"][0])
    saved = page.evaluate("JSON.parse(localStorage.getItem('delearn-local-action-v1'))")
    page.locator("#submit-btn").click()
    expect(page.locator("#feedback-title")).to_have_text("Правильно")
    before = b.app.store().events()
    page.add_init_script("""
        if (!sessionStorage.getItem('discard-item-once')) {
            sessionStorage.setItem('discard-item-once', '1');
            const record = JSON.parse(localStorage.getItem('delearn-local-action-v1'));
            REPLACE_ITEM
            localStorage.setItem('delearn-local-action-v1', JSON.stringify(record));
        }
    """.replace("REPLACE_ITEM", "delete record.item;" if item_state == "missing"
                else "record.item = { revision: 'invalid' };"))
    page.reload()
    expect(page.locator("#feedback-title")).to_have_text("Правильно")
    recovered = page.evaluate("JSON.parse(localStorage.getItem('delearn-local-action-v1'))")
    assert recovered["pending"]["body"]["exercise_revision"] == saved["item"]["revision"]
    page.locator("#flag-btn").click()
    page.locator("#flag-reason").fill("Перевірте контекст завдання")
    page.locator("#flag-form button").click()
    expect(page.locator("#content-title")).to_be_visible()
    expect(page.locator("#error-title")).to_have_count(0)
    path = "/bank/" + saved["item"]["exercise_id"] + "/flag"
    posts = _posts(b, path)
    assert len(posts) == 1
    assert json.loads(posts[0][2]) == {
        "revision": saved["item"]["revision"],
        "reason": "Перевірте контекст завдання",
        "void_evidence": False,
    }
    assert any(p == path and status == 200 for p, status, _ in b.responses)
    assert b.app.session_status(sid)["pending_feedback"] is None
    assert b.app.store().events() == before
    assert b.app.store().verify_replay()["equal"]
