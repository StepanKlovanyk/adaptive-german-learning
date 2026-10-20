"""Pending-content refresh is navigation, never a replay of an old mutation."""

import pytest
from playwright.sync_api import expect

from tests.e2e.test_browser_ui import _wait_held, browser_app

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("transition", ["report", "acknowledge"])
def test_browser_pending_refresh_only_requests_current_status(browser_app, transition):
    b, page = browser_app, browser_app.page
    b.login()
    sid = b.scoped("praeteritum_strong")
    page.locator("#answer").fill("fahre")
    page.locator("#submit-btn").click()
    expect(page.locator("#feedback-title")).to_have_text("Неправильно")
    if transition == "report":
        page.locator("#flag-btn").click()
        page.locator("#flag-reason").fill("Перевірте контекст завдання")
        page.locator("#flag-form button").click()
    else:
        # Exhaust the scoped bank after acknowledgement commits but before
        # the browser receives it and asks for the next item.
        b.hold_response = lambda path: path.endswith("/ack")
        page.locator("#continue-btn").click()
        _wait_held(b)
        with b.app.store().connection() as db:
            db.execute("UPDATE active_items SET status='quarantined'")
        b.release_responses()
    expect(page.locator("#content-title")).to_be_visible()
    before = b.app.store().events()
    with b.app.store().connection() as db:
        jobs = db.execute("SELECT COUNT(*) FROM app_content_jobs").fetchone()[0]
    for _ in range(2):
        b.requests.clear()
        page.locator("#retry-btn").click()
        expect(page.locator("#content-title")).to_be_visible()
        expect(page.locator("#error-title")).to_have_count(0)
        assert [(m, p) for m, p, _ in b.requests] == [
            ("GET", "/sessions/" + sid),
            ("GET", "/sessions/" + sid + "/next"),
            ("GET", "/readiness"),
        ]
        assert b.app.store().events() == before
        with b.app.store().connection() as db:
            assert db.execute("SELECT COUNT(*) FROM app_content_jobs").fetchone()[0] == jobs
    assert b.app.store().verify_replay()["equal"]
