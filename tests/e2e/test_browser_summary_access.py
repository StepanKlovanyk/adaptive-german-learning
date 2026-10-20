"""Viewing an ordinary active summary never closes or acknowledges the action."""

import pytest
from playwright.sync_api import expect

from tests.e2e.test_browser_ui import browser_app

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("browser_app", [(320, 740)], indirect=True, ids=["320px"])
@pytest.mark.parametrize("feedback", [False, True], ids=["exercise", "feedback"])
def test_browser_visible_summary_preserves_active_action(browser_app, feedback):
    b, page = browser_app, browser_app.page
    b.login()
    sid = b.scoped("praeteritum_strong")
    expect(page.locator("#answer")).to_be_visible()
    if feedback:
        page.locator("#answer").fill("fahre")
        page.locator("#submit-btn").click()
        expect(page.locator("#feedback-title")).to_have_text("Неправильно")
    before = b.app.session_status(sid)
    events = b.app.store().events()
    link = page.get_by_role("link", name="Переглянути підсумок", exact=True)
    expect(link).to_be_visible()
    link.scroll_into_view_if_needed()
    b.snap("summary-access-feedback-320" if feedback else "summary-access-exercise-320")
    link.click()
    expect(page.locator("#summary-title")).to_have_text("Підсумок сесії")
    assert b.app.session_status(sid) == before
    assert before["status"] == "active"
    assert b.app.store().events() == events
    b.snap("active-summary-feedback-320" if feedback else "active-summary-exercise-320")
