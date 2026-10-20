"""Mixed focus is either preserved or explicitly corrected before starting."""

import json

import pytest
from playwright.sync_api import expect

from tests.e2e.test_browser_ui import _posts, _session_rows, browser_app

pytestmark = pytest.mark.e2e


def test_browser_mixed_focus_keeps_skill_and_topic(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    page.locator("#focus-input").fill("Jobcenter, more Passiv")
    page.locator("#start-btn").click()
    expect(page.locator("#content-title")).to_be_visible()
    posted = _posts(b, "/sessions")
    assert len(posted) == 1
    scope = json.loads(posted[0][2])
    assert scope["topics"] == ["work"] and scope["skills"] == ["passive_aux"]


def test_browser_partial_focus_requires_correction(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    before = _session_rows(b)
    page.locator("#focus-input").fill("Jobcenter, more Konjunktiv II")
    page.locator("#start-btn").click()
    expect(page.locator("#focus-error")).to_contain_text("Konjunktiv II")
    expect(page.locator("#focus-input")).to_be_focused()
    assert _posts(b, "/sessions") == [] and _session_rows(b) == before
    page.locator("#focus-input").fill("Jobcenter, more Passiv")
    page.locator("#start-btn").click()
    expect(page.locator("#content-title")).to_be_visible()
    assert len(_posts(b, "/sessions")) == 1


@pytest.mark.parametrize("browser_app", [(320, 740)], indirect=True, ids=["320px"])
def test_browser_long_unknown_fragment_wraps_without_creating_session(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    prefix = "Jobcenter, "
    unknown = "x" * (1000 - len(prefix))
    page.locator("#focus-input").fill(prefix + unknown)
    page.locator("#start-btn").click()
    expect(page.locator("#focus-error")).to_contain_text(unknown)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert _posts(b, "/sessions") == []
