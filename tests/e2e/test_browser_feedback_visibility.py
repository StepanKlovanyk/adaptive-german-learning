"""Initial narrow feedback keeps the verdict and answer comparison in view."""

import json
import os
from pathlib import Path

import pytest
from playwright.sync_api import expect

from tests.e2e.test_browser_ui import browser_app

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("browser_app", [(320, 740)], indirect=True, ids=["320px"])
def test_browser_feedback_initial_view_and_reload_keep_key_visible(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    b.scoped("praeteritum_strong")
    page.locator("#answer").fill("fahre")
    page.locator("#submit-btn").click()
    for reloaded in (False, True):
        if reloaded:
            b.restart()
            page.reload()
        expect(page.locator("#feedback-title")).to_have_text("Неправильно")
        expect(page.locator("#continue-btn")).to_be_focused()
        geometry = page.evaluate("""() => ({width: innerWidth, height: innerHeight, scrollY,
            verdict: document.getElementById('feedback-title').getBoundingClientRect().toJSON(),
            compare: document.querySelector('.compare').getBoundingClientRect().toJSON()})""")
        assert geometry["verdict"]["top"] >= 0, geometry
        assert geometry["compare"]["bottom"] <= geometry["height"], geometry
        if os.environ.get("UI_SCREENSHOT_DIR"):
            name = "feedback-reloaded-320" if reloaded else "feedback-initial-320"
            root = Path(os.environ["UI_SCREENSHOT_DIR"])
            root.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(root / (name + ".png")))
            (root / (name + ".json")).write_text(json.dumps(geometry, indent=2), encoding="utf-8")
    page.keyboard.press("Enter")
    expect(page.locator("#summary-title")).to_be_visible()
    assert len(b.app.store().events()) == 2
