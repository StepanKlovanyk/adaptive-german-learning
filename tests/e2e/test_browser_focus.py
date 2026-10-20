"""Focus validation uses the parser's code-point limit before any request."""

import json

import pytest
from playwright.sync_api import expect

from tests.e2e.test_browser_ui import _posts, browser_app

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("character", ["x", "😀"], ids=["ascii", "astral"])
@pytest.mark.parametrize("situation", [None, "Arzt"])
def test_browser_focus_limit_is_local_and_counts_composed_code_points(
    browser_app, character, situation
):
    b, page = browser_app, browser_app.page
    b.login()
    if situation:
        page.get_by_role("button", name=situation, exact=True).click()
    # The selected situation and its separator belong to the same parser input.
    limit = 1000 - (len(situation) + 1 if situation else 0)
    field = page.locator("#focus-input")
    field.fill(character * (limit + 1))
    b.requests.clear()
    page.locator("#start-btn").click()
    expect(page.locator("#focus-error")).to_have_text(
        "Запит задовгий: не більше 1000 символів."
    )
    expect(field).to_be_focused()
    expect(field).to_have_attribute("aria-invalid", "true")
    expect(field).to_have_attribute("aria-describedby", "focus-hint focus-error")
    expect(page.locator("#focus-hint")).to_be_visible()
    assert _posts(b, "/scope/parse") == _posts(b, "/sessions") == []
    assert b.requests == []
    # Editing in place clears the error without losing the hint or rejecting
    # valid astral characters merely because UTF-16 uses two code units each.
    # Padding remains within the raw input boundary; arbitrary unknown text
    # beside a known skill must now be corrected rather than silently dropped.
    valid = " " * (limit - len("partizip_ii")) + "partizip_ii"
    field.fill(valid)
    expect(page.locator("#focus-error")).to_have_count(0)
    expect(field).not_to_have_attribute("aria-invalid", "true")
    expect(field).to_have_attribute("aria-describedby", "focus-hint")
    field.press("Enter")
    expect(page.locator("#start-title")).to_have_count(0)
    expect(page.locator("#error-title")).to_have_count(0)
    posted = _posts(b, "/scope/parse")
    assert len(posted) == len(_posts(b, "/sessions")) == 1
    text = json.loads(posted[0][2])["text"]
    assert len(text) == 1000
    assert text == valid + (" " + situation if situation else "")
