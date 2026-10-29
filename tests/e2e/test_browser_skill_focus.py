"""The focus parser and start form share the progress screen's skill catalog."""

import json

import pytest
from playwright.sync_api import expect

from delearn.api.models import KIND_LABELS, SKILL_LABELS
from tests.e2e.support import setup
from tests.e2e.test_browser_ui import _posts, _session_rows, browser_app

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("skill,label", KIND_LABELS.items())
def test_scope_parser_accepts_displayed_skill_labels(tmp_path, skill, label):
    app, client, _, _ = setup(tmp_path / "labels.sqlite")
    for text in (label, "  " + " \t ".join(label.upper().split()) + "  "):
        response = client.post("/scope/parse", json={"text": text})
        assert response.status_code == 200
        parsed = response.json()
        assert parsed["skills"] == [skill]
        assert not parsed["unresolved"]
        assert parsed["skill_labels"] == KIND_LABELS
    assert app.store().events() == []


def test_browser_copied_progress_skill_label_starts_matching_focus(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    b.scoped("noun_gender")
    page.locator("#answer").fill("der")
    page.locator("#submit-btn").click()
    expect(page.locator("#feedback-title")).to_have_text("Правильно")
    page.locator("#continue-btn").click()
    expect(page.locator("#summary-title")).to_be_visible()
    page.get_by_role("link", name="Прогрес", exact=True).click()
    label = page.locator(".skill-name").filter(has_text=SKILL_LABELS["prep_case"]).inner_text()
    page.get_by_role("link", name="Сесія", exact=True).click()
    expect(page.locator("#start-title")).to_be_visible()
    page.locator("#focus-input").fill("  " + "   ".join(label.upper().split()) + "  ")
    b.requests.clear()
    page.locator("#start-btn").click()
    expect(page.locator(".prompt")).to_be_visible()
    created = _posts(b, "/sessions")
    assert len(created) == 1
    assert json.loads(created[0][2])["skills"] == ["prep_case"]
    expect(page.locator(".tag").filter(has_text=label)).to_be_visible()


def test_browser_unresolved_focus_requires_correction_or_clearing(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    before = _session_rows(b)
    field = page.locator("#focus-input")
    field.fill("невідома навичка")
    page.locator("#start-btn").click()
    expect(page.locator("#focus-error")).to_contain_text("Запит не розпізнано")
    for label in SKILL_LABELS.values():
        expect(page.locator("#focus-error")).to_contain_text(label)
    expect(field).to_be_focused()
    expect(field).to_have_attribute("aria-invalid", "true")
    expect(field).to_have_attribute("aria-describedby", "focus-hint focus-error")
    expect(page.locator("#focus-hint")).to_contain_text("виправити або очистити")
    assert _posts(b, "/sessions") == []
    assert _session_rows(b) == before
    assert b.app.store().events() == []
    field.fill("")
    expect(page.locator("#focus-error")).to_have_count(0)
    expect(field).to_have_attribute("aria-describedby", "focus-hint")
    field.press("Enter")
    expect(page.locator(".prompt")).to_be_visible()
    assert len(_posts(b, "/sessions")) == 1
    assert _session_rows(b) == before + 1
