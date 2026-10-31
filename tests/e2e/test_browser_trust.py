"""Unjudged content in the browser: marked when the operator serves it, held back otherwise, gone once reported."""

import pytest
from playwright.sync_api import expect, sync_playwright

from delearn.api.models import BankBundle
from delearn.storage.database import transaction
from delearn.trust.standing import declare_author
from tests.e2e.support import bundle
from tests.e2e.test_browser_ui import BrowserApp
from tests.trust_support import unjudged

pytestmark = pytest.mark.e2e

SKILL = "praesens_form"


def source():
    """The fixture bank with one model-written task whose author is not stated, so no judge may certify it."""
    bank, predictor, surfaces = bundle()
    entries = [unjudged(e) if e.item.target_skill == SKILL else e for e in bank.entries]
    return BankBundle(entries=entries), predictor, surfaces


@pytest.fixture(params=[(1440, 900), (390, 844)], ids=["desktop", "mobile"])
def trust_app(tmp_path, request):
    with sync_playwright() as p:
        browser = p.chromium.launch()
        context = browser.new_context(viewport={"width": request.param[0], "height": request.param[1]})
        app = BrowserApp(tmp_path, context.new_page(), source=source)
        # The model that wrote the task is stated, so a judge of another family could certify it.
        with app.app.store().connection() as db, transaction(db):
            for entry in source()[0].entries:
                if entry.item.target_skill == SKILL:
                    declare_author(db, entry.item.item_id, entry.item.revision, "deepseek-flash")
        yield app
        assert app.errors == []
        browser.close()
        app.client.close()


def test_an_unjudged_task_is_marked_on_the_task_and_its_feedback(trust_app):
    b, page = trust_app, trust_app.page
    b.app.serve_unjudged = True
    b.login()
    b.scoped(SKILL)
    expect(page.locator("#answer")).to_be_visible()
    expect(page.locator("#unjudged-badge")).to_have_text("Без незалежної перевірки")
    page.locator("#answer").fill(b.surfaces[SKILL][0])
    page.locator("#submit-btn").click()
    expect(page.locator("#feedback-title")).to_be_visible()
    expect(page.locator("#unjudged-badge")).to_be_visible()
    b.snap("unjudged-feedback")


def test_a_judged_task_carries_no_mark(trust_app):
    b, page = trust_app, trust_app.page
    b.app.serve_unjudged = True
    b.login()
    b.scoped("partizip_ii")
    expect(page.locator("#answer")).to_be_visible()
    expect(page.locator("#unjudged-badge")).to_have_count(0)


def test_with_the_flag_off_the_task_is_not_shown(trust_app):
    b, page = trust_app, trust_app.page
    b.login()
    b.scoped(SKILL)
    expect(page.locator("#content-title")).to_be_visible()
    expect(page.locator("#answer")).to_have_count(0)
    with b.app.store().connection() as db:
        assert db.execute("SELECT count(*) FROM presentations").fetchone()[0] == 0


def test_a_reported_unjudged_task_is_not_offered_again(trust_app):
    b, page = trust_app, trust_app.page
    b.app.serve_unjudged = True
    b.login()
    b.scoped(SKILL)
    expect(page.locator("#unjudged-badge")).to_be_visible()
    page.locator("#answer").fill(b.surfaces[SKILL][1])
    page.locator("#submit-btn").click()
    expect(page.locator("#feedback-title")).to_be_visible()
    page.locator("#flag-btn").click()
    page.locator("#flag-reason").fill("Перевірте контекст цього завдання")
    page.locator("#flag-form button").click()
    expect(page.locator("#content-title")).to_be_visible()
    with b.app.store().connection() as db:
        assert db.execute("SELECT status FROM active_items WHERE item_id=(SELECT item_id FROM app_flags)").fetchone()[0] == "quarantined"
    assert b.app.store().verify_replay()["equal"]
