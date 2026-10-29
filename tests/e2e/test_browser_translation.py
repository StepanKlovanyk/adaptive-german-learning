"""Translation tasks in the browser: languages of the prompt and field, no skill ledger, no answer before submitting."""

import pytest
from playwright.sync_api import expect, sync_playwright

from tests.e2e.support import bundle_with_translation
from tests.e2e.test_browser_ui import BrowserApp

pytestmark = pytest.mark.e2e


@pytest.fixture(params=[(1440, 900), (390, 844)], ids=["desktop", "mobile"])
def translation_app(tmp_path, request):
    with sync_playwright() as p:
        browser = p.chromium.launch()
        context = browser.new_context(viewport={"width": request.param[0], "height": request.param[1]})
        app = BrowserApp(tmp_path, context.new_page(), source=bundle_with_translation)
        yield app
        assert app.errors == []
        browser.close()
        app.client.close()


def stored_item(page):
    return page.evaluate("JSON.parse(localStorage.getItem('delearn-local-action-v1')).item")


def test_german_answer_to_a_ukrainian_prompt(translation_app):
    b, page = translation_app, translation_app.page
    b.login()
    b.scoped("translate_uk_de")
    expect(page.locator("#answer")).to_be_visible()
    item = stored_item(page)
    entry = next(e for e in bundle_with_translation()[0].entries if e.exercise.exercise_id == item["exercise_id"])
    display = entry.material.translation.display
    assert display not in page.content() and entry.item.answer_key.canonical_answer not in page.content()
    expect(page.locator("#instruction")).to_contain_text("Введіть німецьк")
    expect(page.locator(".prompt")).to_have_attribute("lang", "uk")
    expect(page.locator("#answer")).to_have_attribute("lang", "de")
    expect(page.locator(".char")).to_have_count(4)
    b.snap("translation-uk-de")
    # A typed article is ignored for scoring.
    page.locator("#answer").fill(display)
    page.keyboard.press("Enter")
    expect(page.locator("#feedback-title")).to_have_text("Правильно")
    expect(page.locator(".skill-update")).to_have_count(0)
    expect(page.locator(".prompt")).to_have_attribute("lang", "uk")
    expect(page.locator(".prompt ins")).to_have_attribute("lang", "de")
    expect(page.locator(".prompt ins")).to_have_text(display)
    b.snap("translation-uk-de-feedback")
    page.locator("#continue-btn").click()
    expect(page.locator("#continue-btn")).not_to_be_attached()
    assert len(b.app.store().events()) == 2
    assert b.app.store().verify_replay()["equal"]


def test_ukrainian_answer_to_a_german_prompt(translation_app):
    b, page = translation_app, translation_app.page
    b.login()
    b.scoped("translate_de_uk")
    expect(page.locator("#answer")).to_be_visible()
    expect(page.locator("#instruction")).to_have_text("Введіть український переклад.")
    expect(page.locator(".prompt")).to_have_attribute("lang", "de")
    expect(page.locator("#answer")).to_have_attribute("lang", "uk")
    expect(page.locator(".char")).to_have_count(0)
    expect(page.locator(".hint")).not_to_contain_text("Підказка")
    b.snap("translation-de-uk")
    page.locator("#answer").fill("нісенітниця")
    page.keyboard.press("Enter")
    expect(page.locator("#feedback-title")).to_have_text("Не зараховано")
    expect(page.locator(".note--verdict")).to_have_text("Відповідь не збігається зі словниковим перекладом.")
    expect(page.locator(".compare")).to_contain_text("Правильна відповідь")
    expect(page.locator(".skill-update")).to_have_count(0)
    b.snap("translation-de-uk-feedback")
    page.locator("#continue-btn").click()
    expect(page.locator("#continue-btn")).not_to_be_attached()
    expect(page.locator("#answer")).to_be_visible()
    page.locator("#answer").fill("   ")
    page.keyboard.press("Enter")
    expect(page.locator("#answer-error")).to_have_text("Спершу введіть відповідь.")
