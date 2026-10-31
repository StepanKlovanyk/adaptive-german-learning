"""Stacked lexical tasks in the browser: two controls in one exercise, choice and typing, keyboard, per-slot feedback."""
import json
import time

import pytest
from fastapi.testclient import TestClient
from playwright.sync_api import expect, sync_playwright

from delearn.api.http import create_app
from tests.e2e.support import SECRET, bundle_stacked
from tests.e2e.test_browser_ui import BrowserApp
from tests.e2e.test_stacked_tasks import ATTACHED, MEANING, SLOTS, answers, serve

pytestmark = pytest.mark.e2e


class WallClock:
    """The server of a browser test runs on real time, so the setup answers must too."""

    def advance(self, ms=0):
        return time.time_ns() // 1_000_000


@pytest.fixture(params=[(1440, 900), (390, 844)], ids=["desktop", "mobile"])
def stacked_app(tmp_path, request):
    with sync_playwright() as p:
        browser = p.chromium.launch()
        context = browser.new_context(viewport={"width": request.param[0], "height": request.param[1]})
        bank = bundle_stacked()
        app = BrowserApp(tmp_path, context.new_page(), source=lambda: (*bank, None), policy="learning_state_v2")
        app.bank = bank[0]
        yield app
        assert app.errors == []
        browser.close()
        app.client.close()


def open_task(b, shape, fmt):
    """Log in and open a presentation of the two-slot task that the server has issued for the session."""
    client = TestClient(create_app(b.app, SECRET), headers={"Authorization": "Bearer " + SECRET})
    sid, exercise = serve(client, SLOTS[shape], [MEANING[shape], ATTACHED[shape]], fmt, clock=WallClock(), elapsed_ms=1)
    b.login()
    b.page.add_init_script(
        "if (!sessionStorage.getItem('seed-" + sid + "')) {"
        "localStorage.setItem('delearn-local-action-v1', JSON.stringify(" + json.dumps({"sessionId": sid}) + "));"
        "sessionStorage.setItem('seed-" + sid + "', '1'); }"
    )
    b.page.goto("http://localhost/?session=" + sid + "#/exercise")
    expect(b.page.locator(".slot")).to_have_count(2)
    return exercise


def fill_in(page, exercise, values):
    for slot in exercise["slots"]:
        for control in slot["controls"]:
            value = values[control["control_id"]]
            if control["options"] is None:
                page.locator(f'input[data-control="{control["control_id"]}"]').fill(value)
            else:
                page.locator(f'.option[data-control="{control["control_id"]}"][data-option="{value}"]').click()


@pytest.mark.parametrize("shape", ["article", "frame"])
@pytest.mark.parametrize("fmt", ["multiple_choice", "type_form"])
def test_two_slot_task_is_answered_in_one_exercise(stacked_app, shape, fmt):
    b, page = stacked_app, stacked_app.page
    exercise = open_task(b, shape, fmt)
    expect(page.locator(".gap--n")).to_have_count(2)
    expect(page.locator(".prompt")).not_to_contain_text("{")
    expect(page.locator("#submit-btn")).to_be_visible()
    if fmt == "multiple_choice":
        # Not sendable until every list has an answer.
        expect(page.locator("#submit-btn")).to_be_disabled()
        expect(page.locator(".options")).not_to_have_count(0)
    else:
        expect(page.locator("input.input")).to_have_count(2)
    shown = page.content()
    assert not [w for w in ("de:", "st-", "certificate", "canonical") if w in shown]
    b.snap(f"stacked-{shape}-{fmt}")
    fill_in(page, exercise, answers(b.bank, exercise))
    expect(page.locator("#submit-btn")).to_be_enabled()
    b.snap(f"stacked-{shape}-{fmt}-filled")
    page.locator("#submit-btn").click()
    expect(page.locator("#feedback-title")).to_have_text("Правильно")
    expect(page.locator(".slot-result--ok")).to_have_count(2)
    expect(page.locator(".prompt ins")).to_have_count(2)
    expect(page.locator(".skill-update")).to_have_count(0)
    b.snap(f"stacked-{shape}-{fmt}-feedback")
    page.locator("#continue-btn").click()
    expect(page.locator("#continue-btn")).not_to_be_attached()
    assert b.app.store().verify_replay()["equal"]


@pytest.mark.parametrize("fmt", ["multiple_choice", "type_form"])
def test_wrong_first_slot_leaves_the_second_unrated(stacked_app, fmt):
    b, page = stacked_app, stacked_app.page
    exercise = open_task(b, "article", fmt)
    fill_in(page, exercise, answers(b.bank, exercise, wrong=("meaning",)))
    page.keyboard.press("Enter") if fmt == "type_form" else page.locator("#submit-btn").click()
    expect(page.locator("#feedback-title")).to_have_text("Неправильно")
    expect(page.locator(".slot-result--error")).to_have_count(1)
    expect(page.locator(".slot-result--neutral")).to_have_count(1)
    expect(page.locator(".slot-result--neutral")).to_contain_text("Не оцінювалося")
    expect(page.locator(".prompt del")).to_have_count(1)
    b.snap(f"stacked-wrong-{fmt}-feedback")
    page.locator("#continue-btn").click()
    assert b.app.store().verify_replay()["equal"]


def test_dont_know_and_blank_typed_value(stacked_app):
    b, page = stacked_app, stacked_app.page
    open_task(b, "frame", "type_form")
    page.locator("input.input").first.fill("   ")
    page.locator("#submit-btn").click()
    expect(page.locator("#answer-error")).to_have_text("Спершу введіть відповідь.")
    page.locator("#dont-know").click()
    expect(page.locator("#feedback-title")).to_contain_text("Ви обрали «Не знаю»")
    expect(page.locator(".slot-result")).to_have_count(2)
    page.locator("#continue-btn").click()
    assert b.app.store().verify_replay()["equal"]


def test_choice_controls_work_from_the_keyboard(stacked_app):
    b, page = stacked_app, stacked_app.page
    exercise = open_task(b, "article", "multiple_choice")
    groups = page.locator('[role="radiogroup"]')
    first = groups.first.locator(".option").first
    first.focus()
    page.keyboard.press("2")
    expect(groups.first.locator(".option").nth(1)).to_have_attribute("aria-checked", "true")
    expect(groups.first.locator(".option").nth(1)).to_be_focused()
    page.keyboard.press("ArrowDown")
    assert groups.first.locator('.option[aria-checked="true"]').count() == 1
    # Tab leaves the list: the next control is reachable without a pointer.
    page.keyboard.press("Tab")
    assert page.evaluate("document.activeElement.closest('[role=radiogroup]') !== null")
    assert page.evaluate("document.activeElement.closest('[role=radiogroup]') !== document.querySelector('[role=radiogroup]')")
    for slot in exercise["slots"]:
        for control in slot["controls"]:
            page.locator(f'.option[data-control="{control["control_id"]}"]').first.click()
    page.keyboard.press("Enter")
    expect(page.locator("#feedback-title")).to_be_visible()


def test_character_button_clears_the_blank_error(stacked_app):
    b, page = stacked_app, stacked_app.page
    open_task(b, "frame", "type_form")
    page.locator("input.input").first.fill("   ")
    page.locator("#submit-btn").click()
    expect(page.locator("#answer-error")).to_have_text("Спершу введіть відповідь.")
    page.locator(".char").first.click()
    expect(page.locator("#answer-error")).to_have_count(0)
    assert page.locator("input.input").first.get_attribute("aria-invalid") is None
