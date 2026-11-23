"""Start screen closed-set content controls, disclosure, summary and persistence."""

import json

import pytest
from playwright.sync_api import expect

from delearn.api.models import BankBundle
from tests.e2e.support import bundle
from tests.e2e.test_browser_ui import _posts, browser_app
from tests.e2e.test_missing_content_scope import typed_revision

pytestmark = pytest.mark.e2e


def test_browser_start_default_sends_unrestricted_session(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    expect(page.locator('#start-form input[type="text"], #start-form input:not([type]), #start-form textarea')).to_have_count(0)
    expect(page.locator("#scope-toggle")).to_have_attribute("aria-expanded", "false")
    expect(page.locator("#scope-panel")).to_be_hidden()
    expect(page.locator("#scope-summary")).to_have_text(
        "10 хв · Теми: будь-які · Завдання: обирає система · Формат: авто"
    )
    b.requests.clear()
    page.locator("#start-btn").click()
    expect(page.locator(".prompt")).to_be_visible()
    assert _posts(b, "/scope/parse") == []
    posted = _posts(b, "/sessions")
    assert len(posted) == 1
    assert json.loads(posted[0][2]) == {
        "budget_seconds": 600,
        "topics": [],
        "skills": [],
        "format": "auto",
    }


def test_browser_start_offers_only_topics_with_tasks(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    page.locator("#scope-toggle").click()
    offered = page.locator(".chip[data-topic]:not([data-topic=''])").evaluate_all(
        "els => els.map(el => el.dataset.topic)"
    )
    assert sorted(offered) == sorted([
        "work", "housing", "shopping", "authorities", "health", "job_search",
        "education", "finance", "children", "media", "lessons", "mobility",
    ])
    for absent in ("general", "appointments", "travel"):
        expect(page.locator(f'.chip[data-topic="{absent}"]')).to_have_count(0)


def test_browser_start_controls_selection_hints_reset_and_keyboard(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    toggle = page.locator("#scope-toggle")
    panel = page.locator("#scope-panel")
    summary = page.locator("#scope-summary")
    hint = page.locator("#scope-hint")
    any_topic = page.locator('.chip[data-topic=""]')
    any_skill = page.locator('.chip[data-skill=""]')

    # Keyboard toggles the disclosure and keeps focus on the toggle button.
    toggle.focus()
    page.keyboard.press("Enter")
    expect(toggle).to_have_attribute("aria-expanded", "true")
    expect(panel).to_be_visible()
    expect(toggle).to_be_focused()
    b.snap("start-expanded")

    # Chips meet the 44px touch-target minimum.
    min_height = page.evaluate(
        "Math.min(...Array.from(document.querySelectorAll('.chip')).map(el => el.getBoundingClientRect().height))"
    )
    assert min_height >= 44

    # Space collapses and re-expands while keeping focus on the toggle.
    page.keyboard.press("Space")
    expect(toggle).to_have_attribute("aria-expanded", "false")
    expect(panel).to_be_hidden()
    expect(toggle).to_be_focused()
    page.keyboard.press("Space")
    expect(toggle).to_have_attribute("aria-expanded", "true")

    # Unrestricted hint is visible initially; narrowness hint is not.
    expect(hint).to_have_text(
        "Без обмежень система сама підбирає слабкі навички та повторення."
    )
    expect(any_topic).to_have_attribute("aria-pressed", "true")
    expect(any_skill).to_have_attribute("aria-pressed", "true")

    # Selecting topics unpresses "Будь-яка тема"; only topics does not show narrowness hint.
    work = page.locator('.chip[data-topic="work"]')
    housing = page.locator('.chip[data-topic="housing"]')
    work.focus()
    page.keyboard.press("Space")
    expect(work).to_have_attribute("aria-pressed", "true")
    expect(any_topic).to_have_attribute("aria-pressed", "false")
    expect(hint).to_be_hidden()

    # Unpressing the last topic re-presses "Будь-яка тема".
    work.click()
    expect(work).to_have_attribute("aria-pressed", "false")
    expect(any_topic).to_have_attribute("aria-pressed", "true")
    expect(hint).to_have_text(
        "Без обмежень система сама підбирає слабкі навички та повторення."
    )

    # Pressing "Будь-яка тема" clears multiple selected topics.
    work.click()
    housing.click()
    expect(work).to_have_attribute("aria-pressed", "true")
    expect(housing).to_have_attribute("aria-pressed", "true")
    any_topic.click()
    expect(any_topic).to_have_attribute("aria-pressed", "true")
    expect(work).to_have_attribute("aria-pressed", "false")
    expect(housing).to_have_attribute("aria-pressed", "false")

    # Selecting only a task type does not show the narrowness hint.
    partizip = page.locator('.chip[data-skill="partizip_ii"]')
    partizip.click()
    expect(any_skill).to_have_attribute("aria-pressed", "false")
    expect(partizip).to_have_attribute("aria-pressed", "true")
    expect(hint).to_be_hidden()

    # Selecting both a topic and a task type shows the narrowness hint.
    work.click()
    housing.click()
    expect(hint).to_be_visible()
    expect(hint).to_have_text(
        "Чим вужчий вибір, тим імовірніше, що матеріалу не знайдеться."
    )

    # Budget and format radios update the live summary line.
    page.locator('input[name="budget"][value="15"]').focus()
    page.keyboard.press("Space")
    page.locator('input[name="format"][value="auto"]').focus()
    page.keyboard.press("ArrowRight")
    expect(page.locator('input[name="format"][value="type_form"]')).to_be_checked()
    page.keyboard.press("ArrowRight")
    expect(page.locator('input[name="format"][value="multiple_choice"]')).to_be_checked()
    expect(summary).to_have_text(
        "15 хв · Теми: Робота, Житло · Завдання: Partizip II · Формат: лише вибір варіанта"
    )

    # Reset restores content defaults and keeps focus sensible.
    reset = page.locator("#reset-scope")
    reset.click()
    expect(reset).to_be_focused()
    expect(any_topic).to_have_attribute("aria-pressed", "true")
    expect(any_skill).to_have_attribute("aria-pressed", "true")
    expect(page.locator('input[name="format"][value="auto"]')).to_be_checked()
    expect(summary).to_have_text(
        "15 хв · Теми: будь-які · Завдання: обирає система · Формат: авто"
    )
    expect(hint).to_have_text(
        "Без обмежень система сама підбирає слабкі навички та повторення."
    )

    # Re-apply selection, navigate away and back: selections survive in memory.
    work.click()
    housing.click()
    partizip.click()
    page.locator('label.choice--format', has_text="Лише вибір варіанта").click()
    page.get_by_role("link", name="Прогрес", exact=True).click()
    expect(page.locator("#progress-title")).to_be_visible()
    page.get_by_role("link", name="Сесія", exact=True).click()
    expect(page.locator("#start-title")).to_be_visible()
    expect(work).to_have_attribute("aria-pressed", "true")
    expect(housing).to_have_attribute("aria-pressed", "true")
    expect(partizip).to_have_attribute("aria-pressed", "true")
    expect(page.locator('input[name="format"][value="multiple_choice"]')).to_be_checked()
    expect(summary).to_have_text(
        "15 хв · Теми: Робота, Житло · Завдання: Partizip II · Формат: лише вибір варіанта"
    )

    # Submit sends exact selection to POST /sessions without calling /scope/parse.
    b.requests.clear()
    page.locator("#start-btn").click()
    expect(page.locator("#content-title, .prompt").first).to_be_visible()
    assert _posts(b, "/scope/parse") == []
    posted = _posts(b, "/sessions")
    assert len(posted) == 1
    assert json.loads(posted[0][2]) == {
        "budget_seconds": 900,
        "topics": ["work", "housing"],
        "skills": ["partizip_ii"],
        "format": "multiple_choice",
    }


def test_browser_no_material_outcome_returns_to_start_with_disclosure_expanded(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    page.locator("#scope-toggle").click()
    # Translation tasks are typing-only; requesting multiple_choice produces no ready material (202).
    page.locator('.chip[data-skill="translate_uk_de"]').click()
    page.locator('label.choice--format', has_text="Лише вибір варіанта").click()
    # Collapse before starting to verify returning from no-material expands it automatically.
    page.locator("#scope-toggle").click()
    expect(page.locator("#scope-toggle")).to_have_attribute("aria-expanded", "false")
    page.locator("#start-btn").click()
    expect(page.locator("#content-title")).to_have_text("Очікуємо перевірений матеріал")
    page.locator("#change-selection-btn").click()
    expect(page.locator("#start-title")).to_be_visible()
    expect(page.locator("#scope-toggle")).to_have_attribute("aria-expanded", "true")
    expect(page.locator("#scope-panel")).to_be_visible()
    expect(page.locator('.chip[data-skill="translate_uk_de"]')).to_have_attribute("aria-pressed", "true")
    expect(page.locator('input[name="format"][value="multiple_choice"]')).to_be_checked()


def test_browser_restricted_empty_summary_offers_change_or_unrestricted_start(browser_app):
    b, page = browser_app, browser_app.page
    bank, _, _ = bundle()
    original = next(e for e in bank.entries if e.item.target_skill == "partizip_ii")
    # Supersede partizip_ii with a typing-only revision so multiple_choice yields no_eligible_item (0 answers).
    b.app.import_bank(BankBundle(entries=[typed_revision(original, 2)]))
    b.login()
    page.locator("#scope-toggle").click()
    page.locator('label.choice', has_text="15").click()
    page.locator('.chip[data-skill="partizip_ii"]').click()
    page.locator('label.choice--format', has_text="Лише вибір варіанта").click()
    page.locator("#start-btn").click()
    expect(page.locator("#summary-title")).to_have_text("Для цього вибору немає завдань")
    expect(page.locator("#summary-title")).to_be_focused()
    expect(page.locator(".lead")).to_have_text(
        "Для вибраних тем, типів завдань і формату поки немає готових завдань. Змініть вибір або почніть без обмежень."
    )
    expect(page.locator("#scope-summary")).to_have_text(
        "15 хв · Теми: будь-які · Завдання: Partizip II · Формат: лише вибір варіанта"
    )
    expect(page.locator(".stats")).to_have_count(0)
    expect(page.locator("#summary-reason")).to_have_count(0)
    expect(page.locator(".columns")).to_have_count(0)
    expect(page.locator(".next-review")).to_have_count(0)
    b.snap("summary-empty-restricted")

    # Primary button returns to start with disclosure expanded and selection kept.
    page.locator("#change-selection-btn").click()
    expect(page.locator("#start-title")).to_be_visible()
    expect(page.locator("#scope-toggle")).to_have_attribute("aria-expanded", "true")
    expect(page.locator('.chip[data-skill="partizip_ii"]')).to_have_attribute("aria-pressed", "true")
    expect(page.locator('input[name="format"][value="multiple_choice"]')).to_be_checked()
    expect(page.locator('input[name="budget"][value="15"]')).to_be_checked()

    # Trigger the empty restricted screen again and use "Почати без обмежень".
    page.locator("#start-btn").click()
    expect(page.locator("#summary-title")).to_have_text("Для цього вибору немає завдань")
    b.requests.clear()
    page.locator("#start-unrestricted-btn").click()
    expect(page.locator(".prompt")).to_be_visible()
    posted = _posts(b, "/sessions")
    assert len(posted) == 1
    assert json.loads(posted[0][2]) == {
        "budget_seconds": 900,
        "topics": [],
        "skills": [],
        "format": "auto",
    }


def test_browser_unrestricted_empty_summary_keeps_standard_view(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    # Nothing restricted in browser prefs: an empty no_eligible_item session keeps the standard summary.
    b.scoped("partizip_ii", budget=30)
    expect(page.locator("#summary-title")).to_have_text("Сесія без завдань")
    expect(page.locator(".stats")).to_be_visible()
    expect(page.locator("#summary-reason")).to_be_visible()
    expect(page.locator("#new-session")).to_be_visible()
    expect(page.locator("#start-unrestricted-btn")).to_have_count(0)
