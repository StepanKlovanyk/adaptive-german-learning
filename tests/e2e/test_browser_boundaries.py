"""Browser boundary checks for narrow feedback, pending submits and fallback."""

import json

import pytest
from playwright.sync_api import expect

from delearn.api.explanations import Explanations
from delearn.generation.ledger import Ledger
from delearn.generation.llm import PortableClient, ReplayCache
from tests.e2e.test_browser_ui import _posts, _wait_held, browser_app
from tests.e2e.test_explanation_protocol import route

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("width,height", [(320, 740), (390, 844)])
def test_browser_feedback_clears_sticky_footer_at_maximum_scroll(
    browser_app, width, height
):
    b, page = browser_app, browser_app.page
    page.set_viewport_size({"width": width, "height": height})
    b.login()
    b.scoped("praeteritum_strong")
    page.locator("#answer").fill("fahre")
    page.locator("#submit-btn").click()
    expect(page.locator("#feedback-title")).to_have_text("Неправильно")
    for state in ("feedback", "explanation", "report"):
        if state == "explanation":
            page.locator("#explain-btn").click()
            expect(page.locator("#explanation-status")).to_contain_text(
                "Додаткове пояснення недоступне"
            )
        elif state == "report":
            page.locator("#flag-btn").click()
            page.locator("#flag-reason").fill("Перевірте контекст")
        page.evaluate("scrollTo(0, document.documentElement.scrollHeight)")
        geometry = page.evaluate("""() => {
            const footer = document.querySelector('.footer-row').getBoundingClientRect();
            const card = document.querySelector('.card').getBoundingClientRect();
            const elements = [...document.querySelectorAll('.card *')]
                .filter(el => el.getClientRects().length && !el.closest('.visually-hidden'))
                .map(el => ({tag: el.tagName, id: el.id, bottom: el.getBoundingClientRect().bottom}));
            return {footerTop: footer.top, footerHeight: footer.height,
                cardBottom: card.bottom, elements, scrollY,
                scrollHeight: document.documentElement.scrollHeight,
                viewportHeight: innerHeight, overflow: document.documentElement.scrollWidth > innerWidth};
        }""")
        print(width, state, json.dumps({k: v for k, v in geometry.items() if k != "elements"}))
        assert not geometry["overflow"]
        assert geometry["scrollY"] + height >= geometry["scrollHeight"] - 1
        assert geometry["cardBottom"] <= geometry["footerTop"]
        assert all(el["bottom"] <= geometry["footerTop"] for el in geometry["elements"]), geometry
        b.snap("feedback-clearance-" + state)


@pytest.mark.parametrize("format", ["type_form", "multiple_choice"])
@pytest.mark.parametrize("second", ["enter", "click"])
def test_browser_two_second_answer_response_allows_exactly_one_post(
    browser_app, format, second
):
    b, page = browser_app, browser_app.page
    b.login()
    b.scoped("partizip_ii", format)
    if format == "type_form":
        page.locator("#answer").fill("gemacht")
    else:
        page.get_by_role("radio", name="gemacht", exact=True).click()
    b.hold_response = lambda path: path == "/answers"
    page.locator("#submit-btn").click()
    _wait_held(b)
    expect(page.locator("#pending")).to_be_focused()
    expect(page.locator("#submit-btn")).to_be_disabled()
    if second == "enter":
        page.keyboard.press("Enter")
    else:
        # A real pointer click still reaches the location of the disabled control.
        box = page.locator("#submit-btn").bounding_box()
        page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.wait_for_timeout(2000)
    assert len(_posts(b, "/answers")) == 1
    assert len(b.held_responses) == 1
    assert len(b.app.store().events()) == 1
    b.release_responses()
    expect(page.locator("#feedback-title")).to_have_text("Правильно")
    assert len(_posts(b, "/answers")) == 1
    assert b.app.store().verify_replay()["equal"]


def test_browser_failed_explanation_falls_back_without_console_errors(browser_app, tmp_path):
    b, page = browser_app, browser_app.page
    console_errors = []
    b.login()
    sid = b.scoped("praeteritum_strong")
    page.locator("#answer").fill("fahre")
    page.locator("#submit-btn").click()
    expect(page.locator("#feedback-title")).to_have_text("Неправильно")
    original = b.app.session_status(sid)["pending_feedback"]
    ledger = Ledger(b.app.store())
    ledger.configure("1")

    def forbidden(payload):
        raise AssertionError("An explanation failure must not contact a provider")

    # An empty replay cache fails inside the real explanation service; its
    # deterministic fallback is returned over HTTP 200, with no live transport.
    cache = ReplayCache(tmp_path / "empty-cache")
    with pytest.raises(FileNotFoundError):
        cache.get("missing")
    b.app.explanation = Explanations(
        b.app.store(),
        route(),
        PortableClient(ledger, forbidden, mode="replay_only", cache=cache),
    )
    page.on(
        "console",
        lambda message: console_errors.append(message.text) if message.type == "error" else None,
    )
    page.locator("#explain-btn").click()
    expect(page.locator("#explanation-status")).to_contain_text(
        "Додаткове пояснення недоступне"
    )
    response = [
        json.loads(body) for path, status, body in b.responses
        if path.endswith("/explanation") and status == 200
    ][-1]
    assert response["source"] == "deterministic"
    assert response["reason"] == "provider_unavailable"
    with b.app.store().connection() as db:
        assert db.execute("SELECT COUNT(*) FROM generation_calls").fetchone()[0] == 0
        saved = json.loads(db.execute("SELECT body FROM app_explanations").fetchone()[0])
    assert saved == response
    assert b.app.session_status(sid)["pending_feedback"] == original
    assert b.errors == console_errors == []
    assert len(b.app.store().events()) == 1
