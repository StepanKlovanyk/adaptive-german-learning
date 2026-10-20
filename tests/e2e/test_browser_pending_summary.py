"""A summary opened while an answer awaits Continue explains how to finish that answer."""

import pytest
from playwright.sync_api import expect

from tests.e2e.test_browser_ui import browser_app

pytestmark = pytest.mark.e2e

PENDING_TEXT = (
    "Останню відповідь збережено й перевірено. Щоб завершити завдання та врахувати "
    "його активний час, поверніться до результату й натисніть «Далі»."
)
RETURN_LABEL = "Повернутися до результату"
VIEWPORTS = [(1366, 768), (390, 844), (360, 740), (320, 568)]


def _time_text(active_seconds, budget):
    active = int(active_seconds)
    return f"Активний час — {active // 60} хв {active % 60} с. Обраний бюджет — {budget} хв."


@pytest.mark.parametrize(
    "browser_app", VIEWPORTS, indirect=True, ids=[f"{w}x{h}" for w, h in VIEWPORTS]
)
def test_browser_pending_summary_explains_continue_and_returns_to_same_answer(browser_app):
    b, page = browser_app, browser_app.page
    width, height = page.viewport_size["width"], page.viewport_size["height"]
    b.login()
    sid = b.scoped("partizip_ii")
    page.locator("#answer").fill("gemacht")
    page.locator("#submit-btn").click()
    expect(page.locator("#feedback-title")).to_have_text("Правильно")
    pending = b.app.session_status(sid)["pending_feedback"]
    assert pending is not None

    b.requests.clear()
    events = b.app.store().events()
    page.locator("#view-summary").click()
    expect(page.locator("#summary-title")).to_have_text("Підсумок сесії")
    expect(page.locator("#summary-pending")).to_contain_text(PENDING_TEXT)
    expect(page.get_by_role("link", name=RETURN_LABEL, exact=True)).to_have_attribute(
        "href", "#/exercise"
    )
    # Viewing the summary is read-only: no answer, acknowledgement or learning event.
    assert all(method == "GET" for method, _, _ in b.requests)
    assert b.app.store().events() == events
    status = b.app.session_status(sid)
    assert status["status"] == "active" and status["pending_feedback"] == pending
    assert status["items_done"] == 0
    expect(page.locator("#summary-time")).to_have_text(
        _time_text(status["active_seconds"], "10")
    )
    expect(page.locator(".stat-value")).to_have_text(["1", "1 з 1", "0"])
    b.snap(f"pending-summary-{width}x{height}")

    page.reload()
    expect(page.locator("#summary-title")).to_have_text("Підсумок сесії")
    expect(page.locator("#summary-pending")).to_contain_text(PENDING_TEXT)
    b.requests.clear()
    page.get_by_role("link", name=RETURN_LABEL, exact=True).click()
    expect(page.locator("#feedback-title")).to_have_text("Правильно")
    assert b.app.session_status(sid)["pending_feedback"] == pending
    assert all(method == "GET" for method, _, _ in b.requests)

    b.requests.clear()
    page.locator("#continue-btn").click()
    expect(page.locator("#summary-title")).to_have_text("Сесію завершено")
    posts = [path for method, path, _ in b.requests if method == "POST"]
    assert len(posts) == 1 and posts[0].endswith("/ack")
    final = b.app.session_status(sid)
    assert final["items_done"] == 1 and final["pending_feedback"] is None
    with b.app.store().connection() as db:
        assert db.execute("SELECT COUNT(*) FROM answers").fetchone()[0] == 1
    expect(page.locator(".stat-value")).to_have_text(["1", "1 з 1", "1"])
    expect(page.locator("#summary-time")).to_have_text(_time_text(final["active_seconds"], "10"))
    expect(page.locator("#summary-pending")).to_have_count(0)
    expect(page.get_by_role("link", name=RETURN_LABEL, exact=True)).to_have_count(0)
    b.snap(f"completed-summary-{width}x{height}")
    assert b.app.store().verify_replay()["equal"]


def test_browser_active_summary_without_answer_has_no_pending_action(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    sid = b.scoped("partizip_ii")
    expect(page.locator("#answer")).to_be_visible()
    page.locator("#view-summary").click()
    expect(page.locator("#summary-title")).to_have_text("Підсумок сесії")
    expect(page.locator("#summary-pending")).to_have_count(0)
    expect(page.get_by_role("link", name=RETURN_LABEL, exact=True)).to_have_count(0)
    status = b.app.session_status(sid)
    assert status["status"] == "active" and status["pending_feedback"] is None


def test_browser_expired_summary_after_pending_answer_keeps_saved_answer_notice(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    sid = b.scoped("partizip_ii")
    page.locator("#answer").fill("gemacht")
    page.locator("#submit-btn").click()
    expect(page.locator("#feedback-title")).to_have_text("Правильно")
    horizon = b.app.session_status(sid)["horizon_at_ms"]
    b.app.clock = lambda: horizon + 1
    page.locator("#view-summary").click()
    expect(page.locator("#summary-title")).to_have_text("Строк сесії минув")
    expect(page.locator("#summary-expiry")).to_contain_text("Надіслані відповіді збережено")
    expect(page.locator("#summary-pending")).to_have_count(0)
    expect(page.get_by_role("link", name=RETURN_LABEL, exact=True)).to_have_count(0)
    b.snap("expired-summary-after-answer")
