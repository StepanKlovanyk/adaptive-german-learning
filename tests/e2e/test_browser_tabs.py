"""A shared learner can recover an answer committed by another tab in place."""

import pytest
from playwright.sync_api import expect

from tests.e2e.test_browser_ui import _attach_tab, _posts, _wait_held, browser_app

pytestmark = pytest.mark.e2e


def test_browser_shared_tab_answer_race_offers_in_place_recovery(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    sid = b.scoped("partizip_ii")
    expect(page.locator("#answer")).to_be_visible()
    other = page.context.new_page()
    _attach_tab(b, other)
    other.goto("http://localhost/#/exercise")
    expect(other.locator("#answer")).to_be_visible()
    other.locator("#answer").fill("machen")
    status_path = "/sessions/" + sid
    # Persisting A's pending answer makes B refresh its status. Hold that old
    # snapshot, then let A commit, so B's following /next sees feedback_pending.
    b.hold = lambda path: path == "/answers"
    b.hold_response = lambda path: path in {status_path, "/answers"}
    page.locator("#answer").fill("gemacht")
    page.locator("#submit-btn").click()
    _wait_held(b)
    assert any(route.request.url.endswith(status_path) for route, _ in b.held_responses)
    for _ in range(200):
        if b.waiting:
            break
        page.wait_for_timeout(25)
    assert len(b.waiting) == 1
    b.release()
    assert len(b.app.store().events()) == 1
    held = b.held_responses
    b.held_responses = []
    b.hold_response = lambda path: path == "/answers"
    for route, response in held:
        if route.request.url.endswith(status_path):
            b.fulfill(route, response)
        else:
            b.held_responses.append((route, response))
    expect(other.locator("#conflict-title")).to_have_text(
        "Відповідь уже надіслано з іншої вкладки"
    )
    assert any(p.endswith("/next") and s == 409 for p, s, _ in b.responses)
    expect(other.locator("#main button")).to_have_count(1)
    expect(other.locator("#retry-btn")).to_have_text("Завантажити поточний стан")
    # This is an in-place status fetch, not a page reload or another answer.
    documents = len([r for r in b.requests if r[1] == "/"])
    other.locator("#retry-btn").click()
    expect(other.locator("#feedback-title")).to_have_text("Правильно")
    expect(other.locator("#continue-btn")).to_be_focused()
    assert len([r for r in b.requests if r[1] == "/"]) == documents
    assert len(_posts(b, "/answers")) == 1
    b.release_responses()
    expect(page.locator("#feedback-title")).to_have_text("Правильно")
    assert len(b.app.store().events()) == 1
    assert b.app.store().verify_replay()["equal"]
    other.close()
