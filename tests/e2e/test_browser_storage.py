"""Storage failures must never permit an unsaved answer to reach HTTP."""

import json

import pytest
from playwright.sync_api import expect

from tests.e2e.test_browser_ui import _posts, browser_app

pytestmark = pytest.mark.e2e


def test_browser_storage_failure_retry_requires_durable_answer(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    b.scoped('partizip_ii')
    expect(page.locator('#answer')).to_be_visible()
    page.locator('#answer').fill('gemacht')
    original = page.evaluate("JSON.parse(localStorage.getItem('delearn-local-action-v1'))")
    page.evaluate("""() => {
        window.failedWrites = 0;
        const original = Storage.prototype.setItem;
        window.restoreStorage = () => { Storage.prototype.setItem = original; };
        Storage.prototype.setItem = function(key, value) {
            if (this === localStorage && key === 'delearn-local-action-v1') {
                window.failedWrites++;
                throw new DOMException('Storage full', 'QuotaExceededError');
            }
            return original.call(this, key, value);
        };
    }""")
    page.locator('#submit-btn').click()
    expect(page.locator('#retry-btn')).to_be_visible()
    assert not _posts(b, '/answers')
    # Neither a button retry nor a second retry may bypass the failed save.
    b.offline = True
    for attempt in range(2):
        page.locator('#retry-btn').click()
        page.wait_for_function(
            '(count) => window.failedWrites >= count || document.getElementById("error-title")',
            arg=attempt + 2,
        )
        assert not _posts(b, '/answers')
        saved = page.evaluate("JSON.parse(localStorage.getItem('delearn-local-action-v1'))")
        assert saved['rev'] == original['rev']
        assert saved.get('pending') is None
        expect(page.locator('#answer')).to_have_value('gemacht')
        expect(page.get_by_role('alert')).to_contain_text('Не вдалося зберегти відповідь')
    assert len(b.app.store().events()) == 0
    # Once storage works, retry must save the same draft before the failed HTTP call.
    # A premature in-memory revision increment would instead cause stale reconciliation here.
    page.evaluate('window.restoreStorage()')
    page.locator('#retry-btn').click()
    expect(page.locator('#error-title')).to_be_visible()
    posts = _posts(b, '/answers')
    assert len(posts) == 1
    saved = page.evaluate("JSON.parse(localStorage.getItem('delearn-local-action-v1'))")
    assert saved['rev'] == original['rev'] + 1
    assert saved['pending']['body']['raw_text'] == 'gemacht'
    assert json.loads(posts[0][2]) == saved['pending']['body']
    assert len(b.app.store().events()) == 0
    # Reload with connectivity restored replays the durable request, not an empty draft.
    b.offline = False
    page.reload()
    expect(page.locator('#feedback-title')).to_have_text('Правильно')
    assert _posts(b, '/answers') == [posts[0], posts[0]]
    assert len(b.app.store().events()) == 1
    assert b.app.store().verify_replay()['equal']
