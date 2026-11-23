"""A queued request needs explicit material/operator guidance too."""

import pytest
from playwright.sync_api import expect

from tests.e2e.test_browser_ui import browser_app

pytestmark = pytest.mark.e2e


def test_browser_queued_material_explains_operator_action(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    page.locator("#scope-toggle").click()
    page.locator('.chip[data-topic="work"]').click()
    page.locator("#start-btn").click()
    expect(page.locator("#content-title")).to_be_visible()
    expect(page.locator(".state-panel")).to_contain_text("оператор")
    expect(page.locator(".state-panel")).to_contain_text("Готового матеріалу")
    expect(page.locator(".state-panel")).to_contain_text("не запускає нову генерацію")
    with b.app.store().connection() as db:
        jobs = db.execute("SELECT job_id,status FROM app_content_jobs").fetchall()
    assert len(jobs) == 1 and jobs[0][1] == "queued"
    page.locator("#retry-btn").click()
    expect(page.locator("#content-title")).to_be_visible()
    with b.app.store().connection() as db:
        assert list(db.execute("SELECT job_id,status FROM app_content_jobs")) == jobs
    assert not b.app.store().events()
