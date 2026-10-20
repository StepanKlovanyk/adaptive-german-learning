"""An empty follow-up tells the learner why and when to check again."""

import json
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from playwright.sync_api import expect

from delearn.api.http import create_app
from tests.e2e.support import SECRET
from tests.e2e.test_browser_ui import browser_app
from tests.e2e.test_practice_availability import recent_learner

pytestmark = pytest.mark.e2e


def test_browser_followup_explains_gain_and_model_review_time(browser_app, tmp_path):
    b, page = browser_app, browser_app.page
    b.client.close()
    b.app, client, _, _ = recent_learner(tmp_path / "recent.sqlite")
    client.close()
    b.predictor = b.app.predictor
    b.client = TestClient(create_app(b.app, SECRET), base_url="http://localhost")
    b.login()
    b.scoped("partizip_ii")
    expect(page.locator("#summary-title")).to_have_text("Сесія без завдань")
    expect(page.locator("#summary-reason")).to_contain_text("дострокової практики")
    expect(page.locator("#summary-reason")).to_contain_text("нову сесію після")
    expect(page.locator("#model-review-time")).to_be_visible()
    summary = next(json.loads(body) for path, status, body in reversed(b.responses) if path.endswith("/summary") and status == 200)
    expected = datetime.fromtimestamp(summary["availability"]["next_review_at_ms"] / 1000, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    expect(page.locator("#model-review-time")).to_have_attribute("datetime", expected)
    b.snap("followup-availability")
