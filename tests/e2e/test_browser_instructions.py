"""Instructions expose the stored task restrictions before an answer is sent."""

import pytest
from playwright.sync_api import expect

from tests.e2e.test_browser_ui import browser_app

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("skill,restrictions", [
    ("noun_gender", ["означений артикль", "називний", "однина"]),
    ("prep_case", ["означений артикль", "однина"]),
    ("perfekt_aux", ["Perfekt", "Präsens", "1-ша особа", "однина"]),
    ("passive_aux", ["пасиві дії", "Vorgangspassiv", "Präsens", "1-ша особа", "однина"]),
    ("praesens_form", ["Präsens", "1-ша особа", "однина"]),
    ("praeteritum_strong", ["Präteritum", "1-ша особа", "однина"]),
])
def test_browser_instruction_exposes_stored_constraints(browser_app, skill, restrictions):
    b, page = browser_app, browser_app.page
    b.login()
    sid = b.scoped(skill)
    expect(page.locator("#answer")).to_be_visible()
    for restriction in restrictions:
        expect(page.locator("#instruction")).to_contain_text(restriction)
    instruction = page.locator("#instruction").inner_text()
    with b.app.store().connection() as db:
        keys = db.execute("SELECT body FROM items ORDER BY item_id,revision").fetchall()
    # The persisted public presentation gets the same derived wording on reload.
    b.restart()
    page.reload()
    expect(page.locator("#instruction")).to_have_text(instruction)
    with b.app.store().connection() as db:
        assert db.execute("SELECT body FROM items ORDER BY item_id,revision").fetchall() == keys
    assert b.app.session_status(sid)["pending_feedback"] is None
    assert not [r for r in b.requests if r[1] == "/answers"]
