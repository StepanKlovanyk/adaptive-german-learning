"""Chromium -> intercepted same-origin HTTP -> real ASGI/SQLite, no live provider.

Every browser request is fulfilled by TestClient or explicitly aborted. The
backend is never mocked. Optional screenshots go to a caller-selected directory.
"""

import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient
from playwright.sync_api import expect, sync_playwright

from delearn.api.http import create_app
from delearn.api.service import Application
from delearn.web import STATIC
from tests.e2e.support import SECRET, bundle, session
from tests.e2e.web_checks import RENDERED, TEXT_PAIRS, UI_PAIRS, contrast

pytestmark = pytest.mark.e2e


class BrowserApp:
    def __init__(self, tmp_path, page):
        bank, self.predictor, self.surfaces = bundle()
        self.app = Application(tmp_path / "browser.sqlite", self.predictor)
        self.app.import_bank(bank)
        self.client = TestClient(
            create_app(self.app, SECRET), base_url="http://localhost"
        )
        self.page = page
        self.requests = []
        self.errors = []
        self.offline = False
        self.hold = None
        self.waiting = []
        self.drop = None
        self.responses = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.route("**/*", self.dispatch)

    def restart(self):
        self.client.close()
        self.app = Application(self.app.path, self.predictor)
        self.client = TestClient(
            create_app(self.app, SECRET), base_url="http://localhost"
        )

    def dispatch(self, route):
        request = route.request
        url = urlsplit(request.url)
        assert url.netloc == "localhost", "External browser request forbidden"
        path = url.path
        self.requests.append((request.method, path, request.post_data))
        if self.offline and path != "/" and not path.startswith("/static/"):
            route.abort("connectionrefused")
            return
        if self.hold and self.hold(path):
            self.waiting.append(route)
            return
        self.deliver(route)

    def deliver(self, route):
        request = route.request
        # The browser's cookie is the only auth, not a preauthenticated client.
        headers = {
            k: v
            for k, v in request.all_headers().items()
            if k not in {"host", "content-length"}
        }
        self.client.cookies.clear()
        response = self.client.request(
            request.method,
            urlsplit(request.url).path,
            headers=headers,
            content=request.post_data_buffer,
        )
        self.responses.append(
            (urlsplit(request.url).path, response.status_code, response.content)
        )
        if self.drop and self.drop(urlsplit(request.url).path):
            self.drop = None
            route.abort("connectionreset")
            return
        route.fulfill(
            status=response.status_code,
            headers=dict(response.headers),
            body=response.content,
        )

    def release(self):
        self.hold = None
        waiting, self.waiting = self.waiting, []
        for route in waiting:
            self.deliver(route)

    def login(self):
        self.page.goto("http://localhost/")
        expect(self.page.locator("#secret")).to_be_visible()
        self.snap("login")
        self.page.locator("#secret").fill(SECRET)
        self.page.locator("#login-btn").click()
        expect(self.page.locator("#start-title")).to_be_visible()

    def scoped(self, skill, format="type_form", budget=600):
        client = TestClient(
            create_app(self.app, SECRET), headers={"Authorization": "Bearer " + SECRET}
        )
        sid = session(client, skill, format, budget)
        self.page.add_init_script(
            "if (!sessionStorage.getItem('seed-" + sid + "')) {"
            "localStorage.setItem('delearn-local-action-v1', JSON.stringify({sessionId: '"
            + sid
            + "'}));"
            "sessionStorage.setItem('seed-" + sid + "', '1'); }"
        )
        self.page.goto("http://localhost/?session=" + sid + "#/exercise")
        return sid

    def snap(self, name):
        assert self.page.evaluate(
            "document.documentElement.scrollWidth <= innerWidth"
        ), name
        pairs = self.page.evaluate(RENDERED)
        for pair in pairs:
            assert contrast(pair["fg"], pair["bg"]) >= 4.5, (name, pair)
        directory = os.environ.get("UI_SCREENSHOT_DIR")
        if directory:
            path = Path(directory)
            path.mkdir(parents=True, exist_ok=True)
            width = self.page.viewport_size["width"]
            prefix = "mobile" if width < 600 else "desktop"
            self.page.screenshot(
                path=str(path / f"{prefix}-{name}.png"), full_page=True
            )
            (path / f"{prefix}-{name}-contrast.json").write_text(
                json.dumps(pairs, indent=2), encoding="utf-8"
            )


@pytest.fixture(params=[(1440, 900), (390, 844)], ids=["desktop", "mobile"])
def browser_app(tmp_path, request):
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(
            viewport={"width": request.param[0], "height": request.param[1]}
        )
        app = BrowserApp(tmp_path, page)
        yield app
        assert app.errors == []
        browser.close()
        app.client.close()


def test_browser_session_keyboard_restart_ack_explanation_flag_summary(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    b.snap("start")
    page.locator(".skip-link").focus()
    page.keyboard.press("Enter")
    expect(page.locator("#main")).to_be_focused()
    expect(page.locator("#start-title")).to_be_visible()
    page.locator("#start-title").focus()
    page.keyboard.press("Tab")
    expect(page.locator('input[name="budget"][value="10"]')).to_be_focused()
    page.keyboard.press("Tab")
    expect(page.locator("#focus-input")).to_be_focused()
    # Start uses the real catalog parser, no invented focus tags.
    page.locator("#focus-input").fill("partizip_ii")
    page.locator("#start-btn").focus()
    page.keyboard.press("Enter")
    expect(page.locator(".prompt")).to_be_visible()
    b.snap("exercise-mc" if page.locator(".option").count() else "exercise-typed")
    item = page.evaluate(
        "JSON.parse(localStorage.getItem('delearn-local-action-v1')).item"
    )
    good = b.surfaces[item["skill"]["id"]][0]
    if item["type"] == "multiple_choice":
        expect(page.locator(".keys").first).to_have_text(
            f"1–{len(item['options'])} вибрати · Enter перевірити"
        )
        index = next(i for i, o in enumerate(item["options"]) if o["text"] == good)
        page.keyboard.press(str(index + 1))
        expect(page.locator('.option[aria-checked="true"]')).to_have_attribute(
            "data-option", item["options"][index]["id"]
        )
        b.snap("exercise-mc-selected")
    else:
        page.locator("#answer").fill(good)
    b.hold = lambda path: path == "/answers"
    page.keyboard.press("Enter")
    expect(page.locator("#pending")).to_be_visible()
    b.snap("exercise-mc-pending")
    page.keyboard.press("Enter")
    page.wait_for_timeout(50)
    assert len(b.waiting) == 1
    b.release()
    expect(page.locator("#feedback-title")).to_have_text("Правильно")
    b.snap("feedback-correct")
    assert len(b.app.store().events()) == 1
    # Restart the actual application object/SQLite and reload the browser.
    b.restart()
    page.reload()
    expect(page.locator("#feedback-title")).to_have_text("Правильно")
    expect(page.locator("#continue-btn")).to_be_focused()
    page.locator("#explain-btn").click()
    expect(page.locator("#explanation-status")).to_contain_text(
        "Додаткове пояснення недоступне"
    )
    b.snap("explanation-outage")
    assert len(b.app.store().events()) == 1
    page.locator("#continue-btn").focus()
    page.keyboard.press("Enter")
    expect(page.locator("#continue-btn")).not_to_be_attached()
    assert len(b.app.store().events()) == 2
    assert b.app.store().verify_replay()["equal"]
    expect(page.locator("#summary-title")).to_have_text("Сесію завершено")
    b.snap("summary-completed")
    assert page.evaluate("document.cookie") == ""
    assert SECRET not in page.evaluate("JSON.stringify(localStorage)")
    # A different, unseen unit avoids manufacturing a due review after success.
    b.scoped("praeteritum_strong")
    expect(page.locator("#answer")).to_be_focused()
    b.snap("exercise-typed")
    page.keyboard.press("Enter")
    expect(page.locator("#answer")).to_have_attribute("aria-invalid", "true")
    b.snap("field-error")
    page.locator(".char").first.click()
    expect(page.locator("#answer")).to_have_value("ä")
    expect(page.locator("#answer")).to_be_focused()
    page.locator("#answer").fill("fahre")
    page.keyboard.press("Enter")
    expect(page.locator("#feedback-title")).to_have_text("Неправильно")
    b.snap("feedback-incorrect")
    assert "±" not in page.locator(".skill-update").inner_text()
    page.locator("#flag-btn").click()
    b.snap("flag-form")
    page.locator("#flag-reason").fill("Перевірте контекст цього завдання")
    page.locator("#flag-form button").click()
    expect(page.locator("#content-title")).to_be_visible()
    b.snap("content-pending")
    page.locator("#end-btn").click()
    expect(page.locator("#summary-title")).to_be_visible()
    b.snap("summary")
    page.get_by_role("link", name="Переглянути прогрес").click()
    expect(page.locator("#progress-title")).to_have_text("Прогрес")
    b.snap("progress")
    assert "±" not in page.locator(".skills").inner_text()
    meta = page.locator(".skills .skill-meta").all_inner_texts()
    assert "Оновлено за вашими відповідями" in meta
    assert "Початкова оцінка: відповідей ще немає" in meta
    assert b.app.store().verify_replay()["equal"]


def test_browser_lost_answer_and_ack_responses_are_exactly_once(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    b.scoped("partizip_ii")
    expect(page.locator("#answer")).to_be_visible()
    page.locator("#answer").fill("gemacht")
    b.drop = lambda path: path == "/answers"
    page.keyboard.press("Enter")
    expect(page.locator("#error-title")).to_be_visible()
    b.snap("exercise-error")
    assert len(b.app.store().events()) == 1
    original = [r for r in b.requests if r[1] == "/answers"][-1]
    b.restart()
    page.locator("#retry-btn").click()
    expect(page.locator("#feedback-title")).to_have_text("Правильно")
    repeated = [r for r in b.requests if r[1] == "/answers"][-1]
    assert original == repeated
    assert len(b.app.store().events()) == 1
    b.drop = lambda path: path.endswith("/ack")
    page.locator("#continue-btn").click()
    expect(page.locator("#error-title")).to_be_visible()
    assert len(b.app.store().events()) == 2
    b.restart()
    page.locator("#retry-btn").click()
    expect(page.locator("#error-title")).not_to_be_visible()
    assert len(b.app.store().events()) == 2
    assert b.app.store().verify_replay()["equal"]


def test_browser_empty_loading_offline_and_provider_pending(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    page.get_by_role("link", name="Прогрес", exact=True).click()
    expect(page.locator("#progress-title")).to_have_text("Ще немає даних")
    b.snap("progress-empty")
    page.get_by_role("link", name="Сесія", exact=True).click()
    b.offline = True
    page.reload()
    expect(page.locator(".banner")).to_contain_text("Немає зв'язку")
    expect(page.locator("#start-btn")).to_be_disabled()
    b.snap("start-offline")
    b.offline = False
    expect(page.locator("#start-btn")).to_be_enabled(timeout=10000)
    with b.app.store().connection() as db:
        db.execute("UPDATE active_items SET status='quarantined'")
    b.hold = lambda path: path.endswith("/next")
    page.locator("#start-btn").click()
    expect(page.locator("#loading-title")).to_be_attached()
    b.snap("exercise-loading")
    b.release()
    expect(page.locator("#content-title")).to_have_text("Банк завдань порожній")
    b.snap("empty-bank")
    with b.app.store().connection() as db:
        db.execute(
            "UPDATE app_content_jobs SET status='pending',reason='provider_unavailable'"
        )
    page.locator("#retry-btn").click()
    expect(page.locator(".pending-note")).to_contain_text(
        "Сервіс генерації недоступний"
    )
    b.snap("provider-outage")
    with b.app.store().connection() as db:
        assert db.execute("SELECT COUNT(*) FROM app_content_jobs").fetchone()[0] == 1


def test_web_color_tokens():
    tokens = dict(
        re.findall(
            r"--color-([a-z-]+):\s*(#[0-9A-Fa-f]{6})",
            (STATIC / "css/tokens.css").read_text(),
        )
    )
    for pairs, minimum in ((TEXT_PAIRS, 4.5), (UI_PAIRS, 3.0)):
        for fg, bg in pairs:
            assert contrast(tokens[fg], tokens[bg]) >= minimum, (fg, bg)


def test_static_auth_and_browser_security(tmp_path):
    _, predictor, _ = bundle()
    client = TestClient(
        create_app(Application(tmp_path / "auth.sqlite", predictor), SECRET)
    )
    assert client.get("/").status_code == 200
    assert client.get("/static/js/app.js").status_code == 200
    assert client.get("/progress").status_code == 401
    assert (
        client.post(
            "/ui/login",
            json={"secret": SECRET},
            headers={"origin": "https://untrusted.invalid"},
        ).status_code
        == 403
    )
    assert client.post("/ui/login", json={"secret": "wrong"}).status_code == 401
    response = client.post("/ui/login", json={"secret": SECRET})
    assert response.status_code == 200 and SECRET not in response.text
    assert (
        "HttpOnly" in response.headers["set-cookie"]
        and "SameSite=strict" in response.headers["set-cookie"]
    )
    assert client.get("/progress").status_code == 200
    assert (
        client.get("/progress", headers={"sec-fetch-site": "cross-site"}).status_code
        == 200
    )
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
    assert client.get("/static/../api/http.py").status_code != 200
    assert client.post("/ui/logout").status_code == 200
    assert client.get("/progress").status_code == 401
    scripts = "".join(p.read_text(encoding="utf-8") for p in STATIC.rglob("*.js"))
    assert SECRET not in scripts and "MOCK_API" not in scripts


def test_browser_multiple_choice_and_explicit_unknown(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    b.scoped("passive_aux", "multiple_choice")
    expect(page.locator(".option").first).to_be_focused()
    outline = page.locator(".option").first.evaluate(
        "el => ({width: getComputedStyle(el).outlineWidth, style: getComputedStyle(el).outlineStyle})"
    )
    assert outline == {"width": "3px", "style": "solid"}
    b.snap("exercise-mc")
    page.keyboard.press("1")
    b.snap("exercise-mc-selected")
    page.keyboard.press("ArrowRight")
    expect(page.locator(".option").nth(1)).to_be_focused()
    page.keyboard.press("ArrowLeft")
    expect(page.locator(".option").first).to_be_focused()
    b.hold = lambda path: path == "/answers"
    page.keyboard.press("Enter")
    expect(page.locator("#pending")).to_be_focused()
    b.snap("exercise-mc-pending")
    page.keyboard.press("Enter")
    assert len(b.waiting) == 1
    b.release()
    expect(page.locator("#feedback-title")).to_be_visible()
    result = b.app.session_status(
        page.evaluate(
            "JSON.parse(localStorage.getItem('delearn-local-action-v1')).sessionId"
        )
    )["pending_feedback"]
    assert result["verdict"] in {"correct", "incorrect"}
    page.locator("#continue-btn").click()
    expect(page.locator("#continue-btn")).not_to_be_attached()
    b.scoped("partizip_ii")
    expect(page.locator("#answer")).to_be_visible()
    page.locator("#answer").fill("???")
    page.keyboard.press("Enter")
    expect(page.locator("#feedback-title")).to_contain_text("Не вдалося визначити")
    expect(page.locator(".feature--neutral")).to_be_visible()
    b.snap("feedback-unknown")
    page.locator("#continue-btn").click()
    expect(page.locator("#continue-btn")).not_to_be_attached()
    b.scoped("noun_gender", "multiple_choice")
    expect(page.locator(".option").first).to_be_visible()
    page.locator("#dont-know").click()
    expect(page.locator("#feedback-title")).to_have_text("Неправильно")
    expect(page.locator(".feature--neutral")).to_be_visible()
    b.snap("feedback-dont-know")
    assert b.app.store().verify_replay()["equal"]


def test_browser_ambiguous_is_neutral(browser_app, tmp_path):
    from delearn.diagnosis.resources import FrozenLexicon, SlotLicense
    from delearn.domain.contracts import Constraint, Morph
    from delearn.repro import digest
    from tests.diagnosis_cases import SOURCE, all_tasks
    from tests.e2e.test_integration_edges import custom_app
    from tests.unit.test_diagnosis_contracts import reseal

    b, page = browser_app, browser_app.page
    key, lexicon, *_ = all_tasks()["prep_case"][6]
    original = key.tested_constraints[0]
    case = Constraint.model_validate(
        {
            **original.model_dump(),
            "hard_context_morph": Morph(pos="DET", number="Sing").model_dump(),
        }
    )
    gender = Constraint.model_validate(
        {
            **case.model_dump(),
            "constraint_id": "gender",
            "kind": "noun_gender",
            "skill": "noun_gender",
            "assessed_feature_names": ["gender"],
            "government_rule_id": None,
        }
    )
    licenses = [
        SlotLicense(
            license_id=c.government_rule_id or c.constraint_id,
            target_lemma_id=c.target_lemma_id,
            construction=c.construction,
            lookup_lemma_ids=c.lookup_lemma_ids,
            expected_morph=c.expected_morph,
            context_sha256=digest(key.masked_sentence()),
            sources=[SOURCE],
        )
        for c in (case, gender)
    ]
    resource = FrozenLexicon(
        lexicon.cells(original.lookup_lemma_ids),
        lexicon.manifest_sha256,
        licenses=licenses,
        enumeration=lexicon._enumeration,
    )
    key = reseal(key, tested_constraints=[case.model_dump(), gender.model_dump()])
    authored, client, _ = custom_app(tmp_path, key, resource)
    client.close()
    b.client.close()
    b.predictor = authored.predictor
    b.app = Application(authored.path, b.predictor)
    b.client = TestClient(create_app(b.app, SECRET), base_url="http://localhost")
    b.login()
    b.scoped(None)
    expect(page.locator("#answer")).to_be_visible()
    page.locator("#answer").fill("der")
    page.keyboard.press("Enter")
    expect(page.locator("#feedback-title")).to_contain_text("Неоднозначна відповідь")
    b.snap("feedback-ambiguous")
    sid = page.evaluate(
        "JSON.parse(localStorage.getItem('delearn-local-action-v1')).sessionId"
    )
    result = b.app.session_status(sid)["pending_feedback"]
    assert not result["projections"] and not result["skill_scoreable"]
    page.locator("#continue-btn").click()
    expect(page.locator("#continue-btn")).not_to_be_attached()
    assert b.app.store().verify_replay()["equal"]


def test_browser_explanation_authored_record_then_protocol_replay(
    browser_app, tmp_path
):
    import sqlite3

    from delearn.api.explanations import Explanations
    from delearn.generation.ledger import Ledger
    from delearn.generation.llm import PortableClient, ReplayCache
    from tests.e2e.test_explanation_protocol import route

    b, page = browser_app, browser_app.page
    b.login()
    b.scoped("partizip_ii")
    expect(page.locator("#answer")).to_be_visible()
    page.locator("#answer").fill("gemacht")
    page.keyboard.press("Enter")
    expect(page.locator("#feedback-title")).to_have_text("Правильно")
    sid = page.evaluate(
        "JSON.parse(localStorage.getItem('delearn-local-action-v1')).sessionId"
    )
    result = b.app.session_status(sid)["pending_feedback"]
    clone = tmp_path / "replay.sqlite"
    with sqlite3.connect(b.app.path) as source, sqlite3.connect(clone) as target:
        source.backup(target)
    cache = ReplayCache(tmp_path / "private-cache")
    ledger = Ledger(b.app.store())
    ledger.configure("1")

    def authored(payload):
        text = {
            "diagnosis_id": result["diagnosis_id"],
            "used_fact_ids": ["key", "outcome"],
            "language": "uk",
            "explanation_uk": "Очікувана форма — gemacht. Відповідь відповідає завданню.",
        }
        return {
            "model": "authored-explanation-v1",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps(text, ensure_ascii=False)},
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }

    explainer = Explanations(
        b.app.store(),
        route(),
        PortableClient(ledger, authored, mode="record", cache=cache),
    )
    assert explainer.explain(result)["source"] == "llm"
    b.client.close()
    b.app = Application(clone, b.predictor)
    ledger = Ledger(b.app.store())
    ledger.configure("1")

    def forbidden(payload):
        raise AssertionError("Replay must not dispatch a live provider request")

    b.app.explanation = Explanations(
        b.app.store(),
        route(),
        PortableClient(ledger, forbidden, mode="replay_only", cache=cache),
    )
    b.client = TestClient(create_app(b.app, SECRET), base_url="http://localhost")
    page.reload()
    expect(page.locator("#feedback-title")).to_have_text("Правильно")
    page.locator("#explain-btn").click()
    expect(page.locator("#explanation-status")).to_have_text(
        "Очікувана форма — gemacht. Відповідь відповідає завданню."
    )
    b.snap("explanation-replay")
    assert len(b.app.store().events()) == 1
    with b.app.store().connection() as db:
        record = json.loads(
            db.execute("SELECT record_json FROM generation_calls").fetchone()[0]
        )
    assert record["billing_kind"] == "replay" and record["accrued_usd"] == "0"


def test_browser_typed_answer_limit_blocks_insertion_without_post(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    b.scoped("partizip_ii")
    field = page.locator("#answer")
    expect(field).to_be_visible()
    field.fill("x" * 255)
    page.locator('.char[data-char="ä"]').click()
    expect(field).to_have_value("x" * 255 + "ä")
    expect(page.locator("#answer-error")).to_have_count(0)
    field.fill("x" * 256)
    page.locator('.char[data-char="ä"]').click()
    expect(field).to_have_value("x" * 256)
    expect(page.locator("#answer-error")).to_contain_text("не більше 256")
    expect(field).to_be_focused()
    b.snap("field-limit")
    # Replacing a selected character keeps the answer at the limit.
    field.evaluate("el => el.setSelectionRange(0, 1)")
    page.locator('.char[data-char="ä"]').click()
    expect(field).to_have_value("ä" + "x" * 255)
    expect(page.locator("#answer-error")).to_have_count(0)
    # A programmatic value bypasses maxlength; the submit guard still stops the request.
    field.evaluate(
        "el => { el.value = 'x'.repeat(257); el.dispatchEvent(new Event('input', { bubbles: true })); }"
    )
    page.keyboard.press("Enter")
    expect(page.locator("#answer-error")).to_contain_text("не більше 256")
    assert [r for r in b.requests if r[1] == "/answers"] == []
    assert len(b.app.store().events()) == 0


def test_browser_blank_answer_error_clears_on_typing(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    b.scoped("partizip_ii")
    field = page.locator("#answer")
    expect(field).to_be_visible()
    page.keyboard.press("Enter")
    expect(field).to_have_attribute("aria-invalid", "true")
    expect(page.locator("#answer-error")).to_be_visible()
    b.snap("field-blank")
    assert [r for r in b.requests if r[1] == "/answers"] == []
    # Same node before and after each edit: no redraw while typing.
    field.evaluate("el => { el.dataset.probe = 'kept'; }")
    page.keyboard.type("g")
    expect(page.locator("#answer-error")).to_have_count(0)
    expect(page.locator("#answer[aria-invalid]")).to_have_count(0)
    assert field.evaluate("el => [el.dataset.probe, el.selectionStart, el.value]") == [
        "kept",
        1,
        "g",
    ]


def test_browser_blank_answer_error_clears_on_character_button(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    b.scoped("partizip_ii")
    field = page.locator("#answer")
    expect(field).to_be_visible()
    page.keyboard.press("Enter")
    expect(page.locator("#answer-error")).to_be_visible()
    field.evaluate("el => { el.dataset.probe = 'kept'; }")
    page.locator('.char[data-char="ä"]').click()
    expect(field).to_have_value("ä")
    expect(page.locator("#answer-error")).to_have_count(0)
    expect(page.locator("#answer[aria-invalid]")).to_have_count(0)
    assert field.evaluate("el => el.dataset.probe") == "kept"


def test_browser_spaced_correct_answer_is_sent_unchanged(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    b.scoped("partizip_ii")
    field = page.locator("#answer")
    expect(field).to_be_visible()
    field.fill("   ")
    page.keyboard.press("Enter")
    expect(page.locator("#answer-error")).to_be_visible()
    field.fill("  gemacht  ")
    expect(page.locator("#answer-error")).to_have_count(0)
    expect(page.locator("#answer[aria-invalid]")).to_have_count(0)
    page.keyboard.press("Enter")
    expect(page.locator("#feedback-title")).to_be_visible()
    posted = [json.loads(r[2]) for r in b.requests if r[1] == "/answers"]
    assert [body["raw_text"] for body in posted] == ["  gemacht  "]
    assert len(b.app.store().events()) == 1


def test_browser_rejected_saved_answer_is_restored_as_draft(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    b.scoped("partizip_ii")
    expect(page.locator("#answer")).to_be_visible()
    raw = "x" * 256 + "ä"
    # Seeded by an init script: the old page's pagehide persist would overwrite a plain localStorage write.
    page.add_init_script(
        "if (!sessionStorage.getItem('rejected-seed')) {"
        "const key = 'delearn-local-action-v1', saved = JSON.parse(localStorage.getItem(key) || 'null');"
        "if (saved && saved.item) {"
        "const it = saved.item;"
        "saved.pending = { key: crypto.randomUUID(), body: { presentation_id: it.presentation_id,"
        " exercise_id: it.exercise_id, exercise_revision: it.revision, kind: 'text', raw_text: "
        + json.dumps(raw)
        + ", choice_id: null, submitted_at_ms: Date.now(), elapsed_ms: 0, interruption_ms: 0 } };"
        "localStorage.setItem(key, JSON.stringify(saved));"
        "sessionStorage.setItem('rejected-seed', '1'); } }"
    )
    page.reload()
    expect(page.locator("#answer-error")).to_contain_text("Сервер не прийняв цю відповідь")
    expect(page.locator("#answer")).to_have_value(raw)
    expect(page.locator("#retry-btn")).to_have_count(0)
    b.snap("field-rejected-restored")
    assert [status for path, status, _ in b.responses if path == "/answers"] == [422]
    assert len(b.app.store().events()) == 0
    assert (
        page.evaluate("JSON.parse(localStorage.getItem('delearn-local-action-v1')).pending")
        is None
    )
    page.locator("#answer").fill("gemacht")
    page.keyboard.press("Enter")
    expect(page.locator("#feedback-title")).to_have_text("Правильно")
    assert json.loads([r for r in b.requests if r[1] == "/answers"][-1][2])["raw_text"] == "gemacht"
    assert len(b.app.store().events()) == 1
    page.locator("#continue-btn").click()
    expect(page.locator("#continue-btn")).not_to_be_attached()
    assert len(b.app.store().events()) == 2


@pytest.mark.parametrize("outcome", ["answered", "failed"])
def test_browser_explanation_keeps_report_draft_and_focus(browser_app, outcome):
    b, page = browser_app, browser_app.page
    b.login()
    b.scoped("praeteritum_strong")
    expect(page.locator("#answer")).to_be_focused()
    page.locator("#answer").fill("fahre")
    page.keyboard.press("Enter")
    expect(page.locator("#feedback-title")).to_have_text("Неправильно")
    b.hold = lambda path: path.endswith("/explanation")
    if outcome == "failed":
        b.drop = lambda path: path.endswith("/explanation")
    page.locator("#explain-btn").click()
    expect(page.locator("#explanation-status")).to_have_text("Завантажуємо пояснення…")
    page.locator("#flag-btn").click()
    expect(page.locator("#flag-reason")).to_be_focused()
    page.locator("#flag-reason").fill("Перевірте відмінювання")
    b.release()
    if outcome == "failed":
        expect(page.locator("#explanation-status")).to_contain_text(
            "Пояснення зараз недоступне"
        )
        expect(page.locator("#explain-btn")).to_be_enabled()
    else:
        expect(page.locator("#explanation-status")).to_contain_text(
            "Додаткове пояснення недоступне"
        )
        expect(page.locator("#explain-btn")).to_be_disabled()
    expect(page.locator("#flag-reason")).to_have_value("Перевірте відмінювання")
    expect(page.locator("#flag-reason")).to_be_focused()
    b.snap("report-draft-" + outcome)
    assert len(b.app.store().events()) == 1


def test_browser_optional_explanation_does_not_block_navigation_or_continue(
    browser_app,
):
    b, page = browser_app, browser_app.page
    b.login()
    b.scoped("praeteritum_strong")
    expect(page.locator("#answer")).to_be_focused()
    page.locator("#answer").fill("fahre")
    page.keyboard.press("Enter")
    expect(page.locator("#feedback-title")).to_have_text("Неправильно")
    b.hold = lambda path: path.endswith("/explanation")
    page.evaluate(
        "(() => { const b = document.getElementById('explain-btn'); b.click(); b.click(); })()"
    )
    expect(page.locator("#explain-btn")).to_be_disabled()
    expect(page.locator("#explanation-status")).to_have_text("Завантажуємо пояснення…")
    assert len([r for r in b.requests if r[1].endswith("/explanation")]) == 1
    # Header navigation works while the explanation is held: mouse, then keyboard.
    page.get_by_role("link", name="Прогрес", exact=True).click()
    expect(page.locator("#progress-title")).to_have_text("Прогрес")
    assert page.url.endswith("#/progress")
    page.go_back()
    expect(page.locator("#feedback-title")).to_have_text("Неправильно")
    expect(page.locator("#explain-btn")).to_be_disabled()
    page.get_by_role("link", name="Прогрес", exact=True).focus()
    page.keyboard.press("Enter")
    expect(page.locator("#progress-title")).to_have_text("Прогрес")
    page.go_back()
    expect(page.locator("#feedback-title")).to_have_text("Неправильно")
    # Continue completes once while the explanation is still held.
    page.locator("#continue-btn").click()
    expect(page.locator("#continue-btn")).to_have_count(0)
    assert sum(1 for r in b.requests if r[1].endswith("/ack")) == 1
    assert len(b.app.store().events()) == 2
    b.release()
    page.wait_for_timeout(200)
    assert page.locator("#explanation-status").count() == 0
    assert page.locator("#feedback-title").count() == 0
    assert sum(1 for r in b.requests if r[1].endswith("/ack")) == 1
    assert len(b.app.store().events()) == 2


def test_browser_route_headings_keep_visible_keyboard_focus(browser_app):
    b, page = browser_app, browser_app.page

    def assert_visible_focus(selector):
        expect(page.locator(selector)).to_be_focused()
        ring = page.eval_on_selector(
            selector,
            "el => { const s = getComputedStyle(el); "
            "return [el.matches(':focus-visible'), s.outlineStyle, s.outlineWidth]; }",
        )
        assert ring == [True, "solid", "3px"], (selector, ring)

    b.login()
    b.scoped("partizip_ii")
    expect(page.locator("#answer")).to_be_focused()
    page.locator(".skip-link").focus()
    page.keyboard.press("Enter")
    assert_visible_focus("#main")
    page.get_by_role("link", name="Прогрес", exact=True).focus()
    page.keyboard.press("Enter")
    assert_visible_focus("#progress-title")
    b.snap("focus-progress")
    page.get_by_role("link", name="Сесія", exact=True).focus()
    page.keyboard.press("Enter")
    expect(page.locator("#start-title")).to_be_visible()
    b.drop = lambda path: path == "/progress"
    page.get_by_role("link", name="Прогрес", exact=True).focus()
    page.keyboard.press("Enter")
    assert_visible_focus("#error-title")
    b.snap("focus-error")
    page.locator("#end-btn").focus()
    page.keyboard.press("Enter")
    assert_visible_focus("#summary-title")
    b.snap("focus-summary")


def test_browser_failed_progress_names_the_request_and_retries(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    b.drop = lambda path: path == "/progress"
    page.get_by_role("link", name="Прогрес", exact=True).click()
    expect(page.locator("#error-title")).to_have_text("Не вдалося виконати запит")
    b.snap("progress-error")
    page.locator("#retry-btn").click()
    expect(page.locator("#progress-title")).to_have_text("Ще немає даних")


def test_browser_failed_next_exercise_names_the_request_and_retries(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    b.drop = lambda path: path.endswith("/next")
    b.scoped("partizip_ii")
    expect(page.locator("#error-title")).to_have_text("Не вдалося виконати запит")
    page.locator("#retry-btn").click()
    expect(page.locator("#answer")).to_be_visible()


def test_browser_failed_answer_names_the_request(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    b.scoped("partizip_ii")
    expect(page.locator("#answer")).to_be_visible()
    page.locator("#answer").fill("gemacht")
    b.drop = lambda path: path == "/answers"
    page.keyboard.press("Enter")
    expect(page.locator("#error-title")).to_have_text("Не вдалося виконати запит")
    # The server stored the answer before the response was dropped.
    assert len(b.app.store().events()) == 1


def test_browser_failed_ack_names_the_request_and_retries(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    b.scoped("partizip_ii")
    expect(page.locator("#answer")).to_be_visible()
    page.locator("#answer").fill("gemacht")
    page.keyboard.press("Enter")
    expect(page.locator("#feedback-title")).to_have_text("Правильно")
    b.drop = lambda path: path.endswith("/ack")
    page.locator("#continue-btn").click()
    expect(page.locator("#error-title")).to_have_text("Не вдалося виконати запит")
    assert len(b.app.store().events()) == 2
    page.locator("#retry-btn").click()
    expect(page.locator("#error-title")).to_have_count(0)
    assert len(b.app.store().events()) == 2


def test_browser_progress_loader_does_not_mention_the_next_task(browser_app):
    b, page = browser_app, browser_app.page
    b.login()
    b.hold = lambda path: path == "/progress"
    page.get_by_role("link", name="Прогрес", exact=True).click()
    loader = page.locator(".status-line")
    expect(loader).to_contain_text("Завантажуємо дані…")
    assert "наступне" not in loader.inner_text()
    b.release()
    expect(page.locator("#progress-title")).to_have_text("Ще немає даних")
