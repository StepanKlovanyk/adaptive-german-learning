"""Narrow-viewport layout: long answers stay inside the feedback card, the exercise
footer does not cover the answer controls, and summary captions wrap between
words inside their statistic boxes. Geometry is measured from rendered text,
not from the document width alone."""

import pytest
from playwright.sync_api import expect

from tests.e2e.test_browser_ui import browser_app

pytestmark = pytest.mark.e2e

LONG_ANSWER = "x" * 256
ANSWER_VIEWPORTS = [(1366, 768), (768, 1024), (390, 844), (360, 740), (320, 568), (740, 360)]
PHONE_VIEWPORTS = [(360, 740), (320, 568)]
SUMMARY_VIEWPORTS = [
    (320, 568), (359, 740), (360, 740), (390, 844), (420, 900),
    (740, 360), (768, 1024), (1366, 768),
]
TOLERANCE_PX = 0.1

# Text rectangles of every comparison cell, measured against the card's content box.
COMPARE_CELLS = """() => {
  const card = document.querySelector('.card');
  const style = getComputedStyle(card);
  const box = card.getBoundingClientRect();
  const inner = {
    left: box.left + parseFloat(style.borderLeftWidth) + parseFloat(style.paddingLeft),
    right: box.right - parseFloat(style.borderRightWidth) - parseFloat(style.paddingRight),
  };
  const cells = Array.from(document.querySelectorAll('.compare dt, .compare dd')).map(cell => {
    const range = document.createRange();
    range.selectNodeContents(cell);
    return {tag: cell.tagName, text: cell.textContent,
            rects: Array.from(range.getClientRects()).map(r => ({left: r.left, right: r.right}))};
  });
  return {inner, cells, documentWidth: document.documentElement.scrollWidth, viewport: innerWidth};
}"""

# Caption and word rectangles detect both overflow and breaks inside a word.
STAT_CAPTIONS = r"""() => Array.from(document.querySelectorAll('.stat')).map(stat => {
  const label = stat.querySelector('.stat-label');
  const style = getComputedStyle(stat);
  const box = stat.getBoundingClientRect();
  const inner = {
    left: box.left + parseFloat(style.borderLeftWidth) + parseFloat(style.paddingLeft),
    right: box.right - parseFloat(style.borderRightWidth) - parseFloat(style.paddingRight),
  };
  const range = document.createRange();
  range.selectNodeContents(label);
  const rects = Array.from(range.getClientRects()).map(r => ({left: r.left, right: r.right}));
  const words = Array.from(label.textContent.matchAll(/\S+/gu), match => {
    range.setStart(label.firstChild, match.index);
    range.setEnd(label.firstChild, match.index + match[0].length);
    return {text: match[0], rects: Array.from(range.getClientRects())
      .filter(r => r.width > 0 && r.height > 0)
      .map(r => ({left: r.left, right: r.right, top: r.top}))};
  });
  return {text: label.textContent, inner, rects, words};
})"""

# A control is unobscured when it is inside the viewport, the action row does not cover it
# (controls inside the action row itself are exempt), and hit testing at its corners and
# centre reaches the control. Corner probes sit inside the rounded corner, so a border
# radius does not send them to the parent. Scrolling can leave a bottom edge a fraction of
# a pixel outside the viewport, so the viewport check allows one CSS pixel.
UNOBSCURED = """(el) => {
  const box = el.getBoundingClientRect();
  const footerRow = document.querySelector('.footer-row');
  const footer = footerRow.getBoundingClientRect();
  const style = getComputedStyle(el);
  const radius = Math.max(...['borderTopLeftRadius', 'borderTopRightRadius',
    'borderBottomLeftRadius', 'borderBottomRightRadius'].map(p => parseFloat(style[p])));
  const inset = Math.min(radius + 1, box.width / 2 - 1, box.height / 2 - 1);
  const xs = [box.left + inset, (box.left + box.right) / 2, box.right - inset];
  const ys = [box.top + inset, (box.top + box.bottom) / 2, box.bottom - inset];
  const hits = [];
  const hitTags = [];
  for (const x of xs) for (const y of ys) {
    const hit = document.elementFromPoint(x, y);
    hits.push(hit !== null && el.contains(hit));
    hitTags.push(hit ? hit.tagName + '.' + hit.className : null);
  }
  const slack = 1;
  const overlapsFooter = box.left < footer.right && box.right > footer.left &&
    box.top < footer.bottom && box.bottom > footer.top;
  return {
    inViewport: box.top >= -slack && box.bottom <= innerHeight + slack,
    overlapsFooter: !footerRow.contains(el) && overlapsFooter,
    hitsOwn: hits.every(Boolean), hitTags,
    box: box.toJSON(), footer: footer.toJSON(),
  };
}"""


def _assert_rects_inside(cells, inner, label):
    for cell in cells:
        for rect in cell["rects"]:
            assert rect["left"] >= inner["left"] - TOLERANCE_PX, (label, cell, inner)
            assert rect["right"] <= inner["right"] + TOLERANCE_PX, (label, cell, inner)


def _assert_compare_contained(page, answer, label):
    measured = page.evaluate(COMPARE_CELLS)
    assert measured["documentWidth"] <= measured["viewport"], (label, measured)
    answers = [cell["text"] for cell in measured["cells"] if cell["tag"] == "DD"]
    assert answers[0] == answer, (label, answers)
    _assert_rects_inside(measured["cells"], measured["inner"], label)


def _assert_control_unobscured(locator, label, scroll):
    if scroll:
        locator.scroll_into_view_if_needed()
    state = locator.evaluate(UNOBSCURED)
    assert state["inViewport"], (label, state)
    assert not state["overlapsFooter"], (label, state)
    assert state["hitsOwn"], (label, state)


@pytest.mark.parametrize(
    "browser_app", ANSWER_VIEWPORTS, indirect=True,
    ids=[f"{w}x{h}" for w, h in ANSWER_VIEWPORTS],
)
@pytest.mark.parametrize("answer_kind", ["long", "wrong", "correct"])
def test_answer_comparison_stays_inside_feedback_card(browser_app, answer_kind):
    b, page = browser_app, browser_app.page
    size = f"{page.viewport_size['width']}x{page.viewport_size['height']}"
    answer = {
        "long": LONG_ANSWER,
        "wrong": "fahre",
        "correct": b.surfaces["praeteritum_strong"][0],
    }[answer_kind]
    b.login()
    b.scoped("praeteritum_strong")
    expect(page.locator("#answer")).to_be_focused()
    page.locator("#answer").fill(answer)
    page.keyboard.press("Enter")
    verdict = {
        "long": "Не зараховано",
        "wrong": "Неправильно",
        "correct": "Правильно",
    }[answer_kind]
    # The verdict heading starts with an aria-hidden icon glyph, so match the words only.
    expect(page.locator("#feedback-title")).to_contain_text(verdict)
    expect(page.locator("#continue-btn")).to_be_focused()
    _assert_compare_contained(page, answer, "initial " + size)
    b.snap(f"feedback-{answer_kind}-{size}")

    b.restart()
    page.reload()
    expect(page.locator("#feedback-title")).to_contain_text(verdict)
    _assert_compare_contained(page, answer, "reloaded " + size)

    page.locator("#flag-btn").click()
    expect(page.locator("#flag-reason")).to_be_visible()
    _assert_compare_contained(page, answer, "report form " + size)
    b.snap(f"feedback-report-{answer_kind}-{size}")


@pytest.mark.parametrize(
    "browser_app", PHONE_VIEWPORTS, indirect=True, ids=["360x740", "320x568"],
)
def test_typed_exercise_footer_does_not_cover_answer_field(browser_app):
    b, page = browser_app, browser_app.page
    size = f"{page.viewport_size['width']}x{page.viewport_size['height']}"
    b.login()
    b.scoped("partizip_ii", "type_form")
    field = page.locator("#answer")
    expect(field).to_be_focused()
    expect(page.locator(".footer-row")).to_have_count(1)
    # Initial render, before any scrolling: the focused field must be visible and uncovered.
    _assert_control_unobscured(field, "field initial " + size, scroll=False)
    b.snap(f"exercise-typed-footer-{size}")

    for char in page.locator(".char").all():
        _assert_control_unobscured(char, "character button " + size, scroll=True)
    _assert_control_unobscured(page.locator("#submit-btn"), "check button " + size, scroll=True)
    _assert_control_unobscured(page.locator("#dont-know"), "dont-know button " + size, scroll=True)

    # Rotation keeps the same guarantees; the field and the action row stay reachable.
    width, height = page.viewport_size["width"], page.viewport_size["height"]
    page.set_viewport_size({"width": height, "height": width})
    _assert_control_unobscured(field, "field rotated " + size, scroll=True)
    _assert_control_unobscured(page.locator("#submit-btn"), "check rotated " + size, scroll=True)
    page.set_viewport_size({"width": width, "height": height})
    _assert_control_unobscured(field, "field restored " + size, scroll=True)

    field.fill(b.surfaces["partizip_ii"][0])
    page.keyboard.press("Enter")
    expect(page.locator("#feedback-title")).to_have_text("Правильно")
    expect(page.locator("#continue-btn")).to_be_focused()


@pytest.mark.parametrize(
    "browser_app", PHONE_VIEWPORTS, indirect=True, ids=["360x740", "320x568"],
)
def test_session_start_field_is_not_covered_by_footer(browser_app):
    # The learner's real path: the start screen with its default budget, then the first exercise.
    b, page = browser_app, browser_app.page
    size = f"{page.viewport_size['width']}x{page.viewport_size['height']}"
    b.login()
    page.locator("#start-btn").click()
    # Automatic format: the first control is the answer field or, for a unit without answers yet, the first option.
    field = page.locator("#answer, .option").first
    expect(field).to_be_visible()
    _assert_control_unobscured(field, "session field initial " + size, scroll=False)
    b.snap(f"exercise-session-start-{size}")


@pytest.mark.parametrize(
    "browser_app", PHONE_VIEWPORTS, indirect=True, ids=["360x740", "320x568"],
)
def test_choice_exercise_footer_does_not_cover_options(browser_app):
    b, page = browser_app, browser_app.page
    size = f"{page.viewport_size['width']}x{page.viewport_size['height']}"
    b.login()
    b.scoped("passive_aux", "multiple_choice")
    expect(page.locator(".option").first).to_be_focused()
    expect(page.locator(".footer-row")).to_have_count(1)
    options = page.locator(".option")
    _assert_control_unobscured(options.first, "first option initial " + size, scroll=False)
    _assert_control_unobscured(options.last, "last option initial " + size, scroll=True)
    _assert_control_unobscured(page.locator("#submit-btn"), "check button " + size, scroll=True)
    page.keyboard.press("1")
    _assert_control_unobscured(page.locator("#submit-btn"), "check after selection " + size, scroll=True)
    page.locator("#submit-btn").click()
    expect(page.locator("#feedback-title")).to_be_visible()


@pytest.mark.parametrize(
    "browser_app", SUMMARY_VIEWPORTS, indirect=True,
    ids=[f"{w}x{h}" for w, h in SUMMARY_VIEWPORTS],
)
def test_summary_stat_captions_stay_inside_their_boxes(browser_app):
    b, page = browser_app, browser_app.page
    size = f"{page.viewport_size['width']}x{page.viewport_size['height']}"
    b.login()
    b.scoped("praeteritum_strong")
    expect(page.locator("#answer")).to_be_focused()
    page.locator("#answer").fill(b.surfaces["praeteritum_strong"][0])
    page.keyboard.press("Enter")
    expect(page.locator("#feedback-title")).to_have_text("Правильно")
    expect(page.locator("#continue-btn")).to_be_focused()
    page.keyboard.press("Enter")
    expect(page.locator("#summary-title")).to_be_visible()
    expect(page.locator(".stat-label")).to_have_text(
        ["відповідей", "правильних відповідей", "завдань завершено"]
    )
    page.evaluate("document.fonts.ready.then(() => true)")
    captions = page.evaluate(STAT_CAPTIONS)
    assert len(captions) == 3, captions
    for caption in captions:
        _assert_rects_inside([caption], caption["inner"], "caption " + size)
        for word in caption["words"]:
            # Browsers exposing word rectangles must place the whole word on one line.
            for rect in word["rects"][1:]:
                assert abs(rect["top"] - word["rects"][0]["top"]) <= TOLERANCE_PX, (
                    "word split across lines " + size, word,
                )
    b.snap(f"summary-captions-{size}")
