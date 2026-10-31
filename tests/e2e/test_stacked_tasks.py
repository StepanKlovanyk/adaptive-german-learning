"""Stacked lexical tasks end to end on a stacked setup: one- and two-slot tasks, choice and typing, per-slot credit,
feedback, retry, void and replay. Real service, store and HTTP boundary; no browser."""
import json
from contextlib import nullcontext
from unittest import mock
from uuid import uuid4

import pytest

from delearn.learning import stacking
from delearn.learning.stacking import partner_verdict

from delearn.api.service import Application
from fastapi.testclient import TestClient

from delearn.api.http import create_app
from delearn.lexical.leak import option_groups
from delearn.lexical.models import VERB_MEANING_INSTRUCTION
from tests.e2e.support import ack, stacked_setup

pytestmark = pytest.mark.e2e

MEANING = {"article": "de:NOUN:Bildschirm|meaning.ukde.screen.v1", "frame": "de:VERB:suchen|meaning.ukde.search.v1"}
ATTACHED = {"article": "de:NOUN:Bildschirm|gender.v1", "frame": "de:VERB:suchen|frame.search.v1"}
SLOTS = {"article": ["meaning", "article"], "frame": ["meaning", "frame"]}


def introduce(client, clock, unit, elapsed_ms=1000):
    """Show one unit once and answer "don't know": introduced is exposure, and it opens what waits for the unit."""
    sid = client.post("/sessions", json={"budget_seconds": 600, "unit_ids": [unit], "format": "multiple_choice"}).json()["id"]
    exercise = client.get(f"/sessions/{sid}/next").json()
    result = post(client, clock, exercise, kind="dont_know", key="introduce-" + unit + uuid4().hex, elapsed_ms=elapsed_ms)[0].json()
    acknowledged = client.post(f"/feedback/{result['answer_id']}/ack", json={"received_at_ms": clock.advance(), "elapsed_ms": elapsed_ms + 1000 if elapsed_ms > 1 else 1})
    assert acknowledged.status_code == 200, acknowledged.text


def serve(client, slot_ids, units, fmt, tries=24, clock=None, elapsed_ms=1000):
    """The first stacked presentation with the given slots; the scheduler picks per session, so sessions are tried.

    A frame waits for the meaning of its sense, also inside one task, so with a clock both units are introduced first. The
    scheduler then serves the pair once the attachment adds gain; whether the rate rule would is not under test here."""
    frame = clock is not None and slot_ids[-1] == "frame"
    if frame:
        for unit in units:
            introduce(client, clock, unit, elapsed_ms)
    with mock.patch.object(stacking, "partner_verdict", lambda rule, *args: partner_verdict("positive", *args)) if frame else nullcontext():
        for _ in range(tries):
            sid = client.post("/sessions", json={"budget_seconds": 600, "unit_ids": units, "format": fmt}).json()["id"]
            response = client.get(f"/sessions/{sid}/next")
            if response.status_code == 200 and response.json()["type"] == "stacked" and [s["slot_id"] for s in response.json()["slots"]] == slot_ids:
                return sid, response.json()
    pytest.fail(f"No stacked task with slots {slot_ids} was served")


def entry_of(bank, exercise):
    return next(e for e in bank.entries if e.exercise.exercise_id == exercise["exercise_id"])


def answers(bank, exercise, *, wrong=()):
    """One value per control: the right one, or a wrong one for the slots named in ``wrong``."""
    entry = entry_of(bank, exercise)
    composite = entry.composite
    groups = option_groups(composite)
    slots = {s.slot_id: s for s in composite.task.slots}
    values = {}
    for shown in exercise["slots"]:
        slot_id = shown["slot_id"]
        for control in shown["controls"]:
            control_id = control["control_id"]
            if control["options"] is None:
                values[control_id] = "Quatsch" if slot_id in wrong else slots[slot_id].key.canonical_answer
                continue
            sub = control_id.split(".")[1] if "." in control_id else None
            right = next(o.surface for o in groups[(slot_id, sub)] if o.correct)
            chosen = next(o["id"] for o in control["options"] if (o["text"] != right) == (slot_id in wrong))
            values[control_id] = chosen
    return values


def post(client, clock, exercise, *, values=None, kind="slots", key="request", elapsed_ms=1000):
    body = {
        "presentation_id": exercise["presentation_id"],
        "exercise_id": exercise["exercise_id"],
        "exercise_revision": exercise["revision"],
        "kind": kind,
        "submitted_at_ms": clock.advance(),
        "elapsed_ms": elapsed_ms,
    }
    if values is not None:
        body["values"] = values
    return client.post("/answers", json=body, headers={"Idempotency-Key": key}), body


def statuses(result):
    return [row["status"] for row in result["slots"]]


def scored(app):
    return [e for e in app.store().events() if e.kind == "answer_scored"]


@pytest.mark.parametrize("shape", ["article", "frame"])
@pytest.mark.parametrize("fmt", ["multiple_choice", "type_form"])
def test_two_slot_task_is_served_credited_and_replayed(tmp_path, shape, fmt):
    app, client, clock, bank = stacked_setup(tmp_path / "app.sqlite")
    sid, exercise = serve(client, SLOTS[shape], [MEANING[shape], ATTACHED[shape]], fmt, clock=clock)
    assert client.get(f"/sessions/{sid}/next").json() == exercise
    # One exercise: the sentence is in segments with a slot marker per slot, each slot with its own controls.
    assert sorted(seg["slot"] for seg in exercise["segments"] if "slot" in seg) == sorted(SLOTS[shape])
    controls = [c["control_id"] for s in exercise["slots"] for c in s["controls"]]
    assert len(controls) == len(set(controls)) and (fmt == "type_form") == all(c["options"] is None for s in exercise["slots"] for c in s["controls"])
    # Nothing that identifies a unit, a certificate or a right option reaches the client.
    text = json.dumps(exercise, ensure_ascii=False)
    assert not [w for w in ("de:", "st-", "correct", "certificate", "evidence", "rule_id", "unit_id", "canonical", "accepted") if w in text]
    composite = entry_of(bank, exercise).composite
    internal = {o.choice_id for o in composite.certificate.options} | {c.choice_id for s in composite.task.slots for c in s.choices}
    assert not [i for i in internal if i in text]

    response, _ = post(client, clock, exercise, values=answers(bank, exercise))
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["verdict"] == "correct" and statuses(result) == ["ok", "ok"]
    assert [r["slot_id"] for r in result["slots"]] == SLOTS[shape] and all(r["accepted"] and r["filled"] for r in result["slots"])
    event = scored(app)[-1]
    assert (event.credit_policy, event.model_policy_version) == ("credit_policy_v2", "learning_state_v2")
    assert set(event.presented_modes) == set(SLOTS[shape]) and set(event.presented_modes.values()) == {fmt}
    assert {a.unit_id for a in event.atoms} == {MEANING[shape], ATTACHED[shape]}
    assert all(a.outcome == "success" for a in event.atoms if a.skill is None)
    assert client.post(f"/answers/{result['answer_id']}/explanation").status_code == 200
    assert ack(client, clock, result).status_code == 200
    feedback = [e for e in app.store().events() if e.kind == "feedback_received"][-1:]
    assert [(e.credit_policy, e.presented_modes) for e in feedback] == [("credit_policy_v2", None)]
    assert sorted(feedback[0].exposure_unit_ids) == sorted([MEANING[shape], ATTACHED[shape]])
    words = {w["unit_id"] for w in client.get("/progress").json()["words"]}
    assert {MEANING[shape], ATTACHED[shape]} <= words
    assert client.post("/state/replay").json()["equal"] is True


@pytest.mark.parametrize("fmt", ["multiple_choice", "type_form"])
def test_a_wrong_anchor_leaves_the_attached_slot_neutral(tmp_path, fmt):
    app, client, clock, bank = stacked_setup(tmp_path / "app.sqlite")
    _, exercise = serve(client, SLOTS["article"], [MEANING["article"], ATTACHED["article"]], fmt)
    result = post(client, clock, exercise, values=answers(bank, exercise, wrong=("meaning",)))[0].json()
    assert result["verdict"] == "incorrect" and statuses(result) == ["error", "neutral"]
    assert "Не оцінювалося" in result["slots"][1]["note"]
    event = scored(app)[-1]
    outcomes = {a.unit_id: a.outcome for a in event.atoms if a.skill is None}
    assert outcomes == {MEANING["article"]: "failure", ATTACHED["article"]: "neutral"}
    assert ack(client, clock, result).status_code == 200
    assert client.post("/state/replay").json()["equal"] is True


@pytest.mark.parametrize("shape", ["article", "frame"])
@pytest.mark.parametrize("fmt", ["multiple_choice", "type_form"])
def test_a_wrong_attached_slot_is_credited_alone(tmp_path, shape, fmt):
    app, client, clock, bank = stacked_setup(tmp_path / "app.sqlite")
    _, exercise = serve(client, SLOTS[shape], [MEANING[shape], ATTACHED[shape]], fmt, clock=clock)
    result = post(client, clock, exercise, values=answers(bank, exercise, wrong=(SLOTS[shape][1],)))[0].json()
    assert result["verdict"] == "incorrect" and statuses(result) == ["ok", "error"]
    event = scored(app)[-1]
    outcomes = {a.unit_id: a.outcome for a in event.atoms if a.skill is None}
    assert outcomes == {MEANING[shape]: "success", ATTACHED[shape]: "failure"}
    assert ack(client, clock, result).status_code == 200
    assert client.post("/state/replay").json()["equal"] is True


def test_a_sub_choice_is_credited_by_itself(tmp_path):
    app, client, clock, bank = stacked_setup(tmp_path / "app.sqlite")
    _, exercise = serve(client, SLOTS["frame"], [MEANING["frame"], ATTACHED["frame"]], "multiple_choice", clock=clock)
    entry = entry_of(bank, exercise)
    right = answers(bank, exercise)
    # The anchor's word is right, its reflexivity is wrong: the slot fails, the attached slot is not asked.
    groups = option_groups(entry.composite)
    reflexive = next(c for c in exercise["slots"][0]["controls"] if c["control_id"] == "meaning.reflexive")
    correct = next(o.surface for o in groups[("meaning", "reflexive")] if o.correct)
    right["meaning.reflexive"] = next(o["id"] for o in reflexive["options"] if o["text"] != correct)
    result = post(client, clock, exercise, values=right)[0].json()
    assert statuses(result) == ["error", "neutral"]
    rows = {r["feature"]: r["status"] for r in result["slots"][0]["diagnosis"]}
    assert rows == {"Німецьке слово": "ok", "Зворотність": "error"}
    assert ack(client, clock, result).status_code == 200


@pytest.mark.parametrize("fmt", ["multiple_choice", "type_form"])
def test_dont_know_fails_the_anchor_and_leaves_the_attached_slot_neutral(tmp_path, fmt):
    app, client, clock, bank = stacked_setup(tmp_path / "app.sqlite")
    _, exercise = serve(client, SLOTS["article"], [MEANING["article"], ATTACHED["article"]], fmt)
    response, _ = post(client, clock, exercise, kind="dont_know")
    result = response.json()
    assert response.status_code == 200 and result["verdict"] == "incorrect" and statuses(result) == ["error", "neutral"]
    event = scored(app)[-1]
    assert {a.unit_id: a.outcome for a in event.atoms if a.skill is None} == {MEANING["article"]: "failure", ATTACHED["article"]: "neutral"}
    assert ack(client, clock, result).status_code == 200
    assert client.post("/state/replay").json()["equal"] is True


def test_retry_is_idempotent_and_a_second_answer_is_stale(tmp_path):
    app, client, clock, bank = stacked_setup(tmp_path / "app.sqlite")
    _, exercise = serve(client, SLOTS["article"], [MEANING["article"], ATTACHED["article"]], "multiple_choice")
    values = answers(bank, exercise)
    first, body = post(client, clock, exercise, values=values, key="same")
    again = client.post("/answers", json=body, headers={"Idempotency-Key": "same"})
    assert again.status_code == 200 and again.json() == first.json() and len(scored(app)) == 1
    other = dict(body, elapsed_ms=2000)
    assert client.post("/answers", json=other, headers={"Idempotency-Key": "same"}).status_code == 409
    stale, _ = post(client, clock, exercise, values=answers(bank, exercise, wrong=("meaning",)), key="other")
    assert stale.status_code == 409 and stale.json()["code"] == "stale_presentation" and len(scored(app)) == 1


def test_answers_that_do_not_fit_the_presentation_are_refused_at_the_boundary(tmp_path):
    app, client, clock, bank = stacked_setup(tmp_path / "app.sqlite")
    _, exercise = serve(client, SLOTS["article"], [MEANING["article"], ATTACHED["article"]], "multiple_choice")
    values = answers(bank, exercise)
    first = next(iter(values))
    for bad in (
        {k: v for k, v in values.items() if k != first},
        {**values, "extra": "x"},
        {**values, first: "not-an-alias"},
        {**values, first: " "},
    ):
        assert post(client, clock, exercise, values=bad, key="bad")[0].status_code in {422}
    # A text or a choice does not answer a stacked task, and values do not answer an ordinary one.
    assert post(client, clock, exercise, kind="text", values=None, key="bad")[0].status_code == 422
    assert not scored(app)
    _, ordinary = serve_ordinary(client)
    assert post(client, clock, ordinary, values={"gap": "x"}, key="bad2")[0].status_code == 422


def serve_ordinary(client):
    sid = client.post("/sessions", json={"budget_seconds": 600, "unit_ids": ["de:NOUN:Bildschirm|gender.v1"], "format": "multiple_choice"}).json()["id"]
    response = client.get(f"/sessions/{sid}/next")
    assert response.status_code == 200 and response.json()["type"] == "multiple_choice"
    return sid, response.json()


@pytest.mark.parametrize("fmt", ["multiple_choice", "type_form"])
def test_one_slot_stacked_entries_are_served_alone(tmp_path, fmt):
    app, client, clock, bank = stacked_setup(tmp_path / "app.sqlite")
    # The anchor of a two-slot entry on its own, and a frame task (one slot) once the meaning of its sense is introduced.
    for units, slot_ids in (
        ([MEANING["article"]], ["meaning"]),
        (["de:VERB:warten|meaning.ukde.wait.v1"], ["meaning"]),
        (["de:VERB:warten|frame.wait.v1"], ["gap"]),
    ):
        _, exercise = serve(client, slot_ids, units, fmt)
        text = json.dumps(exercise, ensure_ascii=False)
        # The attached fact is not asked and does not show.
        assert not [w for w in ('"der"', '"die"', '"das"') if w in text] or slot_ids == ["gap"]
        result = post(client, clock, exercise, values=answers(bank, exercise), key="one-" + units[0])[0].json()
        assert result["verdict"] == "correct" and statuses(result) == ["ok"]
        assert ack(client, clock, result).status_code == 200
    assert sorted(tuple(e.presented_modes) for e in scored(app)) == [("gap",), ("meaning",), ("meaning",)]
    assert client.post("/state/replay").json()["equal"] is True


def test_typed_frame_shows_the_case_next_to_the_input(tmp_path):
    app, client, clock, bank = stacked_setup(tmp_path / "app.sqlite")
    _, exercise = serve(client, SLOTS["frame"], [MEANING["frame"], ATTACHED["frame"]], "type_form", clock=clock)
    assert exercise["segments"][-1]["text"] == entry_of(bank, exercise).composite.typing_shown


def test_a_flag_voids_a_stacked_answer_and_the_replay_still_matches(tmp_path):
    path = tmp_path / "app.sqlite"
    app, client, clock, bank = stacked_setup(path)
    _, exercise = serve(client, SLOTS["article"], [MEANING["article"], ATTACHED["article"]], "multiple_choice")
    result = post(client, clock, exercise, values=answers(bank, exercise))[0].json()
    assert ack(client, clock, result).status_code == 200
    before = client.get("/progress").json()
    assert before["words"]
    flagged = client.post(f"/bank/{result['item_id']}/flag", json={"revision": 1, "reason": "test", "void_evidence": True})
    assert flagged.status_code == 200
    voided = [e for e in app.store().events() if e.kind == "evidence_voided"]
    assert len(voided) == 1 and (voided[0].model_policy_version, voided[0].credit_policy, voided[0].presented_modes) == ("learning_state_v2", "credit_policy_v2", None)
    assert client.get("/progress").json()["words"] == []
    assert client.post("/state/replay").json()["equal"] is True
    # A restart rebuilds the same state from the log, task records included.
    Application(path, app.predictor, policy="learning_state_v2")
    # The quarantined entry is not served again.
    sid = client.post("/sessions", json={"budget_seconds": 600, "unit_ids": [MEANING["article"]], "format": "multiple_choice"}).json()["id"]
    assert client.get(f"/sessions/{sid}/next").status_code != 200


def test_a_unit_waits_for_its_prerequisites_to_be_introduced_not_known(tmp_path):
    app, client, clock, bank = stacked_setup(tmp_path / "app.sqlite")
    aux, part2, praet = ("de:VERB:suchen|aux.v1", "de:VERB:suchen|part2.v1", "de:VERB:suchen|praet.v1")

    def serve_unit(unit, fmt="multiple_choice"):
        sid = client.post("/sessions", json={"budget_seconds": 600, "unit_ids": [unit], "format": fmt}).json()["id"]
        return client.get(f"/sessions/{sid}/next")

    assert serve_unit(praet).status_code == 204
    for unit in (aux, part2):
        response = serve_unit(unit)
        assert response.status_code == 200
        exercise = response.json()
        # Introduced is enough: the answer is wrong, the unit still opens the gate once its feedback is acknowledged.
        wrong = post(client, clock, exercise, kind="dont_know", key="gate-" + unit)[0].json()
        assert ack(client, clock, wrong).status_code == 200
    assert serve_unit(praet).status_code == 200


def test_a_frame_never_opens_with_its_meaning_in_the_same_task(tmp_path):
    app, client, clock, bank = stacked_setup(tmp_path / "app.sqlite")
    # Neither unit is introduced: the meaning alone is served, never the frame and never the pair, however the rate rule stands.
    with mock.patch.object(stacking, "partner_verdict", lambda rule, *args: partner_verdict("positive", *args)):
        for fmt in ("multiple_choice", "type_form"):
            sid = client.post("/sessions", json={"budget_seconds": 600, "unit_ids": [MEANING["frame"], ATTACHED["frame"]], "format": fmt}).json()["id"]
            exercise = client.get(f"/sessions/{sid}/next").json()
            assert [s["slot_id"] for s in exercise["slots"]] == ["meaning"]


def test_the_noun_slot_of_an_article_task_is_filled_bare_and_a_reload_agrees(tmp_path):
    app, client, clock, bank = stacked_setup(tmp_path / "app.sqlite")
    sid, exercise = serve(client, SLOTS["article"], [MEANING["article"], ATTACHED["article"]], "multiple_choice")
    result = post(client, clock, exercise, values=answers(bank, exercise))[0].json()
    assert [r["filled"] for r in result["slots"]] == ["Bildschirm", "der"]
    assert result["slots"][0]["accepted"] == ["Bildschirm"] and result["filled"] == "Bildschirm · der"
    assert "der der" not in json.dumps(result, ensure_ascii=False)
    assert client.get(f"/sessions/{sid}").json()["pending_feedback"] == result
    # Typed, the anchor's feedback fact shows the bare noun too.
    _, typed = serve(client, SLOTS["article"], [MEANING["article"], ATTACHED["article"]], "type_form")
    typed_result = post(client, clock, typed, values=answers(bank, typed), key="typed")[0].json()
    assert "der Bildschirm" not in typed_result["slots"][0]["facts"][1]["statement"] and "«Bildschirm»" in typed_result["slots"][0]["facts"][1]["statement"]


def test_the_instruction_of_a_typed_verb_meaning_task_does_not_say_whether_the_verb_is_reflexive(tmp_path):
    app, client, clock, bank = stacked_setup(tmp_path / "app.sqlite")
    shown = {}
    for name, units, slot_ids in (("plain", [MEANING["frame"]], ["meaning"]), ("noun", [MEANING["article"]], ["meaning"]),
                                  ("reflexive", ["de:VERB:vorbereiten|meaning.ukde.prepare.oneself.v1"], ["meaning"])):
        _, exercise = serve(client, slot_ids, units, "type_form")
        shown[name] = exercise["slots"][0]["instruction"]
    assert shown["plain"] == shown["reflexive"] == VERB_MEANING_INSTRUCTION
    assert shown["noun"] == "Введіть німецький іменник без артикля."
    # The anchor of a pair reads the same.
    _, pair = serve(client, SLOTS["frame"], [MEANING["frame"], ATTACHED["frame"]], "type_form", clock=clock)
    assert pair["slots"][0]["instruction"] == VERB_MEANING_INSTRUCTION


def test_an_ordinary_verb_translation_item_gets_the_shared_instruction_only_on_a_stacked_setup(tmp_path):
    from delearn.api.service import Application as App
    from tests.e2e.support import Clock, SECRET, bundle_with_translation, session
    from tests.e2e.test_translation_tasks import serve as serve_translation

    texts = {}
    for policy in ("learning_state_v1", "learning_state_v2"):
        bank, predictor, _ = bundle_with_translation()
        app = App(tmp_path / (policy + ".sqlite"), predictor, clock=Clock(), policy=policy)
        app.import_bank(bank)
        client = TestClient(create_app(app, SECRET), headers={"Authorization": "Bearer " + SECRET})
        verb = next(e for e in bank.entries if e.item.target_skill == "translate_uk_de" and e.item.answer_key.target_units[0].form.pos == "VERB")
        sid = client.post("/sessions", json={"budget_seconds": 600, "unit_ids": [verb.item.answer_key.target_units[0].unit_id], "format": "type_form"}).json()["id"]
        texts[policy] = client.get(f"/sessions/{sid}/next").json()["instruction"]
    assert texts["learning_state_v1"] == "Введіть німецьке дієслово в інфінітиві."
    assert texts["learning_state_v2"] == VERB_MEANING_INSTRUCTION


def test_the_record_of_a_reflexive_verb_answer_agrees_with_its_credit(tmp_path):
    app, client, clock, bank = stacked_setup(tmp_path / "app.sqlite")
    meaning, attached = "de:VERB:vorbereiten|meaning.ukde.prepare.oneself.v1", "de:VERB:vorbereiten|frame.prepare.oneself.v1"
    outcomes = {}
    for name, wrong in (("right", ()), ("no sich", ("reflexive",))):
        _, exercise = serve(client, SLOTS["frame"], [meaning, attached], "multiple_choice", clock=clock, tries=24)
        values = answers(bank, exercise)
        if wrong:
            right = next(o.surface for o in option_groups(entry_of(bank, exercise).composite)[("meaning", "reflexive")] if o.correct)
            control = next(c for c in exercise["slots"][0]["controls"] if c["control_id"] == "meaning.reflexive")
            values["meaning.reflexive"] = next(o["id"] for o in control["options"] if o["text"] != right)
        result = post(client, clock, exercise, values=values, key=name)[0].json()
        record, diagnosis = app.store().get_answer(result["answer_id"])
        outcomes[name] = (result["slots"][0]["status"], record.raw_text, diagnosis.outcome, result["feature_diagnosis"]["outcome"])
        assert ack(client, clock, result).status_code == 200
    assert outcomes["right"] == ("ok", "sich vorbereiten", "correct", "correct")
    assert outcomes["no sich"][0] == "error" and outcomes["no sich"][1] == "vorbereiten" and outcomes["no sich"][2] != "correct"
