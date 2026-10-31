"""The learning policy of a database: the original setup keeps its bytes and refuses a stacked database, a stacked
setup refuses a database written before it, and the migration of the stacked task records leaves old rows alone."""
import sqlite3

import pytest

from delearn.api.models import PredictorConfig
from delearn.api.service import Application
from delearn.lexical.gates import lexical_gates
from delearn.storage.database import migrate
from tests.e2e.support import SECRET, Clock, bundle, bundle_stacked, session, setup, stacked_setup, submit

pytestmark = pytest.mark.e2e


def dump_tables(path, skip=()):
    with sqlite3.connect(path) as db:
        names = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        return {n: db.execute(f"SELECT * FROM {n} ORDER BY 1,2").fetchall() for n in names if n not in skip}


def test_the_original_setup_writes_no_policy_record_and_no_task_rows(tmp_path):
    path = tmp_path / "old.sqlite"
    app, client, clock, surfaces = setup(path)
    sid = session(client, "noun_gender", format="type_form")
    exercise = client.get(f"/sessions/{sid}/next").json()
    result, _ = submit(client, clock, exercise, raw="Quatsch")
    assert result.status_code == 200
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM records WHERE family='AppPolicy'").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM app_tasks").fetchone()[0] == 0
        assert {r[0] for r in db.execute("SELECT json_extract(body,'$.model_policy_version') FROM events")} == {"learning_state_v1"}
        assert {r[0] for r in db.execute("SELECT json_extract(body,'$.credit_policy') FROM events")} == {"credit_policy_v1"}


def test_migrating_an_old_database_keeps_every_existing_row(tmp_path):
    path = tmp_path / "old.sqlite"
    app, client, clock, _ = setup(path)
    sid = session(client, "noun_gender", format="type_form")
    exercise = client.get(f"/sessions/{sid}/next").json()
    submit(client, clock, exercise, raw="Quatsch")
    # Take the stacked task tables away and migrate again, as an installation from before them would.
    with sqlite3.connect(path) as db:
        for table in ("app_task_answers", "app_task_presentations", "app_tasks"):
            db.execute(f"DROP TABLE {table}")
        db.execute("DELETE FROM migrations WHERE version=23")
    before = dump_tables(path)
    migrate(path)
    after = dump_tables(path, skip=("app_tasks", "app_task_presentations", "app_task_answers"))
    assert {k: v for k, v in after.items() if k != "migrations"} == {k: v for k, v in before.items() if k != "migrations"}
    assert dump_tables(path)["app_tasks"] == []
    Application(path, app.predictor)  # the old setup opens it and replays it


def test_a_stacked_setup_marks_a_new_database_and_the_original_setup_refuses_it(tmp_path):
    path = tmp_path / "new.sqlite"
    app, client, clock, bank = stacked_setup(path)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM records WHERE family='AppPolicy'").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM app_tasks").fetchone()[0] == sum(e.composite is not None for e in bank.entries)
    with pytest.raises(ValueError, match="stacked learning policy"):
        Application(path, app.predictor)
    Application(path, app.predictor, policy="learning_state_v2")  # reopening is fine


def test_a_stacked_setup_refuses_a_database_with_old_events(tmp_path):
    path = tmp_path / "old.sqlite"
    app, client, clock, _ = setup(path)
    sid = session(client, "noun_gender", format="type_form")
    submit(client, clock, client.get(f"/sessions/{sid}/next").json(), raw="Quatsch")
    with pytest.raises(ValueError, match="another learning policy"):
        Application(path, app.predictor, policy="learning_state_v2")


def test_the_original_setup_takes_no_stacked_task(tmp_path):
    bank, predictor = bundle_stacked()
    app = Application(tmp_path / "old.sqlite", predictor)
    with pytest.raises(ValueError):
        app.import_bank(bank)


def test_a_reimport_is_exact_or_refused(tmp_path):
    app, client, clock, bank = stacked_setup(tmp_path / "app.sqlite")
    assert app.import_bank(bank) == {"imported": len(bank.entries)}
    two_slot = next(e for e in bank.entries if e.composite is not None and len(e.composite.task.slots) == 2)
    changed = two_slot.model_copy(update={"composite": two_slot.composite.model_copy(update={"typing_shown": " + Dat"})})
    with pytest.raises(ValueError):
        app.import_bank(bank.model_copy(update={"entries": [changed]}))


def test_the_predictor_file_of_the_original_setup_has_no_policy_field():
    _, predictor, _ = bundle()
    base = {"model_sha256": "0" * 64, "encodings": []}
    assert "learning_policy" not in PredictorConfig(**base).model_dump(mode="json", exclude_defaults=False)
    assert PredictorConfig(**base, learning_policy="learning_state_v2").model_dump(mode="json")["learning_policy"] == "learning_state_v2"


def test_gates_follow_the_unit_ids_of_the_catalog():
    units = [
        "de:VERB:x|meaning.ukde.go.v1", "de:VERB:x|frame.go.v1", "de:VERB:x|aux.v1", "de:VERB:x|part2.v1", "de:VERB:x|praet.v1",
        "de:VERB:y|frame.stay.v1", "de:VERB:y|praet.v1", "de:NOUN:z|gender.v1",
    ]
    gates = lexical_gates(units)
    assert gates == {
        "de:VERB:x|frame.go.v1": (frozenset({"de:VERB:x|meaning.ukde.go.v1"}),),
        "de:VERB:x|praet.v1": (frozenset({"de:VERB:x|aux.v1"}), frozenset({"de:VERB:x|part2.v1"})),
    }
    # A prerequisite without a unit in the catalog gates nothing, and a gate never asks for proven knowledge.
    assert lexical_gates([]) == {}


def test_a_preterite_needs_any_one_auxiliary_unit_of_its_lemma_and_the_participle():
    units = ["de:VERB:x|aux.go.v1", "de:VERB:x|aux.stay.v1", "de:VERB:x|part2.v1", "de:VERB:x|praet.v1", "de:VERB:y|aux.v1", "de:VERB:y|praet.v1"]
    gates = lexical_gates(units)
    assert gates["de:VERB:x|praet.v1"] == (frozenset({"de:VERB:x|aux.go.v1", "de:VERB:x|aux.stay.v1"}), frozenset({"de:VERB:x|part2.v1"}))
    # No participle task in the catalog: that prerequisite adds no group.
    assert gates["de:VERB:y|praet.v1"] == (frozenset({"de:VERB:y|aux.v1"}),)


def mixed_setup(path):
    """A stacked setup whose bank holds one grammar item next to the lexical tasks."""
    from delearn.api.http import create_app
    from delearn.api.models import BankBundle
    from delearn.learning.predictor import FrozenHLR, UnitEncoding
    from delearn.repro import digest
    from fastapi.testclient import TestClient

    grammar, _, _ = bundle()
    lexical, _ = bundle_stacked()
    bank = BankBundle(entries=[grammar.entries[0], *lexical.entries])
    units = {}
    for entry in bank.entries:
        for unit in [entry.item.answer_key.target_units[0], *(s.unit for s in (entry.composite.task.slots if entry.composite else ()))]:
            units[unit.unit_id] = UnitEncoding(unit=unit)
    predictor = FrozenHLR(("bias", "unit_success", "unit_failure", "lemma_success", "lemma_failure"), (-1.0, 1.3, -0.25, 0.15, -0.1), list(units.values()),
                          model_sha256=digest("authored-control-coefficients"))
    app = Application(path, predictor, clock=Clock(), policy="learning_state_v2")
    app.import_bank(bank)
    client = TestClient(create_app(app, SECRET), headers={"Authorization": "Bearer " + SECRET})
    return app, client, grammar.entries[0].item.target_skill


def test_a_stacked_setup_accepts_the_new_kinds_in_a_session_and_advertises_them(tmp_path):
    app, client, grammar_skill = mixed_setup(tmp_path / "stacked.sqlite")
    scope = client.post("/scope/parse", json={"text": "Passiv"}).json()
    assert {"lex_gender", "lex_frame", grammar_skill} <= set(scope["allowed_skills"]) and "lex_gender" in scope["skill_labels"]
    for skill in ("lex_gender", "lex_frame", "lex_aux"):
        assert client.post("/sessions", json={"skills": [skill]}).status_code == 201
    assert client.post("/sessions", json={"skills": ["no_such_kind"]}).status_code == 422
    # A grammar skill selects the grammar item only and a lexical one only lexical tasks, whatever the bank holds.
    for skill, prefix in ((grammar_skill, False), ("lex_gender", True)):
        sid = client.post("/sessions", json={"skills": [skill], "budget_seconds": 600}).json()["id"]
        served = client.get(f"/sessions/{sid}/next")
        assert served.status_code == 200
        exercise = served.json()
        assert exercise["skill"]["id"] == skill and exercise["exercise_id"].startswith("lx-") == prefix
        for turn in range(4):
            # Whatever the session serves after an answer stays in the chosen kind: no lexical task rides in on a grammar session.
            result, _ = submit(client, app.clock, exercise, raw="Quatsch" if exercise["type"] == "typed" else None,
                               choice=exercise["options"][0]["id"] if exercise["type"] == "multiple_choice" else None, key=f"turn-{skill}-{turn}")
            assert result.status_code == 200, result.text
            assert client.post("/feedback/" + result.json()["answer_id"] + "/ack", json={"received_at_ms": app.clock.advance(), "elapsed_ms": 2000}).status_code == 200
            served = client.get(f"/sessions/{sid}/next")
            if served.status_code != 200:
                break
            exercise = served.json()
            assert exercise["skill"]["id"] == skill


def test_the_original_setup_still_refuses_the_new_kinds_and_does_not_advertise_them(tmp_path):
    app, client, clock, surfaces = setup(tmp_path / "old.sqlite")
    response = client.post("/sessions", json={"skills": ["lex_gender"]})
    assert response.status_code == 422 and response.json()["code"] == "invalid_request"
    scope = client.post("/scope/parse", json={"text": "Passiv"}).json()
    assert "lex_gender" not in scope["allowed_skills"] and "lex_gender" not in scope["skill_labels"]
    assert client.post("/sessions", json={"skills": ["noun_gender"]}).status_code == 201



@pytest.mark.parametrize("stacked_policy", [False, True])
def test_the_parsed_catalog_is_reused_until_the_bank_changes(tmp_path, stacked_policy):
    from delearn.api.models import BankBundle

    if stacked_policy:
        bank, predictor = bundle_stacked()
    else:
        bank, predictor, _ = bundle()
    app = Application(tmp_path / "catalog.sqlite", predictor, clock=Clock(), policy="learning_state_v2" if stacked_policy else "learning_state_v1")
    app.import_bank(BankBundle(entries=bank.entries[:1]))
    first = app.store().reducer
    assert len(first.keys) == 1
    # Requests share one parsed catalog while the bank is unchanged.
    assert app.store().reducer is first and app.store().reducer is first
    # Re-importing the same revisions changes nothing; new material is visible to the very next request.
    app.import_bank(BankBundle(entries=bank.entries[:1]))
    assert app.store().reducer is first
    app.import_bank(bank)
    second = app.store().reducer
    assert second is not first and len({k[0] for k in second.keys}) == len(bank.entries)
    assert app.store().reducer is second
    # Status changes are read from the database on every request, not from the parsed catalog.
    item = bank.entries[0].item.item_id
    with app.store().connection() as db:
        db.execute("UPDATE active_items SET status='quarantined' WHERE item_id=?", (item,))
        assert item not in {e[0].item_id for e in app.inventory(db)}
    assert app.store().reducer is second
