"""Translation tasks through the API on a fresh database: one task per direction, no answer in the public payload."""
import json

import pytest
from fastapi.testclient import TestClient

from delearn.api.http import create_app
from delearn.api.service import Application
from tests.e2e.support import SECRET, Clock, ack, bundle_with_translation, session, submit

pytestmark = pytest.mark.e2e

def translation_setup(path):
    bank, predictor, _ = bundle_with_translation()
    clock = Clock()
    application = Application(path, predictor, clock=clock)
    application.import_bank(bank)
    client = TestClient(create_app(application, SECRET))
    client.headers["Authorization"] = "Bearer " + SECRET
    return application, client, clock, {e.exercise.exercise_id: e for e in bank.entries if e.item.target_skill.startswith("translate_")}


def serve(client, kind):
    sid = session(client, kind)
    response = client.get(f"/sessions/{sid}/next")
    assert response.status_code == 200, response.text
    return sid, response.json()


@pytest.mark.parametrize("kind, prompt_lang, answer_lang", [("translate_uk_de", "uk", "de"), ("translate_de_uk", "de", "uk")])
def test_one_task_per_direction_is_served_answered_and_acknowledged(tmp_path, kind, prompt_lang, answer_lang):
    app, client, clock, tasks = translation_setup(tmp_path / "app.sqlite")
    sid, exercise = serve(client, kind)
    entry = tasks[exercise["exercise_id"]]
    key = entry.item.answer_key
    facts = entry.material.translation
    assert exercise["format"] == "type_form" and exercise["options"] == [] and exercise["hint"] is None
    assert exercise["target_lemma"] is None and exercise["skill"] == {"id": kind, "label": exercise["skill"]["label"], "before": None, "ci": None}
    assert (exercise["prompt_lang"], exercise["answer_lang"]) == (prompt_lang, answer_lang)
    assert exercise["before"] == facts.prompt + " — " and exercise["after"] == ""
    assert exercise["instruction"].startswith("Введіть")
    # Nothing in the payload reveals an answer: neither the dictionary answers nor the displayed German form.
    text = json.dumps(exercise, ensure_ascii=False).casefold()
    secrets = {*key.accepted_answers, key.canonical_answer, *facts.ai_answers, facts.display if kind == "translate_uk_de" else ""} - {""}
    assert secrets and not [s for s in secrets if s.casefold() in text]
    assert not {"answer_key", "accepted", "canonical_answer", "ai_answers", "translation", "display"} & set(exercise)
    assert client.get(f"/sessions/{sid}/next").json() == exercise

    result, _ = submit(client, clock, exercise, raw=key.canonical_answer)
    assert result.status_code == 200, result.text
    result = result.json()
    assert result["verdict"] == "correct" and result["features"] == []
    assert result["skill"]["before"] is None and result["skill"]["after"] is None
    assert [row["status"] for row in result["diagnosis"]] == ["ok"]
    assert ack(client, clock, result).status_code == 200
    assert client.post("/state/replay").status_code == 200


def test_a_wrong_answer_is_a_failure_and_shows_the_expected_answer_with_the_article(tmp_path):
    app, client, clock, tasks = translation_setup(tmp_path / "app.sqlite")
    _, exercise = serve(client, "translate_uk_de")
    entry = tasks[exercise["exercise_id"]]
    result, _ = submit(client, clock, exercise, raw="Quatsch")
    result = result.json()
    assert result["verdict"] == "incorrect" and [row["status"] for row in result["diagnosis"]] == ["error"]
    assert entry.material.translation.display in json.dumps(result, ensure_ascii=False)
    assert ack(client, clock, result).status_code == 200


def test_a_model_written_translation_is_neutral_for_the_learner_record(tmp_path):
    app, client, clock, tasks = translation_setup(tmp_path / "app.sqlite")
    sid = session(client, "translate_de_uk")
    exercise = None
    for turn in range(6):
        exercise = client.get(f"/sessions/{sid}/next").json()
        if tasks[exercise["exercise_id"]].material.translation.ai_answers:
            break
        # The order of units in a session is not fixed, so each skipped one is its own request.
        result, _ = submit(client, clock, exercise, raw="стіл", key=f"skip-{turn}")
        assert ack(client, clock, result.json()).status_code == 200
    entry = tasks[exercise["exercise_id"]]
    result, _ = submit(client, clock, exercise, raw=entry.material.translation.ai_answers[0])
    result = result.json()
    assert result["verdict"] == "unknown" and [row["status"] for row in result["diagnosis"]] == ["unknown"]
    assert "не враховано як помилку" in json.dumps(result, ensure_ascii=False)


def test_translation_kinds_are_listed_as_focus_scopes(tmp_path):
    app, client, clock, tasks = translation_setup(tmp_path / "app.sqlite")
    scope = client.post("/scope/parse", json={"text": "переклад німецькою"}).json()
    assert "translate_uk_de" in scope["allowed_skills"] and "translate_de_uk" in scope["allowed_skills"]
    assert scope["skill_labels"]["translate_de_uk"] == "Переклад з німецької на українську"
    response = client.post("/sessions", json={"budget_seconds": 600, "skills": ["not_a_kind"], "format": "auto"})
    assert response.status_code == 422
