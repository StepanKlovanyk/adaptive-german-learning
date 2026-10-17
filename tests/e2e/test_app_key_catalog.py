"""Admission, not retained generation drafts, defines app recall keys."""

import pytest

from delearn.api.service import Application
from delearn.domain.boundaries import contract_hash, template_hash
from delearn.storage.repository import Store, encoded
from tests.e2e.support import bundle, session, setup, submit


def unpublished(entry, status):
    unit = entry.item.answer_key.target_units[0]
    unit = unit.model_copy(
        update={
            "form_id": "unpublished.v1",
            "unit_id": unit.lemma_id + "|unpublished.v1",
        }
    )
    item_id = "unpublished-" + status
    key = entry.item.answer_key.model_copy(
        update={
            "key_id": item_id + "-key",
            "exercise_id": item_id,
            "target_units": [unit],
            "distractors": [],
        }
    )
    key = key.model_copy(update={"contract_sha256": contract_hash(key)})
    exercise = entry.exercise.model_copy(
        update={"exercise_id": item_id, "format": "type_form", "choices": []}
    )
    item = entry.item.model_copy(
        update={
            "item_id": item_id,
            "status": status,
            "answer_key": key,
            "exercise_template_sha256": template_hash(exercise),
            "validation": [],
            "quarantine_reason": "not_admitted" if status == "quarantined" else None,
        }
    )
    return item, exercise


@pytest.mark.parametrize("status", ["pending", "quarantined"])
def test_unpublished_generation_units_do_not_expand_app_catalog(tmp_path, status):
    app, _, clock, _ = setup(tmp_path / "app.sqlite")
    bank, _, _ = bundle()
    item, exercise = unpublished(bank.entries[0], status)
    assert item.answer_key.target_units[0].unit_id not in app.predictor.encodings
    Store(app.path).put_item(item, exercise)
    restarted = Application(app.path, app.predictor, clock=clock)
    assert (item.item_id, 1) not in restarted.store().reducer.keys
    assert len(restarted.store().reducer.keys) == len(bank.entries)


def test_published_units_still_require_model_catalog_coverage(tmp_path):
    app, _, clock, _ = setup(tmp_path / "app.sqlite")
    bank, _, _ = bundle()
    item, exercise = unpublished(bank.entries[0], "pending")
    store = Store(app.path)
    store.put_item(item, exercise)
    with store.connection() as db:
        db.execute(
            "INSERT INTO app_materials VALUES (?,?,?)",
            (item.item_id, 1, encoded(bank.entries[0].material)),
        )
    with pytest.raises(ValueError, match="outside the model catalog"):
        Application(app.path, app.predictor, clock=clock)


def test_flagged_published_keys_remain_available_for_replay(tmp_path):
    app, client, clock, _ = setup(tmp_path / "app.sqlite")
    sid = session(client, "partizip_ii")
    exercise = client.get(f"/sessions/{sid}/next").json()
    response, _ = submit(client, clock, exercise, raw="gemacht")
    assert response.status_code == 200
    flag = client.post(
        "/bank/" + exercise["exercise_id"] + "/flag",
        json={"revision": 1, "reason": "Review"},
    )
    assert flag.status_code == 200
    restarted = Application(app.path, app.predictor, clock=clock)
    assert (exercise["exercise_id"], 1) in restarted.store().reducer.keys
    assert restarted.store().verify_replay()["equal"]
