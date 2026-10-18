"""Offline certificate migration preserves content and the fail-closed boundary."""
import json

import pytest

from delearn.api.models import AckInput, AnswerInput, BankBundle, BankEntry, Material, SessionInput
from delearn.api.service import Application
from delearn.app_setup.bank_recertify import recertify_bank, recertify_bundle
from delearn.diagnosis.engine import POLICY_SHA256
from delearn.domain.boundaries import contract_hash
from delearn.domain.contracts import AnswerKey, TaskBankItem
from delearn.repro import save_json, sha256
from tests.e2e.support import Clock, bundle

OLD_POLICY = "81c33ace033dc72d0b39075cccd0d46570b8f34139d6ad8c86f56d30059914c9"


def stale_entry(entry, **certificate_changes):
    certificates = [c.model_copy(update={"diagnosis_policy_sha256": OLD_POLICY,
                                        **certificate_changes})
                    for c in entry.material.certificates]
    by_id = {c.choice_id: c for c in certificates}
    tags = [t.model_copy(update={"certificate_sha256": by_id[t.choice_id].sha256})
            for t in entry.item.answer_key.distractors]
    data = {**entry.item.answer_key.model_dump(), "distractors": tags}
    key = AnswerKey.model_validate(data)
    key = AnswerKey.model_validate({**data, "contract_sha256": contract_hash(key)})
    item = TaskBankItem.model_validate({
        **entry.item.model_dump(), "answer_key": key,
        "validation": [{**s.model_dump(), "contract_sha256": key.contract_sha256}
                       for s in entry.item.validation],
    })
    material = Material.model_validate({**entry.material.model_dump(), "certificates": certificates})
    return BankEntry(item=item, exercise=entry.exercise, material=material)


def stale_bank():
    bank, predictor, _ = bundle()
    return BankBundle(entries=[stale_entry(e) for e in bank.entries]), predictor


def test_recertification_recomputes_not_just_policy_and_is_idempotent(tmp_path):
    old, predictor = stale_bank()
    # Also poison a proof field: changing only the policy would leave it stale.
    old.entries[0] = stale_entry(old.entries[0], grammar_status="invalid")
    app = Application(tmp_path / "app.sqlite", predictor)
    with pytest.raises(ValueError, match="Certificate is stale"):
        app.import_bank(old)
    current, report = recertify_bundle(old)
    assert len(report) == len(old.entries)
    assert all(e.item.revision == 2 for e in current.entries)
    assert all(e.exercise.format == "multiple_choice" for e in current.entries)
    for before, after, row in zip(old.entries, current.entries, report):
        assert after.exercise.choices == before.exercise.choices
        assert after.item.answer_key.model_dump(exclude={"revision", "contract_sha256", "distractors"}) == before.item.answer_key.model_dump(exclude={"revision", "contract_sha256", "distractors"})
        assert after.exercise.model_dump(exclude={"revision"}) == before.exercise.model_dump(exclude={"revision"})
        assert after.item.model_dump(exclude={"revision", "answer_key", "validation", "exercise_template_sha256"}) == before.item.model_dump(exclude={"revision", "answer_key", "validation", "exercise_template_sha256"})
        assert after.material.cells == before.material.cells
        assert after.material.licenses == before.material.licenses
        assert after.material.enumeration == before.material.enumeration
        assert after.material.rules == before.material.rules
        assert row["previous_validation"] == [s.model_dump(mode="json") for s in before.item.validation]
        assert all(s.revision.startswith("certificate_only_rebind_v1:") for s in after.item.validation)
        assert all(c.diagnosis_policy_sha256 == POLICY_SHA256 for c in after.material.certificates)
        after.material.validate_for(after.item, after.exercise)
    assert app.import_bank(current) == {"imported": len(current.entries)}
    assert app.import_bank(current) == {"imported": len(current.entries)}
    assert recertify_bundle(current) == (current, [])
    candidates, _ = app.candidates([(e.item, e.exercise, e.material) for e in current.entries])
    assert sum(c.format == "multiple_choice" for c in candidates) == len(current.entries)
    with pytest.raises(ValueError, match="Certificate is stale"):
        old.entries[0].material.validate_for(old.entries[0].item, old.entries[0].exercise)


@pytest.mark.parametrize("status", ["ready", "quarantined", "retired"])
def test_existing_database_remains_immutable_and_fresh_database_imports(tmp_path, status):
    original, predictor, _ = bundle()
    clock = Clock()
    app = Application(tmp_path / "upgrade.sqlite", predictor, clock=clock)
    app.import_bank(original)
    sid = app.create_session(SessionInput(skills=["partizip_ii"], format="type_form"))["id"]
    code, exercise = app.next(sid)
    assert code == 200
    answer = app.submit(AnswerInput(
        presentation_id=exercise["presentation_id"], exercise_id=exercise["exercise_id"],
        exercise_revision=1, kind="text", raw_text="gemacht",
        submitted_at_ms=clock.advance(), elapsed_ms=1000,
    ), "original-answer")
    app.acknowledge(answer["answer_id"], AckInput(received_at_ms=clock.advance(), elapsed_ms=2000))
    if status != "ready":
        for entry in original.entries:
            app.store().set_item_status(entry.item.item_id, 1, status)
    with app.store().connection() as db:
        archived = list(db.iterdump())
    stale = BankBundle(entries=[stale_entry(e) for e in original.entries])
    current, _ = recertify_bundle(stale)
    with pytest.raises(ValueError, match="Certificate-only revisions require a fresh application database"):
        app.import_bank(current)
    with app.store().connection() as db:
        assert list(db.iterdump()) == archived
        assert {r[0] for r in db.execute("SELECT revision FROM active_items")} == {1}
        assert db.execute("SELECT COUNT(*) FROM items WHERE revision=2").fetchone()[0] == 0
        assert len(app.inventory(db)) == (len(original.entries) if status == "ready" else 0)
    assert app.store().verify_replay()["equal"]
    fresh = Application(tmp_path / "fresh.sqlite", predictor)
    assert fresh.import_bank(current) == {"imported": len(current.entries)}
    assert fresh.import_bank(current) == {"imported": len(current.entries)}


def test_certificate_only_import_rolls_back_other_entries_in_the_bundle(tmp_path):
    original, predictor, _ = bundle()
    app = Application(tmp_path / "app.sqlite", predictor)
    app.import_bank(BankBundle(entries=[original.entries[0]]))
    with app.store().connection() as db:
        archived = list(db.iterdump())
    current, _ = recertify_bundle(BankBundle(entries=[stale_entry(original.entries[0])]))
    mixed = BankBundle(entries=[original.entries[1], current.entries[0]])
    with pytest.raises(ValueError, match="Certificate-only revisions require a fresh application database"):
        app.import_bank(mixed)
    with app.store().connection() as db:
        assert list(db.iterdump()) == archived
    assert app.store().verify_replay()["equal"]


def test_failed_original_choices_drop_whole_item_to_typing_without_fabrication():
    old, _ = stale_bank()
    entry = old.entries[0]
    # Missing exhaustive coverage makes the original foils unprovable.
    entry = BankEntry(item=entry.item, exercise=entry.exercise,
                      material=entry.material.model_copy(update={"enumeration": []}))
    current, report = recertify_bundle(BankBundle(entries=[entry]))
    result = current.entries[0]
    assert result.exercise.format == "type_form"
    assert not result.exercise.choices
    assert not result.item.answer_key.distractors
    assert not result.material.certificates
    assert report[0]["failed_choices"]
    result.material.validate_for(result.item, result.exercise)


def test_file_migration_authenticates_before_writing_and_pins_manifest(tmp_path):
    old, _ = stale_bank()
    source, output, manifest = (tmp_path / p for p in ("old.json", "bank.json", "manifest.json"))
    save_json(source, old.model_dump(mode="json"))
    original = source.read_bytes()
    with pytest.raises(ValueError, match="input hash mismatch"):
        recertify_bank(source, "0" * 64, output, manifest)
    assert not output.exists() and not manifest.exists()
    result = recertify_bank(source, sha256(source), output, manifest)
    assert result["input_sha256"] == sha256(source)
    assert result["output_sha256"] == sha256(output)
    assert result["uv_lock_hash"]
    assert result["source_inventory"]
    assert result["llm_calls"] == 0
    assert result == json.loads(manifest.read_text(encoding="utf-8"))
    assert source.read_bytes() == original
    with pytest.raises(ValueError, match="already exist"):
        recertify_bank(source, sha256(source), output, manifest)
    with pytest.raises(ValueError, match="paths must differ"):
        recertify_bank(source, sha256(source), source, manifest)


def test_bad_noncertificate_contract_is_not_repaired():
    old, _ = stale_bank()
    broken = old.entries[0].model_copy(update={
        "exercise": old.entries[0].exercise.model_copy(update={"target_lemma": "not-the-target"})
    })
    with pytest.raises(ValueError, match="lexical host"):
        recertify_bundle(BankBundle(entries=[broken]))
