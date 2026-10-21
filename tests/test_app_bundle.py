"""Offline controls for installation of unchanged portable bank materials."""

from collections import Counter
from hashlib import sha256
from importlib.resources import files
import json
import os
from pathlib import Path

import pytest

from delearn.api.models import BankBundle
from delearn.app_setup.bank_bundle import combine_bundles, export_bundle
from tests.e2e.support import bundle


WORK_COUNTS = {
    "noun_gender": 1,
    "partizip_ii": 4,
    "passive_aux": 26,
    "perfekt_aux": 3,
    "praesens_form": 4,
    "praeteritum_strong": 3,
    "prep_case": 3,
}


def test_packaged_work_bank_matches_provenance_and_exports_unchanged(tmp_path):
    resource = files("delearn").joinpath("data/work-bank.json")
    raw = resource.read_bytes()
    provenance = json.loads(files("delearn").joinpath("data/work-bank.provenance.json").read_text(encoding="utf-8"))
    assert sha256(raw).hexdigest() == provenance["bank_sha256"]
    work = BankBundle.model_validate_json(raw)
    assert len(work.entries) == 44
    assert Counter(e.item.target_skill for e in work.entries) == WORK_COUNTS == provenance["counts_by_skill"]
    assert all(e.item.topics == e.exercise.topics == ["work"] for e in work.entries)
    assert all(e.item.status == "ready" for e in work.entries)
    for entry in work.entries:
        entry.material.validate_for(entry.item, entry.exercise)
    output = tmp_path / "work-bank.json"
    assert export_bundle(output) == work
    assert BankBundle.model_validate_json(output.read_bytes()) == work


@pytest.mark.real_data
def test_packaged_work_bank_combines_with_authenticated_general_bank(tmp_path):
    configured = os.environ.get("DELEARN_APP_BANK")
    if configured is None:
        pytest.skip("Set DELEARN_APP_BANK to the retained current general bank")
    general_path = Path(configured)
    lock = json.loads((Path(__file__).parents[1] / "configs/app-bank.lock.json").read_text(encoding="utf-8"))
    assert sha256(general_path.read_bytes()).hexdigest() == lock["output_sha256"]
    general = BankBundle.model_validate_json(general_path.read_bytes())
    output = tmp_path / "combined-bank.json"
    combined = export_bundle(output, general=general_path)
    assert len(combined.entries) == lock["entries"] + 44 == 98
    assert combined.entries[:len(general.entries)] == general.entries
    assert BankBundle.model_validate_json(output.read_bytes()) == combined


def test_combination_preserves_materials_and_rejects_duplicate_revisions():
    source = bundle()[0]
    left = BankBundle(entries=source.entries[:3])
    right = BankBundle(entries=source.entries[3:])
    assert combine_bundles(left, right) == source
    with pytest.raises(ValueError, match="Duplicate bank item revision"):
        combine_bundles(source, source)


def test_packaged_dtz_subset_has_attribution_and_exports_with_existing_bank(tmp_path):
    package = files('delearn').joinpath('data')
    raw = package.joinpath('dtz-bank.json').read_bytes()
    provenance = json.loads(package.joinpath('dtz-bank.provenance.json').read_text(encoding='utf-8'))
    assert sha256(raw).hexdigest() == provenance['bank_sha256']
    bank = BankBundle.model_validate_json(raw)
    assert len(bank.entries) == provenance['entries']
    assert Counter(e.item.source_kind for e in bank.entries) == provenance['counts_by_source']
    assert provenance['counts_by_source']['tatoeba'] > provenance['counts_by_source']['llm']
    assert len(provenance['counts_by_field']) == 12
    assert len({(e.exercise.topics[0], e.item.target_skill) for e in bank.entries}) == 84
    by_id = {row['item_id']: row for row in provenance['items']}
    assert len(by_id) == len(bank.entries)
    for entry in bank.entries:
        row = by_id[entry.item.item_id]
        assert row['judge']['result'] == 'pass'
        assert row['judge']['contract_sha256'] == entry.item.answer_key.contract_sha256
        if row['source']['kind'] == 'tatoeba':
            assert row['source']['author'] and row['source']['source_ref']['uri']
        if entry.exercise.format == 'multiple_choice':
            assert len(entry.exercise.choices) in {3, 4}
    trusted = tmp_path / 'dtz-bank.json'
    trusted.write_bytes(raw)
    output = tmp_path / 'combined.json'
    combined = export_bundle(output, general=trusted)
    assert combined.entries[:len(bank.entries)] == bank.entries
    assert len(combined.entries) == len(bank.entries) + 44


def test_combination_rechecks_certificates_before_export():
    source = bundle()[0]
    entry = source.entries[0]
    source.entries[0] = entry.model_copy(update={
        "material": entry.material.model_copy(update={"certificates": []})
    })
    with pytest.raises(ValueError, match="Missing distractor certificate"):
        combine_bundles(source)


def test_export_reads_package_resource_and_can_combine_general(tmp_path, monkeypatch):
    source = bundle()[0]
    package = tmp_path / "package"
    (package / "data").mkdir(parents=True)
    (package / "data/work-bank.json").write_text(
        BankBundle(entries=source.entries[3:]).model_dump_json(), encoding="utf-8"
    )
    general = tmp_path / "general.json"
    general.write_text(BankBundle(entries=source.entries[:3]).model_dump_json(), encoding="utf-8")
    monkeypatch.setattr("delearn.app_setup.bank_bundle.files", lambda name: package)
    output = tmp_path / "installed/bank.json"
    assert export_bundle(output, general=general) == source
    assert BankBundle.model_validate_json(output.read_text(encoding="utf-8")) == source
    with pytest.raises(ValueError, match="overwrite"):
        export_bundle(output)


def test_conflicting_unit_facts_reject_combination():
    source = bundle()[0]
    entry = source.entries[-1]
    unit = entry.item.answer_key.target_units[0]
    # Keep a valid item/material but collide with a different unit definition.
    prior = source.entries[0].item.answer_key.target_units[0]
    key = entry.item.answer_key.model_copy(update={
        "target_units": [unit.model_copy(update={"unit_id": prior.unit_id})]
    })
    source.entries[-1] = entry.model_copy(update={
        "item": entry.item.model_copy(update={"answer_key": key})
    })
    with pytest.raises(ValueError):
        combine_bundles(source)
