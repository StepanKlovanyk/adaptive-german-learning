"""Explicit offline certificate migration; never a new linguistic qualification."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from delearn.api.models import BankBundle, BankEntry, Material
from delearn.diagnosis.distractors import certify
from delearn.diagnosis.engine import POLICY_SHA256, validate_key
from delearn.domain.boundaries import contract_hash, template_hash, validate_pair
from delearn.domain.contracts import AnswerKey, Exercise, TaskBankItem, require
from delearn.repro import ROOT, digest, save_json, sha256, source_inventory


METHOD = "certificate_only_rebind_v1"


def recertify_entry(entry: BankEntry) -> tuple[BankEntry, dict | None]:
    """Keep content/resources fixed; re-prove the original choices or use typing.

    External cascade evidence is carried forward, not re-executed. Its original
    bindings are retained in the migration report and its revision is labelled
    as a rebind. Only answer-contract/template metadata may change.
    """
    item, exercise, material = entry.item, entry.exercise, entry.material
    require(item.status == "ready", "Recertification requires ready entries")
    validate_pair(exercise, item)
    lexicon = material.lexicon()
    validate_key(item.answer_key, lexicon)
    try:
        material.validate_for(item, exercise)
    except ValueError:
        require(exercise.format == "multiple_choice", "Invalid typing material")
    else:
        return entry, None

    # New immutable revision: never replace a key/material used by old evidence.
    revision = item.revision + 1
    key_data = {**item.answer_key.model_dump(), "revision": revision, "distractors": []}
    provisional = AnswerKey.model_validate(key_data)
    key = AnswerKey.model_validate({**key_data, "contract_sha256": contract_hash(provisional)})
    tags, certificates, failures = [], [], []
    for old_tag in item.answer_key.distractors:
        try:
            tag, certificate = certify(
                key, old_tag.surface, old_tag.choice_id, lexicon, rules=material.rules
            )
        except ValueError as error:
            failures.append({"choice_id": old_tag.choice_id, "reason": str(error)})
        else:
            tags.append(tag)
            certificates.append(certificate)
    # Do not silently replace a failed original foil with an easier one.
    if failures:
        tags, certificates = [], []
    key_data = {**key.model_dump(), "distractors": [t.model_dump() for t in tags]}
    provisional = AnswerKey.model_validate(key_data)
    key = AnswerKey.model_validate({**key_data, "contract_sha256": contract_hash(provisional)})
    updated_exercise = Exercise.model_validate({
        **exercise.model_dump(), "revision": revision,
        "format": "type_form" if failures else "multiple_choice",
        "choices": [] if failures else exercise.choices,
    })
    template = template_hash(updated_exercise)
    stages = [{
        **stage.model_dump(), "item_revision": revision,
        "contract_sha256": key.contract_sha256,
        "exercise_template_sha256": template,
        "revision": METHOD + ":" + stage.revision,
        "reason_codes": [*stage.reason_codes, METHOD],
    } for stage in item.validation]
    updated_item = TaskBankItem.model_validate({
        **item.model_dump(), "revision": revision, "answer_key": key,
        "exercise_template_sha256": template, "validation": stages,
    })
    updated_material = Material.model_validate({
        **material.model_dump(), "certificates": [c.model_dump() for c in certificates],
    })
    updated_material.validate_for(updated_item, updated_exercise)
    result = BankEntry(item=updated_item, exercise=updated_exercise, material=updated_material)
    report = {
        "item_id": item.item_id, "skill": item.target_skill,
        "previous_revision": item.revision, "revision": revision,
        "format": updated_exercise.format, "failed_choices": failures,
        "certificates_recomputed": len(certificates),
        "previous_entry_sha256": digest(entry.model_dump(mode="json")),
        "entry_sha256": digest(result.model_dump(mode="json")),
        "previous_validation": [s.model_dump(mode="json") for s in item.validation],
        "external_validation": "carried_forward_unchanged_content_not_rerun",
    }
    return result, report


def recertify_bundle(bundle: BankBundle) -> tuple[BankBundle, list[dict]]:
    identities = [(e.item.item_id, e.item.revision) for e in bundle.entries]
    require(len(set(identities)) == len(identities), "Duplicate bank entry identity")
    entries, reports = [], []
    for entry in bundle.entries:
        updated, report = recertify_entry(entry)
        entries.append(updated)
        if report is not None:
            reports.append(report)
    return BankBundle(entries=entries), reports


def recertify_bank(source: Path, expected_sha256: str, output: Path, manifest: Path) -> dict:
    """Authenticate source bytes, validate completely, then export a new bundle."""
    require(len({p.resolve() for p in (source, output, manifest)}) == 3,
            "Source, output and manifest paths must differ")
    require(not output.exists() and not manifest.exists(), "Recertification outputs already exist")
    raw = source.read_bytes()
    # Hash the very bytes parsed, rather than a separate potentially changing read.
    require(hashlib.sha256(raw).hexdigest() == expected_sha256, "Bank input hash mismatch")
    bundle = BankBundle.model_validate_json(raw)
    updated, reports = recertify_bundle(bundle)
    save_json(output, updated.model_dump(mode="json"))
    result = {
        "schema_version": "1.0", "method": METHOD,
        "input_sha256": expected_sha256, "output_sha256": sha256(output),
        "uv_lock_hash": sha256(ROOT / "uv.lock"),
        "source_inventory": source_inventory(),
        "diagnosis_policy_sha256": POLICY_SHA256,
        "entries": len(updated.entries), "changed_entries": reports,
        "stored_formats": {format: sum(e.exercise.format == format for e in updated.entries)
                           for format in ("type_form", "multiple_choice")},
        "llm_calls": 0,
    }
    save_json(manifest, result)
    return result


def from_args(args) -> None:
    result = recertify_bank(args.from_file, args.expected_sha256, args.output, args.manifest)
    print(json.dumps({k: v for k, v in result.items() if k != "source_inventory"},
                     ensure_ascii=False, sort_keys=True))
