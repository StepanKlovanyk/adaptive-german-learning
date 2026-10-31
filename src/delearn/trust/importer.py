"""Admission of externally written tasks: the deterministic stages run here, the judge never does."""

from __future__ import annotations

import json
from typing import Iterable

from delearn.api.models import BankBundle, BankEntry
from delearn.domain.boundaries import validate_pair
from delearn.domain.contracts import TaskBankItem, ValidationStage, require
from delearn.domain.kinds import LATEST as KINDS
from delearn.generation.content import contract_revision
from delearn.generation.models import Target
from delearn.repro import digest
from delearn.trust.certify import target_of
from delearn.trust.families import family_of
from delearn.trust.permission import has_judge_stage

JUDGE_REVISION = "independent-judge-v1"


def check_line(number: int, raw: dict, analyzer, languagetool) -> tuple[BankEntry, str | None]:
    """One JSONL line: a bank entry (item still `validating`, without stages) and an optional author model identity."""
    author = raw.pop("author", None)
    require(author is None or (isinstance(author, str) and family_of(author) is not None), f"line {number}: the author must be a known model identity")
    facts = raw.pop("fixed_argument_facts", {})
    entry = BankEntry.model_validate(raw)
    item, key = entry.item, entry.item.answer_key
    require(item.status == "validating" and not item.validation and item.judge_model_identity is None,
            f"line {number}: tasks arrive unchecked; the importer runs the stages")
    require(author is None or has_judge_stage(item),
            f"line {number}: no_judge_for_kind, a task of kind {item.target_skill} written by a model could never be judged")
    entry.material.validate_for(item, entry.exercise)
    constraint = key.tested_constraints[0]
    target = Target.model_construct(
        unit=key.target_units[0], constraint=constraint, fixed_argument_facts={**target_of(item).fixed_argument_facts, **facts},
        cells=[c for c in entry.material.cells if c.cell_id in constraint.expected_cells], content_policy=None)
    checks = {"analyzer": analyzer, "languagetool": languagetool}
    stages = []
    for name in KINDS.slot(item.target_skill).ready_stages:
        revision, result, reasons, evidence = JUDGE_REVISION, "not_run", ["judge_deferred"], None
        if name == "contract":
            revision, result, reasons = contract_revision(None), "pass", []
        elif name != "judge":
            outcome = checks[name](target, key)
            revision, result, reasons, evidence = checks[name].revision, outcome.result, outcome.reason_codes, outcome.evidence
            require(result == "pass", f"line {number}: stage {name} gave {result} {reasons}")
        stages.append(ValidationStage(
            item_revision=item.revision, contract_sha256=key.contract_sha256, resource_manifest_sha256=key.dictionary_manifest_sha256,
            exercise_template_sha256=item.exercise_template_sha256, stage=name, revision=revision, result=result,
            reason_codes=reasons, elapsed_ms=0, llm_call_id=None, evidence_artifact_sha256=digest(evidence) if evidence else None))
    ready = TaskBankItem.model_validate({**item.model_dump(), "status": "ready", "validation": stages})
    validate_pair(entry.exercise, ready)
    return BankEntry.model_validate({**entry.model_dump(), "item": ready}), author


def import_tasks(application, lines: Iterable[str], analyzer, languagetool) -> dict:
    """Import the tasks of a JSONL file as unjudged items, all or none; a line without an author can never be certified."""
    entries, authors = [], {}
    for number, line in enumerate(filter(str.strip, lines), 1):
        entry, author = check_line(number, json.loads(line), analyzer, languagetool)
        entries.append(entry)
        authors[(entry.item.item_id, entry.item.revision)] = author
    result = application.import_bank(BankBundle(entries=entries), authors=authors)
    return {**result, "authored": sum(a is not None for a in authors.values())}
