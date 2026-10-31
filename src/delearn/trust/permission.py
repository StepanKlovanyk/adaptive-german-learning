"""The serving permission of a bank item, derived from its stage results, its authors and the judge verdicts on it."""

from __future__ import annotations

from typing import Iterable, Literal, NamedTuple

from delearn.domain.contracts import TaskBankItem
from delearn.domain.kinds import LATEST as KINDS
from delearn.repro import digest
from delearn.trust.families import family_of

Permission = Literal["ready", "unjudged", "quarantined"]
# An author that is known to be a model but not which one; it can never be judged by a different family.
UNKNOWN_AUTHOR = "unknown"


class Verdict(NamedTuple):
    judge_identity: str
    result: Literal["pass", "fail", "abstain", "error"]
    content_sha256: str


def content_hash(item: TaskBankItem) -> str:
    """What a verdict is about: the key and the public template of one revision."""
    return digest([item.answer_key.contract_sha256, item.exercise_template_sha256])


def has_judge_stage(item: TaskBankItem) -> bool:
    return "judge" in KINDS.slot(item.target_skill).ready_stages


def item_judges(item: TaskBankItem) -> list[str]:
    """The judge identity the item itself carries, when its kind and stages make it count."""
    if item.judge_model_identity is None:
        return []
    if has_judge_stage(item):
        passed = any(v.stage == "judge" and v.result == "pass" for v in item.validation)
        return [item.judge_model_identity] if passed else []
    return [item.judge_model_identity]


def permission(item: TaskBankItem, authors: Iterable[str], verdicts: Iterable[Verdict] = (), *, quarantined: bool = False) -> Permission:
    """quarantined: flagged, a stage failed or a judge rejected it. ready: the deterministic stages passed and either no model wrote it
    or a judge of a known family other than every author's passed it. unjudged: otherwise."""
    verdicts = [v for v in verdicts if v.content_sha256 == content_hash(item)]
    if quarantined or item.status in {"quarantined", "retired"} or any(v.result == "fail" for v in verdicts):
        return "quarantined"
    if any(s.result == "fail" for s in item.validation):
        return "quarantined"
    if item.status != "ready":
        return "unjudged"
    authors = set(authors)
    if not authors:
        return "ready"
    author_families = {family_of(a) for a in authors}
    if None in author_families or UNKNOWN_AUTHOR in authors:
        # The generation service refuses a judge of its generator's family, so the judge it recorded on a generated item
        # is independent even when the bank no longer says which model generated it.
        built = authors == {UNKNOWN_AUTHOR} and item.generator_call_id is not None
        return "ready" if built and any(family_of(j) is not None for j in item_judges(item)) else "unjudged"
    judges = item_judges(item) + [v.judge_identity for v in verdicts if v.result == "pass"]
    for judge in judges:
        family = family_of(judge)
        if family is not None and family not in author_families:
            return "ready"
    return "unjudged"
