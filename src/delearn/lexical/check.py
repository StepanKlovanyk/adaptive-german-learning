"""Lexical keys, answer judgement, diagnosis and acceptance: dictionary facts only, no model calls.

A lexical answer is compared after NFC and outer trim; a different letter case is accepted with a note and the
proper spelling. A change to either rule needs a new method id, because stored keys and feedback assume it.
"""
from __future__ import annotations

from typing import Literal

from delearn.domain.boundaries import contract_hash
from delearn.domain.contracts import AnswerAcceptance, AnswerKey, Diagnosis, Exercise, LearnerAnswer, require
from delearn.domain.kinds import LATEST
from delearn.domain.normalization import normalize_answer
from delearn.lexical.models import CELL_PREFIX, METHOD_VERSION
from delearn.lexical.options import verify_option
from delearn.repro import digest

NOUN_KINDS = ("lex_gender", "lex_plural")
# Sub-choice features a key of this kind may assess besides the licensed form.
SUB_FEATURES = {"lex_frame": ("preposition", "frame_case")}


def assessed_ok(kind: str, names: list[str]) -> bool:
    """The licensed form, plus sub-choice features of the kind; the case is asked only next to the preposition."""
    extra = set(names) - {"licensed_form"}
    return "licensed_form" in names and extra <= set(SUB_FEATURES.get(kind, ())) and ("frame_case" not in extra or "preposition" in extra)


def validate_key(key: AnswerKey, material) -> None:
    """Fail closed on a lexical key that differs from the material it is served with."""
    lex = material.lexical
    require(lex is not None and not material.cells and not material.certificates and material.translation is None,
            "Lexical material is lexical facts only")
    require(contract_hash(key) == key.contract_sha256, "Key contract hash mismatch")
    require(key.dictionary_manifest_sha256 == material.manifest_sha256, "Facts digest changed")
    require(len(key.target_units) == 1 and len(key.tested_constraints) == 1, "A lexical key has one unit and one constraint")
    unit, constraint = key.target_units[0], key.tested_constraints[0]
    kind = LATEST.slot(lex.kind)
    require(kind.constraint_kind == "lexical_fact" and constraint.skill == lex.kind, "Key kind differs from the lexical material")
    require(unit.form_id.split(".")[0] == kind.unit_kind and unit.form.pos == ("NOUN" if lex.kind in NOUN_KINDS else "VERB"),
            "Unit is not a unit of this kind")
    require(constraint.target_lemma_id == unit.lemma_id and constraint.lookup_lemma_ids == [unit.lemma_id]
            and constraint.construction == "lexical" and assessed_ok(lex.kind, constraint.assessed_feature_names),
            "A lexical constraint assesses the licensed form and the sub-choices of its lemma")
    cell = CELL_PREFIX + key.exercise_id
    require(constraint.expected_cells == [cell] and key.accepted_cell_ids == [cell], "Lexical cells are the synthetic task cell")
    require(key.canonical_sentence == lex.prompt + key.canonical_answer + lex.suffix and key.gap_span.start == len(lex.prompt),
            "Prompt differs from the key sentence")
    require((lex.case is not None) == (lex.kind == "lex_frame"), "Only a frame carries a case")
    ids = {o.choice_id for o in lex.options}
    require(len(ids) == len(lex.options) and all(o.slot_id == "gap" and o.sub_id is None for o in lex.options),
            "Item options belong to the single gap")
    require({d.choice_id for d in key.distractors} == {o.choice_id for o in lex.options if not o.correct},
            "Every wrong option needs its tag")
    require(all(o.evidence.get("expected") == [key.canonical_answer] and o.facts_sha256 == lex.facts_sha256 for o in lex.options),
            "Options differ from the key")


def certify(key: AnswerKey, tag, certificate, material) -> None:
    """One wrong option of an item: its tag points at a certificate that proves the option wrong."""
    require(not certificate.correct and certificate.surface == tag.surface and certificate.rule_id == tag.rule_id
            and tag.certificate_sha256 == digest(certificate.model_dump(mode="json")), "Distractor tag differs from its certificate")
    require(certificate.slot_id == "gap" and certificate.evidence.get("expected") == [key.canonical_answer]
            and certificate.facts_sha256 == material.lexical.facts_sha256, "Certificate belongs to another key")
    verify_option(certificate)


Verdict = Literal["exact", "letter_case", "mismatch"]


def judge(key: AnswerKey, text: str) -> Verdict:
    if text in key.accepted_answers:
        return "exact"
    return "letter_case" if text.casefold() in {a.casefold() for a in key.accepted_answers} else "mismatch"


def proper_spelling(key: AnswerKey, text: str) -> str:
    return next(a for a in key.accepted_answers if a.casefold() == text.casefold())


def _base(key: AnswerKey, answer: LearnerAnswer, raw: str) -> dict:
    return dict(diagnosis_id=digest([answer.answer_id, key.contract_sha256, raw, METHOD_VERSION]), answer_id=answer.answer_id,
                method_version=METHOD_VERSION, resource_manifest_sha256=key.dictionary_manifest_sha256,
                normalized_answer=normalize_answer(raw, key.normalization_policy)[0], raw_answer=raw,
                outcome="incorrect", task_compatibility="undetermined", grammaticality="undetermined",
                candidate_cell_ids=[], violations=[], evidence_kind="abstention", advisory_llm_call_id=None,
                unit_scoreable=False, skill_scoreable=False, reason_code="lexical_mismatch",
                normalization_policy_sha256=key.normalization_policy_sha256)


def _surface(answer: LearnerAnswer, exercise: Exercise | None) -> str:
    if answer.kind == "choice":
        require(exercise is not None, "A choice answer needs its exercise")
        return {c.choice_id: c.text for c in exercise.choices}[answer.choice_id]
    return answer.raw_text or ""


def diagnose(key: AnswerKey, answer: LearnerAnswer, material, exercise: Exercise | None) -> Diagnosis:
    validate_key(key, material)
    raw = _surface(answer, exercise)
    base = _base(key, answer, raw)
    invalid = None
    if (answer.exercise_id, answer.exercise_revision) != (key.exercise_id, key.revision):
        invalid = "item_revision_mismatch"
    elif exercise is not None:
        if (exercise.exercise_id, exercise.revision, exercise.presentation_id) != (answer.exercise_id, answer.exercise_revision, answer.presentation_id):
            invalid = "presentation_mismatch"
        elif exercise.sentence_with_marker != key.masked_sentence():
            invalid = "exercise_key_mismatch"
        elif exercise.expires_at_ms is not None and answer.submitted_at_ms >= exercise.expires_at_ms:
            invalid = "presentation_expired"
        require((exercise.format == "type_form") == (answer.kind != "choice") or answer.kind == "dont_know",
                "Submission kind differs from the exercise format")
    if invalid:
        return Diagnosis(**{**base, "outcome": "invalid_item", "reason_code": invalid})
    if answer.kind == "dont_know":
        return Diagnosis(**{**base, "evidence_kind": "explicit_dont_know", "unit_scoreable": True, "reason_code": "explicit_dont_know"})
    verdict = judge(key, base["normalized_answer"])
    if verdict == "mismatch":
        return Diagnosis(**base)
    return Diagnosis(**{**base, "outcome": "correct", "task_compatibility": "compatible", "candidate_cell_ids": key.accepted_cell_ids,
                        "evidence_kind": "exact_key" if verdict == "exact" else "licensed_variant", "unit_scoreable": True,
                        "skill_scoreable": True, "reason_code": "lexical_dictionary"})


def accept(key: AnswerKey, answer: LearnerAnswer, diagnosis: Diagnosis, material) -> AnswerAcceptance | None:
    """Success for a dictionary answer (with a note for a different letter case), failure for any other answer.
    No acceptance for an empty answer, "don't know" (credited as a failure by the credit rule) or an invalid item."""
    if diagnosis.outcome == "invalid_item" or answer.kind == "dont_know" or not diagnosis.normalized_answer:
        return None
    if diagnosis.outcome != "correct":
        return AnswerAcceptance(outcome="not_accepted", reason_code="answer_mismatch")
    if diagnosis.evidence_kind == "exact_key":
        return AnswerAcceptance(outcome="accepted", reason_code="diagnosis_correct")
    return AnswerAcceptance(outcome="accepted_with_note", reason_code="letter_case",
                            proper_spelling=proper_spelling(key, diagnosis.normalized_answer))
