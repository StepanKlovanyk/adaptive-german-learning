"""Translation keys, answer judgement, diagnosis and acceptance: dictionary translations only, no model calls.

Ukrainian answers are compared after ``uk_text_v1``: Unicode NFC, letter case, the apostrophe variants
' ’ ʼ (all read as '), outer spaces and final punctuation (. , ; : ! ? …) removed. German answers are
compared exactly after NFC and outer trim; a leading der/die/das before a noun is ignored. A change to
either rule needs a new normalization id, because stored keys and feedback assume the rule they were built with.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Literal

from delearn.domain.boundaries import contract_hash
from delearn.domain.contracts import AnswerAcceptance, AnswerKey, Diagnosis, Exercise, LearnerAnswer, require
from delearn.domain.kinds import CURRENT as KINDS
from delearn.domain.normalization import normalize_answer
from delearn.repro import digest
from delearn.translation.models import FORM_PREFIX, KIND_OF, SEPARATOR, TranslationFacts

METHOD_VERSION = "translation_v1"
CELL_PREFIX = "translation:"
APOSTROPHES = str.maketrans({"’": "'", "ʼ": "'"})
FINAL_PUNCTUATION = ".,;:!?…"
LEADING_ARTICLE = re.compile(r"^(?:der|die|das)\s+(?=\S)", re.IGNORECASE)
Verdict = Literal["dictionary", "model", "mismatch"]


def normalize_uk(text: str) -> str:
    """The ``uk_text_v1`` comparison form of a Ukrainian answer."""
    text = unicodedata.normalize("NFC", text).translate(APOSTROPHES).lower().strip()
    return text.rstrip(FINAL_PUNCTUATION).rstrip()


def german_form(text: str, noun: bool) -> str:
    text = unicodedata.normalize("NFC", text).strip()
    return LEADING_ARTICLE.sub("", text, count=1) if noun else text


def judge(key: AnswerKey, facts: TranslationFacts, raw: str) -> Verdict:
    """Dictionary translation, model-written translation, or neither."""
    if facts.direction == "uk_de":
        noun = key.target_units[0].form.pos == "NOUN"
        return "dictionary" if german_form(raw, noun) in key.accepted_answers else "mismatch"
    answer = normalize_uk(raw)
    if answer and answer in {normalize_uk(a) for a in key.accepted_answers}:
        return "dictionary"
    return "model" if answer and answer in {normalize_uk(a) for a in facts.ai_answers} else "mismatch"


def validate_key(key: AnswerKey, material) -> None:
    """Fail closed on a translation key that differs from the material it is served with."""
    facts = material.translation
    require(facts is not None and not material.cells and not material.certificates, "Translation material is facts only")
    require(contract_hash(key) == key.contract_sha256, "Key contract hash mismatch")
    require(key.dictionary_manifest_sha256 == material.manifest_sha256, "Inventory digest changed")
    require(len(key.target_units) == 1 and len(key.tested_constraints) == 1 and not key.distractors,
            "A translation key has one unit and one constraint")
    unit, constraint = key.target_units[0], key.tested_constraints[0]
    require(constraint.skill == KIND_OF[facts.direction], "Key kind differs from the translation direction")
    require(KINDS.slot(constraint.skill).unit_kind == "meaning_" + facts.direction and unit.form_id.startswith(FORM_PREFIX[facts.direction]),
            "Unit is not a meaning unit of this direction")
    # A meaning slot of a stacked task also assesses the sub-choices of its answer: the lexeme, and for a verb the reflexive pronoun.
    names = set(constraint.assessed_feature_names)
    require(constraint.target_lemma_id == unit.lemma_id and constraint.lookup_lemma_ids == [unit.lemma_id]
            and "licensed_form" in names and names <= {"licensed_form", "lexeme", "reflexive"},
            "A translation constraint assesses the licensed form of its lemma")
    cell = CELL_PREFIX + key.exercise_id
    require(constraint.expected_cells == [cell] and key.accepted_cell_ids == [cell], "Translation cells are the synthetic task cell")
    require(key.canonical_sentence == facts.prompt + SEPARATOR + key.canonical_answer, "Prompt differs from the key sentence")
    if facts.direction == "uk_de":
        require(key.accepted_answers == [key.canonical_answer] and key.canonical_answer in (unit.lemma, "sich " + unit.lemma),
                "A German answer is the lemma, with sich when reflexive")
    else:
        dictionary = {normalize_uk(a) for a in key.accepted_answers}
        require(len(dictionary) == len(key.accepted_answers), "Dictionary answers collide after normalization")
        require(not dictionary & {normalize_uk(a) for a in facts.ai_answers}, "A dictionary answer is also listed as model-written")


def _base(key: AnswerKey, answer: LearnerAnswer, raw: str) -> dict:
    return dict(diagnosis_id=digest([answer.answer_id, key.contract_sha256, raw, METHOD_VERSION]), answer_id=answer.answer_id,
                method_version=METHOD_VERSION, resource_manifest_sha256=key.dictionary_manifest_sha256,
                normalized_answer=normalize_answer(raw, key.normalization_policy)[0], raw_answer=raw,
                outcome="incorrect", task_compatibility="undetermined", grammaticality="undetermined",
                candidate_cell_ids=[], violations=[], evidence_kind="abstention", advisory_llm_call_id=None,
                unit_scoreable=False, skill_scoreable=False, reason_code="translation_mismatch",
                normalization_policy_sha256=key.normalization_policy_sha256)


def diagnose(key: AnswerKey, answer: LearnerAnswer, material, exercise: Exercise | None) -> Diagnosis:
    validate_key(key, material)
    base = _base(key, answer, answer.raw_text or "")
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
        require(exercise.format == "type_form" and answer.kind != "choice", "Translation tasks are typed")
    if invalid:
        return Diagnosis(**{**base, "outcome": "invalid_item", "reason_code": invalid})
    if answer.kind == "dont_know":
        return Diagnosis(**{**base, "evidence_kind": "explicit_dont_know", "unit_scoreable": True, "reason_code": "explicit_dont_know"})
    verdict = judge(key, material.translation, answer.raw_text)
    if verdict == "dictionary":
        evidence = "exact_key" if base["normalized_answer"] in key.accepted_answers else "licensed_variant"
        return Diagnosis(**{**base, "outcome": "correct", "task_compatibility": "compatible",
                            "candidate_cell_ids": key.accepted_cell_ids, "evidence_kind": evidence,
                            "unit_scoreable": True, "skill_scoreable": True, "reason_code": "translation_dictionary"})
    if verdict == "model":
        return Diagnosis(**{**base, "outcome": "unknown", "reason_code": "translation_model_written"})
    return Diagnosis(**base)


def accept(key: AnswerKey, answer: LearnerAnswer, diagnosis: Diagnosis, material) -> AnswerAcceptance | None:
    """Success for a dictionary translation, failure for any other answer. No acceptance (neutral credit) for a
    model-written translation, an empty answer, "don't know" (credited as a failure by the credit rule) or an invalid item."""
    if (diagnosis.outcome == "invalid_item" or answer.kind == "dont_know" or not diagnosis.normalized_answer
            or diagnosis.reason_code == "translation_model_written"):
        return None
    if diagnosis.outcome == "correct":
        return AnswerAcceptance(outcome="accepted", reason_code="diagnosis_correct")
    return AnswerAcceptance(outcome="not_accepted", reason_code="answer_mismatch")
