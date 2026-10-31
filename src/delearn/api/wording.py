"""Learner-facing wording per slot kind: instruction, feedback facts, answer display and diagnosis rows.

A slot kind names its wording in the kind registry; every name must resolve here when the program starts.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from delearn.api.facts import feedback_facts, feedback_features
from delearn.api.instructions import instruction
from delearn.api.models import ALL_LABELS, DIAGNOSIS_NOTES, KIND_LABELS, OUTCOMES
from delearn.domain.contracts import AnswerKey, require
from delearn.domain.kinds import LATEST, REGISTRIES
from delearn.lexical.models import stacked_instruction


@dataclass(frozen=True)
class Wording:
    instruction: Callable      # (key) -> str
    facts: Callable            # (key, diagnosis, material, acceptance) -> (text, facts)
    features: Callable         # (key, diagnosis) -> list of feature rows
    answers: Callable          # (key, material) -> (accepted answers shown, answer filled into the gap)
    rows: Callable             # (key, diagnosis) -> diagnosis rows of the result
    languages: Callable        # (key) -> (language of the prompt, language of the answer)


def _grammar_rows(key, diagnosis):
    return [
        {
            "feature": KIND_LABELS[key.tested_constraints[0].skill],
            "status": "ok" if diagnosis.outcome == "correct" else "error" if diagnosis.skill_scoreable else "unknown",
            "note": (
                "відповідь не пригадано; помилку в навичці не оцінено"
                if diagnosis.evidence_kind == "explicit_dont_know" and not diagnosis.skill_scoreable
                else DIAGNOSIS_NOTES[diagnosis.outcome]
            ),
        }
    ]


GRAMMAR = Wording(
    instruction=instruction,
    facts=feedback_facts,
    features=feedback_features,
    answers=lambda key, material: (key.accepted_answers, key.canonical_answer),
    rows=_grammar_rows,
    languages=lambda key: ("de", "de"),
)


def _direction(key: AnswerKey) -> str:
    return key.tested_constraints[0].skill


def _translation_instruction(key: AnswerKey) -> str:
    if _direction(key) == "translate_de_uk":
        return "Введіть український переклад."
    if key.target_units[0].form.pos == "NOUN":
        return "Введіть німецький іменник без артикля."
    if key.canonical_answer.startswith("sich "):
        return "Введіть німецьке дієслово в інфінітиві зі словом sich."
    return "Введіть німецьке дієслово в інфінітиві."


def _translation_answers(key, material):
    # A German answer is shown with the article of the noun it was asked without.
    if _direction(key) == "translate_uk_de":
        return [material.translation.display], material.translation.display
    return key.accepted_answers, key.canonical_answer


def _translation_outcome(diagnosis) -> str:
    if diagnosis.outcome == "correct":
        return OUTCOMES["correct"]
    if diagnosis.outcome == "invalid_item":
        return OUTCOMES["invalid_item"]
    if diagnosis.reason_code == "translation_model_written":
        return ("Цей переклад написала мовна модель, словник його не підтверджує: "
                "відповідь не зараховано і не враховано як помилку.")
    if diagnosis.evidence_kind == "explicit_dont_know":
        return "Відповідь не пригадано."
    return "Відповідь не збігається зі словниковим перекладом."


def _translation_facts(key, diagnosis, material, acceptance=None):
    shown, _ = _translation_answers(key, material)
    facts = [
        {"fact_id": "outcome", "statement": _translation_outcome(diagnosis)},
        {"fact_id": "key", "statement": "Очікувана відповідь: " + " / ".join("«" + a + "»" for a in shown) + "."},
        {"fact_id": "target", "statement": "Завдання: " + ALL_LABELS[_direction(key)] + "."},
    ]
    return " ".join(f["statement"] for f in facts), facts


def _translation_rows(key, diagnosis):
    if diagnosis.outcome == "correct":
        status, note = "ok", "збігається зі словником"
    elif diagnosis.reason_code == "translation_model_written":
        status, note = "unknown", "перекладу немає у словнику, помилку не зараховано"
    elif diagnosis.evidence_kind == "explicit_dont_know":
        status, note = "unknown", "відповідь не пригадано"
    elif diagnosis.outcome == "invalid_item":
        status, note = "unknown", DIAGNOSIS_NOTES["invalid_item"]
    else:
        status, note = "error", "не збігається зі словником"
    return [{"feature": ALL_LABELS[_direction(key)], "status": status, "note": note}]


TRANSLATION = Wording(
    instruction=_translation_instruction,
    facts=_translation_facts,
    features=lambda key, diagnosis: [],
    answers=_translation_answers,
    rows=_translation_rows,
    languages=lambda key: ("uk", "de") if _direction(key) == "translate_uk_de" else ("de", "uk"),
)
LEXICAL_INSTRUCTIONS = {
    "lex_gender": "Укажіть артикль іменника (der, die або das).",
    "lex_plural": "Укажіть форму множини.",
    "lex_aux": "Укажіть допоміжне дієслово Perfekt: hat або ist.",
    "lex_part2": "Укажіть Partizip II.",
    "lex_praet": "Укажіть форму Präteritum (3-тя особа однини).",
    "lex_praes": "Укажіть форму Präsens (3-тя особа однини).",
    "lex_frame": "Укажіть прийменник, яким керує дієслово.",
}


def _lexical_kind(key: AnswerKey):
    return LATEST.slot(key.tested_constraints[0].skill)


def _lexical_facts(key, diagnosis, material, acceptance=None):
    facts = [
        {"fact_id": "outcome", "statement": _translation_outcome(diagnosis).replace("Відповідь не збігається зі словниковим перекладом.", "Відповідь не збігається зі словником.")},
        {"fact_id": "key", "statement": "Очікувана відповідь: «" + material.lexical.display + "»."},
        {"fact_id": "target", "statement": "Завдання: " + _lexical_kind(key).label + "."},
    ]
    return " ".join(f["statement"] for f in facts), facts


def _lexical_rows(key, diagnosis):
    status, note = _translation_rows(key, diagnosis)[0]["status"], None
    notes = {"ok": "збігається зі словником", "error": "не збігається зі словником"}
    if diagnosis.evidence_kind == "explicit_dont_know":
        note = "відповідь не пригадано"
    elif diagnosis.outcome == "invalid_item":
        note = DIAGNOSIS_NOTES["invalid_item"]
    return [{"feature": _lexical_kind(key).label, "status": status, "note": note or notes[status]}]


LEXICAL = Wording(
    instruction=lambda key: LEXICAL_INSTRUCTIONS[_lexical_kind(key).kind],
    facts=_lexical_facts,
    features=lambda key, diagnosis: [],
    answers=lambda key, material: ([material.lexical.display], key.canonical_answer),
    rows=_lexical_rows,
    languages=lambda key: ("de", "de"),
)
WORDINGS = {"grammar": GRAMMAR, "translation": TRANSLATION, "lexical": LEXICAL}

for _registry in REGISTRIES.values():
    for _kind in _registry.slot_kinds:
        require(_kind.wording in WORDINGS, f"Slot kind {_kind.kind!r} of {_registry.registry_id} names an unknown wording {_kind.wording!r}")


def shown_instruction(key: AnswerKey, stacked: bool) -> str:
    """The instruction as the learner sees it. On a stacked setup a verb meaning task has one text for every verb, so it never says
    whether the verb is reflexive; the old setup keeps its own text."""
    return (stacked_instruction(key) if stacked else None) or wording_for(key).instruction(key)


def wording_for(key: AnswerKey) -> Wording:
    """The wording of the slot kind of a one-slot key (its first tested constraint)."""
    return WORDINGS[LATEST.slot(key.tested_constraints[0].skill).wording]
