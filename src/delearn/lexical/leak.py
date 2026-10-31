"""The composite certificate: a deterministic check over the final stacked task, run at build time and again on import.

It refuses a task whose visible layers show the key of an asked slot, whose noun settles its own gender by ending,
whose options or controls give the answer away, whose slots are not one anchor with at most one dependent, or whose
options break the composition rule. Nothing is repaired: a refused task is excluded from the bank with the named reason.
"""
from __future__ import annotations

import re
from collections import defaultdict

from delearn.domain.contracts import require
from delearn.domain.handlers import handlers
from delearn.domain.task import Slot, Task
from delearn.lexical.models import (
    ARTICLES, COMPOSITE_METHOD, LEAK_POLICY, REFLEXIVE, VERB_MEANING_INSTRUCTION, Composite, CompositeCertificate, OptionCertificate, preposition_class, stacked_instruction,
)
from delearn.lexical.options import composition_problems, public
from delearn.repro import digest

CHECKS = ("gender_not_settled_by_suffix", "key_not_visible", "option_composition", "options_not_giveaway", "structure")
# Endings that settle the gender of a German noun by rule; an entry of the dictionary that disagrees stops the build.
SUFFIX_GENDER = {
    "Fem": ("ung", "heit", "keit", "schaft", "ion", "tät", "ik", "ur", "erin"),
    "Masc": ("ling", "ismus"),
    "Neut": ("chen", "lein", "ment", "um"),
}
WORD = re.compile(r"\w+")
MARKER = re.compile(r"\{[^{}]+\}")


class LeakRefused(ValueError):
    """The task failed the checks named in ``codes``."""

    def __init__(self, findings: list[tuple[str, str]]):
        self.findings = findings
        self.codes = sorted({code for code, _ in findings})
        super().__init__("Composite refused: " + "; ".join(f"{code}: {detail}" for code, detail in findings))


def gender_by_suffix(lemma: str) -> str | None:
    found = {gender for gender, endings in SUFFIX_GENDER.items() for ending in endings if lemma.casefold().endswith(ending)}
    return found.pop() if len(found) == 1 else None


def _words(text: str) -> list[str]:
    return [w.casefold() for w in WORD.findall(text)]


def _contains(words: list[str], phrase: list[str]) -> bool:
    return bool(phrase) and any(words[i:i + len(phrase)] == phrase for i in range(len(words) - len(phrase) + 1))


def _slot_choices(slot: Slot) -> dict[str | None, list[tuple[str, str]]]:
    """The public (id, text) options of a slot by sub-choice id; None for a flat choice list."""
    if slot.sub_choices:
        return {s.sub_id: [(c.choice_id, c.text) for c in s.choices] for s in slot.sub_choices}
    return {None: [(c.choice_id, c.text) for c in slot.choices]} if slot.choices else {}


def _keys(slot: Slot) -> list[list[str]]:
    """Every answer a slot accepts, as word lists, and its lemma."""
    answers = {*slot.key.accepted_answers, slot.unit.lemma} if slot.kind.startswith("translate_") else set(slot.key.accepted_answers)
    return [_words(a) for a in sorted(answers)]


def option_groups(composite: Composite) -> dict[tuple[str, str | None], list[OptionCertificate]]:
    groups: dict[tuple[str, str | None], list[OptionCertificate]] = defaultdict(list)
    for o in composite.certificate.options:
        groups[(o.slot_id, o.sub_id)].append(o)
    if composite.attached_material is not None and composite.attached_material.options:
        groups[(composite.task.slots[1].slot_id, None)] = list(composite.attached_material.options)
    return dict(groups)


def final_instructions(task: Task) -> dict[str, str]:
    """The fixed instruction a stacked setup shows for each slot that has one (api.wording.shown_instruction uses the same rule)."""
    return {slot.slot_id: text for slot in task.slots if (text := stacked_instruction(slot.key))}


def leak_findings(task: Task, groups: dict[tuple[str, str | None], list[OptionCertificate]], typing_shown: str,
                  cases: dict[str, str], instructions: dict[str, str] | None = None) -> list[tuple[str, str]]:
    """(code, detail) of everything wrong with the stacked task; ``cases`` maps a frame slot id to its key's case and
    ``instructions`` a slot id to the instruction the learner reads."""
    found: list[tuple[str, str]] = []
    for slot in task.slots:
        # The instruction of a verb meaning slot is the same for every verb, so it does not tell whether sich stands.
        if slot.kind.startswith("translate_") and any(s.feature == "reflexive" for s in slot.sub_choices) and (instructions or {}).get(slot.slot_id) != VERB_MEANING_INSTRUCTION:
            found.append(("key_visible", f"{slot.slot_id}: the instruction differs by the verb"))
    slots = list(task.slots)
    # Structure: one anchor, at most one dependent slot on it, no unit twice.
    if len(slots) > 2:
        found.append(("structure", "more than two slots"))
    if slots and slots[0].depends_on is not None:
        found.append(("structure", "the anchor depends on a slot"))
    for slot in slots[1:]:
        if slot.depends_on != slots[0].slot_id:
            found.append(("structure", f"{slot.slot_id} does not depend on the anchor"))
    if len({s.unit.unit_id for s in slots}) != len(slots):
        found.append(("structure", "the same unit twice"))
    if len(slots) == 2 and not _belongs(*slots):
        found.append(("structure", f"{slots[1].unit.unit_id} is not a fact of the anchor {slots[0].unit.unit_id}"))
    sentence = MARKER.sub(" ", task.sentence_with_marker)
    for slot in slots:
        # The key of an asked slot must not show in the sentence, the shown typing text or the options of another slot.
        layers = [("the sentence", sentence), ("the typing text", typing_shown)]
        layers += [(f"the options of {other.slot_id}", " ".join(text for rows in _slot_choices(other).values() for _, text in rows))
                   for other in slots if other is not slot]
        for name, text in layers:
            words = _words(text)
            for phrase in _keys(slot):
                if _contains(words, phrase):
                    found.append(("key_visible", f"{slot.slot_id}: {' '.join(phrase)!r} shows in {name}"))
        if slot.kind == "lex_gender" and gender_by_suffix(slot.unit.lemma) is not None:
            found.append(("gender_not_settled_by_suffix", f"{slot.unit.lemma} settles its gender by ending"))
        found += _giveaways(slot, groups) + _expected(slot, groups, cases.get(slot.slot_id))
    # Every public option has its certificate, and every certificate group follows the composition rule.
    shown = {(s.slot_id, sub): rows for s in slots for sub, rows in _slot_choices(s).items()}
    for key, options in groups.items():
        if key not in shown:
            found.append(("option_composition", f"certificates for {key} without a control"))
        elif sorted(shown[key]) != sorted((c.choice_id, c.text) for c in public(options)):
            found.append(("option_composition", f"{key}: public options differ from the certified ones"))
        found += [("option_composition", f"{key}: {problem}") for problem in composition_problems(options)]
    found += [("option_composition", f"{key}: no certified options") for key in shown if key not in groups]
    return found


def _belongs(anchor: Slot, attached: Slot) -> bool:
    """The attached fact is the anchor's own: the noun's gender, or the frame of the very sense the anchor asks."""
    if anchor.unit.lemma_id != attached.unit.lemma_id:
        return False
    if attached.kind == "lex_frame":
        return anchor.unit.form_id == "meaning.ukde." + attached.unit.form_id.removeprefix("frame.")
    return True


def shown_findings(task: Task, typing_shown: str, cases: dict[str, str]) -> list[tuple[str, str]]:
    """What stands next to the typing input is signed with the task: the frame's case there, and nothing else."""
    last = task.slots[-1]
    wanted = f" + {cases.get(last.slot_id)}" if last.kind == "lex_frame" else ""
    return [] if typing_shown == wanted else [("structure", f"the text next to the typing input is {typing_shown!r}, not {wanted!r}")]


def task_digest(task: Task, typing_shown: str) -> str:
    """The hash a certificate holds: the task and the text shown next to its typing input."""
    return digest({"task": task.model_dump(mode="json"), "typing_shown": typing_shown})


def _giveaways(slot: Slot, groups) -> list[tuple[str, str]]:
    found = []
    subs = {s.sub_id: s for s in slot.sub_choices}
    if slot.kind.startswith("translate_") and slot.sub_choices:
        # The sich control is on every verb meaning slot, and on no noun slot: its presence says nothing.
        wanted = {"lexeme", "reflexive"} if slot.unit.form.pos == "VERB" else {"lexeme"}
        if set(subs) != wanted:
            found.append(("options_not_giveaway", f"{slot.slot_id}: controls {sorted(subs)} instead of {sorted(wanted)}"))
        options = groups.get((slot.slot_id, "lexeme"), [])
        if len({o.surface[:1].isupper() for o in options}) > 1 or any(_words(o.surface)[:1] and _words(o.surface)[0] in ARTICLES for o in options):
            found.append(("options_not_giveaway", f"{slot.slot_id}: options differ in capitalization or carry an article"))
        if any(o.evidence.get("pos") != o.evidence.get("target_pos") and not o.correct for o in options):
            found.append(("options_not_giveaway", f"{slot.slot_id}: an option of another part of speech"))
        if any(" " in o.surface for o in options):
            found.append(("options_not_giveaway", f"{slot.slot_id}: an option that is more than a bare lemma"))
    if slot.kind == "lex_frame" and slot.sub_choices:
        options = groups.get((slot.slot_id, "preposition"), [])
        key = slot.key.canonical_answer
        two_way = preposition_class(key) == "two_way"
        if ("frame_case" in subs) != two_way:
            found.append(("options_not_giveaway", f"{slot.slot_id}: the case control must be present exactly for a two-way preposition"))
        if any((preposition_class(o.surface) == "two_way") != two_way for o in options):
            found.append(("options_not_giveaway", f"{slot.slot_id}: options mix two-way and fixed-case prepositions"))
    if slot.kind == "lex_gender" and slot.choices and sorted(c.text for c in slot.choices) != sorted(ARTICLES):
        found.append(("options_not_giveaway", f"{slot.slot_id}: gender options are not the three articles"))
    return found


def _expected(slot: Slot, groups, case: str | None) -> list[tuple[str, str]]:
    """The right option of every control is the key's own value."""
    wanted = {"lexeme": slot.unit.lemma, "reflexive": REFLEXIVE[0] if slot.key.canonical_answer.startswith("sich ") else REFLEXIVE[1],
              "preposition": slot.key.canonical_answer, "frame_case": case}
    found = []
    for sub in slot.sub_choices:
        right = [o.surface for o in groups.get((slot.slot_id, sub.sub_id), []) if o.correct]
        if right != [wanted[sub.feature]]:
            found.append(("option_composition", f"{slot.slot_id}.{sub.sub_id}: the right option is {right}, not the key's {wanted[sub.feature]!r}"))
    return found


def certify_composite(task: Task, groups: dict[tuple[str, str | None], list[OptionCertificate]], typing_shown: str,
                      cases: dict[str, str]) -> CompositeCertificate:
    findings = leak_findings(task, groups, typing_shown, cases, final_instructions(task)) + shown_findings(task, typing_shown, cases)
    if findings:
        raise LeakRefused(findings)
    return CompositeCertificate(task_sha256=task_digest(task, typing_shown), checks=list(CHECKS),
                                options=[o for options in groups.values() for o in options if o.sub_id is not None])


def verify_composite(item, exercise, material, composite: Composite) -> None:
    """The record again against its bank item and material: same checks, same hashes."""
    task, certificate = composite.task, composite.certificate
    anchor = task.slots[0]
    require(task.registry_id == "kinds_v3", "A stacked task is a kinds_v3 task")
    require(anchor.key == item.answer_key and anchor.kind == item.target_skill and anchor.unit == item.answer_key.target_units[0],
            "The anchor slot is the entry's item")
    cases = {}
    if anchor.kind == "lex_frame":
        require(material.lexical is not None and material.lexical.case is not None, "A frame anchor needs its case")
        cases[anchor.slot_id] = material.lexical.case
        require(exercise.sentence_with_marker == task.sentence_with_marker + composite.typing_shown and len(task.slots) == 1,
                "The frame item shows the case next to its typing input")
    if len(task.slots) == 2:
        attached = task.slots[1]
        require(composite.attached_material is not None and composite.attached_material.kind == attached.kind,
                "Attached material belongs to the attached slot")
        shown = material.model_copy(update={"lexical": composite.attached_material, "translation": None,
                                                  "manifest_sha256": composite.attached_material.facts_sha256})
        handlers(attached.kind).validate_key(attached.key, shown)
        for tag in attached.key.distractors:
            handlers(attached.kind).certify(attached.key, tag, shown.option_certificates()[tag.choice_id], shown)
        if composite.attached_material.case is not None:
            cases[attached.slot_id] = composite.attached_material.case
    groups = option_groups(composite)
    findings = leak_findings(task, groups, composite.typing_shown, cases, final_instructions(task)) + shown_findings(task, composite.typing_shown, cases)
    require(not findings, "Composite refused: " + "; ".join(f"{code}: {detail}" for code, detail in findings))
    require(certificate.method_version == COMPOSITE_METHOD and certificate.leak_policy == LEAK_POLICY and certificate.checks == sorted(CHECKS),
            "The certificate names other checks")
    require(certificate.task_sha256 == task_digest(task, composite.typing_shown), "The task or its shown text changed after it was certified")
    require(all(o.sub_id is not None for o in certificate.options), "Option certificates of the record belong to sub-choices")
