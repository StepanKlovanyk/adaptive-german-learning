"""Records of the stacked lexical tasks: the facts a lexical key is checked against, the certificate of every option,
and the composite record that turns a bank item into a one- or two-slot task."""
from __future__ import annotations

from typing import Literal

from pydantic import model_validator

from delearn.domain.contracts import ID, Digest, Strict, require
from delearn.domain.task import Task

CELL_PREFIX = "lexical:"
SEPARATOR = " — "
METHOD_VERSION = "lexical_v1"
OPTION_METHOD = "lexical_options_v1"
COMPOSITE_METHOD = "lexical_composite_v1"
LEAK_POLICY = "lexical_leak_v1"
ARTICLES = ("der", "die", "das")
AUXILIARIES = ("hat", "ist")
CASES = ("Akk", "Dat")
REFLEXIVE = ("sich", "без sich")
# The one instruction of every typed verb meaning task on a stacked setup: it must not say whether the verb is reflexive.
VERB_MEANING_INSTRUCTION = "Введіть німецьке дієслово в інфінітиві; якщо воно зворотне, додайте sich."


def stacked_instruction(key) -> str | None:
    """The fixed instruction a stacked setup shows for the slot of this key, or None when its ordinary wording applies."""
    if key.tested_constraints[0].skill == "translate_uk_de" and key.target_units[0].form.pos == "VERB":
        return VERB_MEANING_INSTRUCTION
    return None
# Closed fact domains give fewer options; every open fact needs MAX_OPTIONS.
MAX_OPTIONS = 4
DOMAINS = {"gender": ARTICLES, "aux": AUXILIARIES, "frame_case": CASES, "reflexive": REFLEXIVE}
Fact = Literal["gender", "plural", "aux", "part2", "praet", "praes", "preposition", "frame_case", "lexeme", "reflexive"]
KIND_OF_FACT = {"gender": "lex_gender", "plural": "lex_plural", "aux": "lex_aux", "part2": "lex_part2", "praet": "lex_praet", "praes": "lex_praes",
                "preposition": "lex_frame", "frame_case": "lex_frame"}
# The expected fact a sub-choice tests, by the slot kind's own fact.
SUB_FACTS = ("lexeme", "reflexive", "preposition", "frame_case")

FrameCase = Literal["Akk", "Dat"]
# Prepositions of the frames: the two-way ones take Akk or Dat by the sense, the others always one case.
TWO_WAY = ("an", "auf", "hinter", "in", "neben", "über", "unter", "vor", "zwischen")
FIXED: dict[str, FrameCase] = {
    **dict.fromkeys(("bis", "durch", "für", "gegen", "ohne", "um"), "Akk"),
    **dict.fromkeys(("ab", "aus", "bei", "gegenüber", "mit", "nach", "seit", "von", "zu"), "Dat"),
}


def preposition_class(preposition: str) -> Literal["two_way", "Akk", "Dat"]:
    """two_way for a Wechselpräposition, else the one case it governs."""
    if preposition in TWO_WAY:
        return "two_way"
    if preposition in FIXED:
        return FIXED[preposition]
    raise ValueError(f"Unknown preposition {preposition!r}")


class OptionCertificate(Strict):
    """Why one option is right or certainly wrong; ``verify_option`` recomputes it from ``evidence`` alone."""

    slot_id: ID
    sub_id: ID | None
    choice_id: ID
    surface: str
    fact: Fact
    correct: bool
    rule_id: ID
    evidence: dict[str, list[str]]
    method_version: Literal["lexical_options_v1"] = OPTION_METHOD
    facts_sha256: Digest


class LexicalMaterial(Strict):
    """What a lexical key is checked against: the sentence around the gap, the dictionary fact, and the option certificates."""

    kind: ID                              # slot kind of the key
    prompt: str                           # sentence text before the gap
    suffix: str                           # sentence text after the gap
    display: str                          # the answer as feedback shows it
    case: Literal["Akk", "Dat"] | None    # frame kinds: the case the preposition governs in the sense
    facts_sha256: Digest
    options: list[OptionCertificate]


class CompositeCertificate(Strict):
    """The checks one stacked task passed: the leak policy, the content hash, the option certificates of every slot."""

    method_version: Literal["lexical_composite_v1"] = COMPOSITE_METHOD
    leak_policy: Literal["lexical_leak_v1"] = LEAK_POLICY
    task_sha256: Digest
    checks: list[ID]
    options: list[OptionCertificate]


class Composite(Strict):
    """A bank entry as a task: one or two slots. The entry's item stays a valid item for the anchor slot."""

    task: Task
    attached_material: LexicalMaterial | None  # the attached slot's material; absent for a one-slot task
    typing_shown: str                           # text next to the typing input of the last slot, such as " + Akk"
    certificate: CompositeCertificate

    @model_validator(mode="after")
    def _attached_iff_two_slots(self):
        require((len(self.task.slots) == 2) == (self.attached_material is not None), "Attached material belongs to the second slot")
        return self


