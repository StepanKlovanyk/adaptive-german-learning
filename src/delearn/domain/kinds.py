"""Versioned registry of unit kinds and slot kinds: the per-kind mappings that were skill-keyed dicts.

A slot kind names its handlers (key validator, distractor certifier, diagnosis, credit) as plain strings.
The callables live in ``delearn.domain.handlers``, which checks that every name resolves; this module stays
free of imports from the contracts that validate against it.
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class SimulatorSpec(_Spec):
    """How the offline simulator builds a synthetic isolated-form unit of this kind."""

    assessed_features: tuple[str, ...] = Field(min_length=1)
    construction: str


class SlotKind(_Spec):
    kind: str = Field(min_length=1)
    unit_kind: str = Field(min_length=1)
    constraint_kind: str = Field(min_length=1)
    instruction_code: str = Field(min_length=1)
    label: str = Field(min_length=1)               # Ukrainian, shown to the learner
    aliases: tuple[str, ...] = Field(min_length=1)  # extra focus-request wordings
    simulator: SimulatorSpec | None
    key_validator: str = Field(min_length=1)       # handler names, resolved in delearn.domain.handlers
    certifier: str | None                          # None: typing only, choice mode is never offered
    diagnosis: str = Field(min_length=1)
    credit: str = Field(min_length=1)
    wording: str = Field(min_length=1)             # instruction, feedback and answer display; resolved in delearn.api.wording
    skill_state: bool                              # True: the kind is one of the learner's tracked skills
    lemma_hint: bool                               # True: the public exercise names the target lemma
    ready_stages: tuple[str, ...] = Field(min_length=1)  # validation stages a ready item must have passed
    target_weight: float = Field(gt=0, le=1)       # share of a learning target this kind's recall is worth in planning


class Registry(_Spec):
    registry_id: str = Field(min_length=1)
    unit_kinds: tuple[str, ...] = Field(min_length=1)
    slot_kinds: tuple[SlotKind, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _complete(self) -> Registry:
        names = [k.kind for k in self.slot_kinds]
        if len(set(names)) != len(names) or len(set(self.unit_kinds)) != len(self.unit_kinds):
            raise ValueError("Duplicate unit or slot kind")
        used = {k.unit_kind for k in self.slot_kinds}
        if used != set(self.unit_kinds):
            raise ValueError(f"Unit kinds and the unit kinds slot kinds use differ: {sorted(used ^ set(self.unit_kinds))}")
        return self

    @property
    def instruction_codes(self) -> frozenset[str]:
        return frozenset(k.instruction_code for k in self.slot_kinds)

    def slot(self, kind: str) -> SlotKind:
        found = [k for k in self.slot_kinds if k.kind == kind]
        if not found:
            raise ValueError(f"Unknown slot kind {kind!r} in registry {self.registry_id}")
        return found[0]


GRAMMAR_STAGES = ("contract", "analyzer", "languagetool", "judge")


def _kind(kind, constraint_kind, instruction_code, label, aliases, simulator=None, *, target_weight=.5) -> SlotKind:
    return SlotKind(kind=kind, unit_kind="form", constraint_kind=constraint_kind, instruction_code=instruction_code,
                    label=label, aliases=aliases, simulator=simulator,
                    key_validator="dictionary_cells", certifier="choice_certificate", diagnosis="paradigm_sets",
                    credit="assessed_features", wording="grammar", skill_state=True, lemma_hint=True, ready_stages=GRAMMAR_STAGES,
                    target_weight=target_weight)


def _translation(kind, unit_kind, instruction_code, label, aliases) -> SlotKind:
    return SlotKind(kind=kind, unit_kind=unit_kind, constraint_kind="lexical_meaning", instruction_code=instruction_code,
                    label=label, aliases=aliases, simulator=None,
                    key_validator="translation_pair", certifier=None, diagnosis="translation", credit="unit_recall",
                    wording="translation", skill_state=False, lemma_hint=False, ready_stages=("contract",),
                    target_weight=1.)


# Target weights: meaning and gender are full targets, paradigm forms and rule facts count half. They sit on slot
# kinds because the unit kind of every grammar slot is "form"; there is no finer unit kind to hang them on.
_GRAMMAR = (
    _kind("noun_gender", "noun_gender", "fill_gender", "Рід іменника", ("Genus", "noun gender", "рід іменника"),
          SimulatorSpec(assessed_features=("gender",), construction="nominal"), target_weight=1.),
    _kind("prep_case", "governed_case", "fill_case", "Відмінок після прийменника",
          ("Präpositionen", "prepositional case", "прийменники")),
    _kind("perfekt_aux", "perfect_auxiliary", "fill_perfekt_aux", "Допоміжне дієслово в Perfekt",
          ("Perfekt Hilfsverb", "perfect auxiliary")),
    _kind("partizip_ii", "paradigm_cell", "fill_participle", "Partizip II",
          ("Partizip II", "past participle", "дієприкметник II")),
    _kind("praeteritum_strong", "paradigm_cell", "fill_preterite", "Неправильні форми Präteritum",
          ("Präteritum", "strong preterite")),
    _kind("praesens_form", "paradigm_cell", "fill_present", "Форма Präsens",
          ("Präsens", "present tense", "теперішній час"),
          SimulatorSpec(assessed_features=("tense", "person", "number"), construction="present")),
    _kind("passive_aux", "process_passive_auxiliary", "fill_process_passive_aux", "Допоміжне дієслово в пасиві",
          ("Passiv", "passive", "пасив", "пасивний стан")),
)
KINDS_V1 = Registry(registry_id="kinds_v1", unit_kinds=("form",), slot_kinds=_GRAMMAR)
KINDS_V2 = Registry(registry_id="kinds_v2", unit_kinds=("form", "meaning_uk_de", "meaning_de_uk"), slot_kinds=(
    *_GRAMMAR,
    _translation("translate_uk_de", "meaning_uk_de", "translate_uk_de", "Переклад з української на німецьку",
                 ("Übersetzung ins Deutsche", "переклад німецькою", "переклад на німецьку")),
    _translation("translate_de_uk", "meaning_de_uk", "translate_de_uk", "Переклад з німецької на українську",
                 ("Übersetzung ins Ukrainische", "переклад українською", "переклад на українську")),
))


def _lexical(kind, unit_kind, label, aliases, *, target_weight=.5) -> SlotKind:
    return SlotKind(kind=kind, unit_kind=unit_kind, constraint_kind="lexical_fact", instruction_code=kind, label=label,
                    aliases=aliases, simulator=None, key_validator="lexical_fact", certifier="lexical_option",
                    diagnosis="lexical", credit="unit_recall", wording="lexical", skill_state=False, lemma_hint=True,
                    ready_stages=("contract",), target_weight=target_weight)


_LEXICAL = (
    _lexical("lex_gender", "gender", "Рід іменника за словником", ("Artikel", "noun article", "артикль"), target_weight=1.),
    _lexical("lex_plural", "plural", "Множина іменника", ("Plural", "noun plural", "множина")),
    _lexical("lex_aux", "aux", "Допоміжне дієслово дієслова (hat/ist)", ("Hilfsverb des Verbs", "verb auxiliary", "hat of ist")),
    _lexical("lex_part2", "part2", "Partizip II дієслова", ("Partizip II des Verbs", "verb participle")),
    _lexical("lex_praet", "praet", "Präteritum дієслова (3-тя особа однини)", ("Präteritum des Verbs", "verb preterite")),
    _lexical("lex_frame", "frame", "Керування дієслова (прийменник)", ("Rektion", "verb preposition", "керування")),
)
KINDS_V3 = Registry(registry_id="kinds_v3", unit_kinds=(*KINDS_V2.unit_kinds, "gender", "plural", "aux", "part2", "praet", "frame"),
                    slot_kinds=(*KINDS_V2.slot_kinds, *_LEXICAL))
_LEXICAL_V4 = (
    _lexical("lex_praes", "praes", "Präsens дієслова (3-тя особа однини)", ("Präsens des Verbs", "verb present", "теперішній час дієслова")),
)
# kinds_v4 adds one lexical kind, the stem-changing Präsens; every earlier slot kind is unchanged.
KINDS_V4 = Registry(registry_id="kinds_v4", unit_kinds=(*KINDS_V3.unit_kinds, "praes"), slot_kinds=(*KINDS_V3.slot_kinds, *_LEXICAL_V4))
REGISTRIES = {r.registry_id: r for r in (KINDS_V1, KINDS_V2, KINDS_V3, KINDS_V4)}
# The registry that new tasks are stamped with; later registries only add slot kinds, so contract checks read LATEST.
CURRENT = KINDS_V2
LATEST = KINDS_V4


def home(kind: str) -> Registry:
    """The registry a new task of this slot kind is stamped with: the first one that holds the kind, so a task keeps its stamp."""
    return next(r for r in (CURRENT, KINDS_V3, KINDS_V4) if any(k.kind == kind for k in r.slot_kinds))


def registry(registry_id: str) -> Registry:
    if registry_id not in REGISTRIES:
        raise ValueError(f"Unknown kind registry {registry_id!r}")
    return REGISTRIES[registry_id]
