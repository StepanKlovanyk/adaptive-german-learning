"""Versioned registry of unit kinds and slot kinds: the per-kind mappings that were skill-keyed dicts.

Shared behaviour (key construction, distractor certification, credit) is one implementation for every
kind today, so it is not registered here. Constraint kinds are plain strings to keep this module free of
imports from the contracts that validate against it.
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

    def slot(self, kind: str) -> SlotKind:
        found = [k for k in self.slot_kinds if k.kind == kind]
        if not found:
            raise ValueError(f"Unknown slot kind {kind!r} in registry {self.registry_id}")
        return found[0]


def _kind(kind, constraint_kind, instruction_code, label, aliases, simulator=None) -> SlotKind:
    return SlotKind(kind=kind, unit_kind="form", constraint_kind=constraint_kind, instruction_code=instruction_code,
                    label=label, aliases=aliases, simulator=simulator)


KINDS_V1 = Registry(registry_id="kinds_v1", unit_kinds=("form",), slot_kinds=(
    _kind("noun_gender", "noun_gender", "fill_gender", "Рід іменника", ("Genus", "noun gender", "рід іменника"),
          SimulatorSpec(assessed_features=("gender",), construction="nominal")),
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
))
REGISTRIES = {KINDS_V1.registry_id: KINDS_V1}
CURRENT = KINDS_V1


def registry(registry_id: str) -> Registry:
    if registry_id not in REGISTRIES:
        raise ValueError(f"Unknown kind registry {registry_id!r}")
    return REGISTRIES[registry_id]
