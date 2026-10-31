"""Passive-auxiliary choices of the bank: rebuild them without foils that are valid answers, and refuse any that remain.

A passive gap asks for the werden auxiliary. A form of sein next to the participle is a valid Zustandspassiv, and a
Konjunktiv form of werden (würde, würden, werde) next to the participle is a valid passive too, so such an option can be
a second correct answer. ``passive_aux_foils`` in the distractor module names the options that cannot; this module
applies that rule to existing entries (a new revision of each, with the validation evidence carried over and relabelled
as in the re-keying) and gives the bank gate the check that no served option is a valid passive.
"""
from __future__ import annotations

import json
from functools import lru_cache
from importlib.resources import files

from delearn.api.models import BankBundle, BankEntry, Material
from delearn.diagnosis.distractors import PASSIVE_FOILS_METHOD, attach_choices, build_choices, passive_aux_foils
from delearn.domain.boundaries import contract_hash, template_hash
from delearn.domain.contracts import AnswerKey, Exercise, TaskBankItem, require

MIN_CHOICES = 3  # the bank's own minimum for a multiple-choice task (see the content policy of the bank build)
INVALID_CHOICES = "passive_choice_is_a_valid_passive"


@lru_cache(maxsize=1)
def active_subjects() -> dict[str, str]:
    """Item id -> reason, for the passive tasks whose subject can act (``data/passive-active-subjects.json``)."""
    data = json.loads(files("delearn").joinpath("data/passive-active-subjects.json").read_text(encoding="utf-8"))
    require(data["schema_version"] == "1.0" and all(data["items"].values()), "Every task with an acting subject needs a reason")
    return data["items"]


def valid_passive_choices(entry: BankEntry) -> list[str]:
    """The served options of a multiple-choice passive-auxiliary task that are a form of sein or a Konjunktiv form of werden."""
    if entry.item.target_skill != "passive_aux" or entry.exercise.format != "multiple_choice":
        return []
    answers = set(entry.item.answer_key.accepted_answers)
    forms = {c.surface for c in entry.material.cells if c.lemma_id == "de:AUX:sein"}
    forms |= {c.surface for c in entry.material.cells if c.lemma_id == "de:AUX:werden" and c.morph.mood == "Sub"}
    return sorted(c.text for c in entry.exercise.choices if c.choice_id != "accepted" and c.text in forms - answers)


def _stages(item: TaskBankItem, revision: int, key: AnswerKey, template: str) -> list:
    prefix = PASSIVE_FOILS_METHOD + ":"
    return [{**stage.model_dump(), "item_revision": revision, "contract_sha256": key.contract_sha256,
             "exercise_template_sha256": template, "revision": prefix + stage.revision.removeprefix(prefix),
             "reason_codes": [*dict.fromkeys([*stage.reason_codes, PASSIVE_FOILS_METHOD])]} for stage in item.validation]


def rechoose_passive(entry: BankEntry, *, active_reading: bool = False) -> BankEntry:
    """A multiple-choice passive-auxiliary entry with its options rebuilt from ``passive_aux_foils``.

    The sentence, the gap and the answer stay. With fewer than three certified options the entry becomes a typing task,
    as the bank build does when it cannot certify enough options. ``active_reading`` marks an entry whose subject can act
    (a person or an institution), so that haben plus the participle may be a valid active sentence: it offers no foil.
    """
    item, exercise, material = entry.item, entry.exercise, entry.material
    require(item.target_skill == "passive_aux" and exercise.format == "multiple_choice", "Only a multiple-choice passive task is rebuilt")
    revision = item.revision + 1
    data = {**item.answer_key.model_dump(), "revision": revision, "distractors": []}
    bare = AnswerKey.model_validate({**data, "contract_sha256": contract_hash(AnswerKey.model_validate(data))})
    lexicon = material.lexicon()
    choices = build_choices(bare, lexicon, rules=material.rules, candidates=set() if active_reading else passive_aux_foils(bare, lexicon))
    if len(choices.choices) < MIN_CHOICES:
        choices = choices.model_copy(update={"format": "type_form", "choices": [], "distractors": [], "certificates": []})
    # The key keeps its content; the revision and the options are what change, so the contract hash is recomputed again.
    key = attach_choices(bare, choices)
    new_exercise = Exercise.model_validate({**exercise.model_dump(), "revision": revision, "format": choices.format,
                                            "choices": [c.model_dump() for c in choices.choices]})
    template = template_hash(new_exercise)
    new_item = TaskBankItem.model_validate({**item.model_dump(), "revision": revision, "answer_key": key,
                                            "exercise_template_sha256": template,
                                            "validation": _stages(item, revision, key, template)})
    new_material = Material.model_validate({**material.model_dump(), "certificates": [c.model_dump() for c in choices.certificates]})
    new_material.validate_for(new_item, new_exercise)
    return BankEntry(item=new_item, exercise=new_exercise, material=new_material)


def rechoose_bundle(bundle: BankBundle, active_reading: frozenset[str] | None = None) -> tuple[BankBundle, list[str]]:
    """The bundle with every multiple-choice passive-auxiliary entry rebuilt, and the item ids that became typing tasks.

    ``active_reading`` holds the ids of the entries whose subject can act (see ``rechoose_passive``); by default the
    packaged list."""
    active_reading = frozenset(active_subjects()) if active_reading is None else active_reading
    entries, typed = [], []
    for entry in bundle.entries:
        if entry.item.target_skill == "passive_aux" and entry.exercise.format == "multiple_choice":
            entry = rechoose_passive(entry, active_reading=entry.item.item_id in active_reading)
            if entry.exercise.format == "type_form":
                typed.append(entry.item.item_id)
        entries.append(entry)
    return BankBundle(entries=entries), typed
