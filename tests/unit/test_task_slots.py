"""Task envelope v2 and the kind registry: the one-slot adapter loses nothing, two slots are expressible."""
from importlib.resources import files

import pytest
from pydantic import ValidationError

from delearn.api.models import SKILL_LABELS, BankBundle
from delearn.domain.contracts import SKILLS, Exercise
from delearn.domain.kinds import KINDS_V1, Registry, SimulatorSpec, SlotKind, registry
from delearn.domain.task import Slot, Task, task_from_bank, task_from_key, task_to_bank
from delearn.generation.models import INSTRUCTIONS
from delearn.learning.forecast import Candidate

BANKS = [BankBundle.model_validate_json(files("delearn").joinpath(f"data/{name}.json").read_text(encoding="utf-8"))
         for name in ("work-bank", "dtz-bank")]
ENTRIES = [entry for bundle in BANKS for entry in bundle.entries]


def slot_kind(**update) -> SlotKind:
    fields = dict(kind="k", unit_kind="form", constraint_kind="paradigm_cell", instruction_code="fill_present",
                  label="Мітка", aliases=("alias",), simulator=None)
    return SlotKind(**{**fields, **update})


def test_registry_holds_exactly_the_v1_skills_with_every_mapping():
    assert tuple(k.kind for k in KINDS_V1.slot_kinds) == SKILLS
    assert registry("kinds_v1") is KINDS_V1
    assert set(SKILL_LABELS) == set(INSTRUCTIONS) == set(SKILLS)
    assert {k.kind for k in KINDS_V1.slot_kinds if k.simulator} == {"noun_gender", "praesens_form"}
    with pytest.raises(ValueError, match="Unknown kind registry"):
        registry("kinds_v0")
    with pytest.raises(ValueError, match="Unknown slot kind"):
        KINDS_V1.slot("translation")


def test_a_kind_missing_a_mapping_fails_fast():
    for missing in ("unit_kind", "constraint_kind", "instruction_code", "label", "aliases", "simulator"):
        fields = dict(kind="k", unit_kind="form", constraint_kind="c", instruction_code="i", label="l", aliases=("a",), simulator=None)
        del fields[missing]
        with pytest.raises(ValidationError, match=missing):
            SlotKind(**fields)
    for empty in ({"label": ""}, {"aliases": ()}, {"instruction_code": ""}):
        with pytest.raises(ValidationError):
            slot_kind(**empty)
    with pytest.raises(ValidationError):
        SimulatorSpec(assessed_features=(), construction="present")


def test_a_registry_rejects_duplicates_and_unit_kinds_without_a_user():
    with pytest.raises(ValidationError, match="differ"):
        Registry(registry_id="r", unit_kinds=("form",), slot_kinds=(slot_kind(unit_kind="sense"),))
    with pytest.raises(ValidationError, match="differ"):
        Registry(registry_id="r", unit_kinds=("form", "word"), slot_kinds=KINDS_V1.slot_kinds)
    with pytest.raises(ValidationError, match="Duplicate"):
        Registry(registry_id="r", unit_kinds=("form",), slot_kinds=(slot_kind(), slot_kind()))


def test_every_packaged_bank_entry_round_trips_through_the_one_slot_adapter():
    assert len(ENTRIES) > 400
    for entry in ENTRIES:
        task = task_from_bank(entry.item, entry.exercise)
        assert Task.model_validate_json(task.model_dump_json()) == task
        assert task_to_bank(task) == (entry.item, entry.exercise)
        assert [s.slot_id for s in task.slots] == ["gap"] and task.slots[0].unit == entry.item.answer_key.target_units[0]


def test_candidates_from_tasks_equal_the_direct_v1_construction():
    for entry in ENTRIES:
        item, exercise = entry.item, entry.exercise
        direct = Candidate(item_id=item.item_id, revision=item.revision, unit_id=item.answer_key.target_units[0].unit_id,
                           target_skill=item.target_skill, format=exercise.format, choice_count=len(exercise.choices),
                           certified_distractors=exercise.format == "multiple_choice")
        assert Candidate.from_bank(item, exercise) == direct
        assert Candidate.from_task(task_from_bank(item, exercise)) == direct
        typed = Exercise.model_validate({**exercise.model_dump(), "format": "type_form", "choices": []})
        assert Candidate.from_task(task_from_bank(item, typed)).choice_count == 0


def test_a_task_from_a_key_alone_is_a_ready_typing_task():
    key = ENTRIES[0].item.answer_key
    task = task_from_key(key, ENTRIES[0].item.target_skill)
    assert task.bank is None and task.status == "ready" and task.slots[0].mode == "type_form"
    assert Candidate.from_task(task).choice_count == 0
    with pytest.raises(ValueError, match="v1 form"):
        task_to_bank(task)


def test_the_envelope_expresses_two_slots_but_only_one_slot_tasks_are_scheduled():
    first, second = ENTRIES[0].item, next(e.item for e in ENTRIES if e.item.answer_key.target_units != ENTRIES[0].item.answer_key.target_units)
    slots = [Slot(slot_id="a", kind=first.target_skill, mode="type_form", unit=first.answer_key.target_units[0], choices=[], key=first.answer_key),
             Slot(slot_id="b", kind=second.target_skill, mode="type_form", unit=second.answer_key.target_units[0], choices=[], key=second.answer_key)]
    task = Task(registry_id="kinds_v1", task_id="stacked", revision=1, status="ready", sentence_with_marker="{a} und {b}", slots=slots, bank=None)
    assert Task.model_validate_json(task.model_dump_json()) == task
    with pytest.raises(ValueError, match="one-slot"):
        Candidate.from_task(task)
    for update, message in (
        ({"sentence_with_marker": "{a} und {a}"}, "one marker per slot"),
        ({"sentence_with_marker": "{a} und"}, "one marker per slot"),
        ({"slots": [slots[0], slots[1].model_copy(update={"slot_id": "a"})], "sentence_with_marker": "{a}"}, "Duplicate slot IDs"),
        ({"registry_id": "kinds_v0"}, "Unknown kind registry"),
        ({"slots": slots + slots}, "at most 2"),
    ):
        with pytest.raises(ValidationError, match=message):
            Task(**{**task.model_dump(), **update})


def test_a_slot_must_match_its_key():
    first = ENTRIES[0].item
    unit = first.answer_key.target_units[0]
    fields = dict(slot_id="gap", kind=first.target_skill, mode="type_form", unit=unit, choices=[], key=first.answer_key)
    Slot(**fields)
    other = next(s for s in SKILLS if s not in {c.skill for c in first.answer_key.tested_constraints})
    with pytest.raises(ValidationError, match="not tested"):
        Slot(**{**fields, "kind": other})
    with pytest.raises(ValidationError, match="typing none"):
        Slot(**{**fields, "mode": "multiple_choice"})
    with pytest.raises(ValidationError, match="exactly the slot unit"):
        Slot(**{**fields, "unit": next(e.item.answer_key.target_units[0] for e in ENTRIES if e.item.answer_key.target_units[0] != unit)})


def test_a_multiple_choice_slot_needs_certified_choices_that_match_its_key():
    mc = next(e for e in ENTRIES if e.exercise.format == "multiple_choice")
    item, choices = mc.item, mc.exercise.choices
    fields = dict(slot_id="gap", kind=item.target_skill, mode="multiple_choice", unit=item.answer_key.target_units[0],
                  choices=choices, key=item.answer_key)
    Slot(**fields)
    uncertified = item.answer_key.model_copy(update={"distractors": []})
    with pytest.raises(ValidationError, match="needs a certificate"):
        Slot(**{**fields, "key": uncertified, "choices": choices[:2]})
    with pytest.raises(ValidationError, match="exactly one accepted choice"):
        Slot(**{**fields, "choices": [c for c in choices if c.choice_id != "accepted"]})
    renamed = [c.model_copy(update={"text": c.text + "x"}) if c.choice_id != "accepted" else c for c in choices]
    with pytest.raises(ValidationError, match="surface differs"):
        Slot(**{**fields, "choices": renamed})
