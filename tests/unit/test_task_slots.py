"""Task envelope v2 and the kind registry: the one-slot adapter loses nothing, two slots are expressible."""
from importlib.resources import files

import pytest
from pydantic import ValidationError

from delearn.api.models import KIND_LABELS, SKILL_LABELS, BankBundle
from delearn.api.wording import WORDINGS
from delearn.domain.contracts import SKILLS, Exercise
from delearn.domain.handlers import CERTIFIERS, CREDITS, DIAGNOSERS, KEY_VALIDATORS, check_support, handlers
from delearn.domain.kinds import CURRENT, KINDS_V1, KINDS_V2, Registry, SimulatorSpec, SlotKind, registry
from delearn.domain.task import Slot, Task, task_from_bank, task_from_key, task_to_bank
from delearn.generation.models import INSTRUCTIONS
from delearn.learning.forecast import Candidate

BANKS = [BankBundle.model_validate_json(files("delearn").joinpath(f"data/{name}.json").read_text(encoding="utf-8"))
         for name in ("work-bank", "dtz-bank")]
ENTRIES = [entry for bundle in BANKS for entry in bundle.entries]


MAPPINGS = dict(key_validator="dictionary_cells", certifier="choice_certificate", diagnosis="paradigm_sets",
                credit="assessed_features", wording="grammar", skill_state=True, lemma_hint=True, ready_stages=("contract",), target_weight=.5)
TRANSLATION_KINDS = ("translate_uk_de", "translate_de_uk")


def slot_kind(**update) -> SlotKind:
    fields = dict(kind="k", unit_kind="form", constraint_kind="paradigm_cell", instruction_code="fill_present",
                  label="Мітка", aliases=("alias",), simulator=None, **MAPPINGS)
    return SlotKind(**{**fields, **update})


def test_registry_holds_exactly_the_v1_skills_with_every_mapping():
    assert tuple(k.kind for k in KINDS_V1.slot_kinds) == SKILLS
    assert registry("kinds_v1") is KINDS_V1
    assert set(SKILL_LABELS) == set(INSTRUCTIONS) == set(SKILLS)
    assert all(k.skill_state and k.lemma_hint and k.certifier for k in KINDS_V1.slot_kinds)
    assert {k.kind for k in KINDS_V1.slot_kinds if k.simulator} == {"noun_gender", "praesens_form"}
    with pytest.raises(ValueError, match="Unknown kind registry"):
        registry("kinds_v0")
    with pytest.raises(ValueError, match="Unknown slot kind"):
        KINDS_V1.slot("translation")


def test_a_kind_missing_a_mapping_fails_fast():
    for missing in ("unit_kind", "constraint_kind", "instruction_code", "label", "aliases", "simulator", "key_validator",
                    "certifier", "diagnosis", "credit", "wording", "skill_state", "lemma_hint", "ready_stages", "target_weight"):
        fields = dict(kind="k", unit_kind="form", constraint_kind="c", instruction_code="i", label="l", aliases=("a",), simulator=None,
                      **MAPPINGS)
        del fields[missing]
        with pytest.raises(ValidationError, match=missing):
            SlotKind(**fields)
    for empty in ({"label": ""}, {"aliases": ()}, {"instruction_code": ""}):
        with pytest.raises(ValidationError):
            slot_kind(**empty)
    with pytest.raises(ValidationError):
        SimulatorSpec(assessed_features=(), construction="present")


def test_registry_v2_adds_two_translation_kinds_with_their_meaning_units():
    assert CURRENT is KINDS_V2 and registry("kinds_v2") is KINDS_V2
    assert KINDS_V2.slot_kinds[:len(SKILLS)] == KINDS_V1.slot_kinds
    assert KINDS_V2.unit_kinds == ("form", "meaning_uk_de", "meaning_de_uk")
    uk_de, de_uk = (KINDS_V2.slot(kind) for kind in TRANSLATION_KINDS)
    assert (uk_de.unit_kind, de_uk.unit_kind) == ("meaning_uk_de", "meaning_de_uk")
    for kind in (uk_de, de_uk):
        assert (kind.certifier, kind.skill_state, kind.lemma_hint) == (None, False, False)
        assert (kind.key_validator, kind.diagnosis, kind.credit) == ("translation_pair", "translation", "unit_recall")
        assert kind.kind in KIND_LABELS and kind.kind not in SKILL_LABELS
        assert handlers(kind.kind).certify is None
    assert all(handlers(kind).certify is not None for kind in SKILLS)


def test_every_shipped_kind_maps_every_handler_and_wording():
    for current in (KINDS_V1, KINDS_V2):
        check_support(current)
        for kind in current.slot_kinds:
            assert kind.key_validator in KEY_VALIDATORS and kind.diagnosis in DIAGNOSERS and kind.credit in CREDITS
            assert kind.certifier is None or kind.certifier in CERTIFIERS
            assert kind.wording in WORDINGS


def test_a_kind_naming_an_unknown_handler_is_refused_when_the_registry_is_checked():
    for update, name in (({"key_validator": "nothing"}, "nothing"), ({"diagnosis": "nothing"}, "nothing"),
                         ({"credit": "nothing"}, "nothing"), ({"certifier": "nothing"}, "nothing")):
        broken = Registry(registry_id="broken", unit_kinds=("form",), slot_kinds=(slot_kind(**update),))
        with pytest.raises(ValueError, match=name):
            check_support(broken)
    check_support(Registry(registry_id="typing", unit_kinds=("form",), slot_kinds=(slot_kind(certifier=None),)))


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


def test_every_balanced_bank_entry_round_trips_through_the_one_slot_adapter():
    from importlib.resources import files
    from delearn.api.models import BankBundle
    bundle = BankBundle.model_validate_json(files("delearn").joinpath("data/balanced-bank.json").read_text(encoding="utf-8"))
    assert len(bundle.entries) > 400
    for entry in bundle.entries:
        task = task_from_bank(entry.item, entry.exercise)
        assert task_to_bank(task) == (entry.item, entry.exercise)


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
