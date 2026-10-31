"""Passive-auxiliary options: no form of sein and no Konjunktiv form of werden is offered, and the gate refuses one."""
from importlib.resources import files

import pytest

from delearn.api.models import BankBundle
from delearn.app_setup.bank_passive import rechoose_passive, valid_passive_choices
from delearn.diagnosis.distractors import PASSIVE_FOILS_METHOD, build_choices, passive_aux_foils


@pytest.fixture(scope='module')
def passive():
    bundle = BankBundle.model_validate_json(files('delearn').joinpath('data/balanced-bank.json').read_text(encoding='utf-8'))
    return [e for e in bundle.entries if e.item.target_skill == 'passive_aux']


def multiple_choice(entries):
    return [e for e in entries if e.exercise.format == 'multiple_choice']


def with_choice(entry, text):
    """The entry with its first wrong option replaced by ``text`` (served choices only; the key is not touched)."""
    choices = [c.model_copy(update={'text': text}) if i == 1 else c for i, c in enumerate(entry.exercise.choices)]
    return entry.model_copy(update={'exercise': entry.exercise.model_copy(update={'choices': choices})})


def test_the_packaged_passive_tasks_offer_only_haben_forms_as_wrong_options(passive):
    served = multiple_choice(passive)
    assert served
    for entry in served:
        assert valid_passive_choices(entry) == []
        assert 3 <= len(entry.exercise.choices) <= 4
        haben = {c.surface for c in entry.material.cells if c.lemma_id == 'de:AUX:haben'}
        assert {c.text for c in entry.exercise.choices[1:]} <= haben


def test_a_task_with_a_form_of_sein_or_a_konjunktiv_form_of_werden_is_refused(passive):
    past_plural = next(e for e in multiple_choice(passive) if e.item.answer_key.canonical_answer == 'wurden')
    assert valid_passive_choices(past_plural) == []
    assert valid_passive_choices(with_choice(past_plural, 'waren')) == ['waren']
    assert valid_passive_choices(with_choice(past_plural, 'würden')) == ['würden']
    assert valid_passive_choices(with_choice(past_plural, 'hatten')) == []


def test_the_foils_are_the_haben_forms_of_the_gap_cell(passive):
    by_answer = {}
    for entry in passive:
        lexicon = entry.material.lexicon()
        by_answer.setdefault(entry.item.answer_key.canonical_answer, set()).add(frozenset(passive_aux_foils(entry.item.answer_key, lexicon)))
    assert by_answer['werden'] == {frozenset({'haben'})}
    assert by_answer['wurde'] == {frozenset({'hatte', 'hätte'})}
    assert by_answer['wurden'] == {frozenset({'hatten', 'hätten'})}
    assert all(not ({'sind', 'seien', 'waren', 'würden', 'würde'} & foils) for sets in by_answer.values() for foils in sets)


def test_the_default_choices_still_offer_a_form_of_sein(passive):
    entry = multiple_choice(passive)[0]
    key, lexicon = entry.item.answer_key, entry.material.lexicon()
    default = build_choices(key, lexicon, rules=entry.material.rules)
    assert {c.text for c in default.choices} & {c.surface for c in entry.material.cells if c.lemma_id == 'de:AUX:sein'}


def test_rebuilding_an_entry_is_stable_and_versioned(passive):
    entry = multiple_choice(passive)[0]
    again = rechoose_passive(entry)
    assert [c.text for c in again.exercise.choices] == [c.text for c in entry.exercise.choices]
    assert again.item.revision == entry.item.revision + 1 and again.exercise.revision == entry.exercise.revision + 1
    assert all(PASSIVE_FOILS_METHOD in stage.reason_codes and stage.revision.startswith(PASSIVE_FOILS_METHOD + ':')
               for stage in again.item.validation)


def test_an_entry_whose_subject_can_act_gets_no_foil_and_becomes_a_typing_task(passive):
    typed = rechoose_passive(multiple_choice(passive)[0], active_reading=True)
    assert typed.exercise.format == 'type_form' and typed.exercise.choices == [] and typed.item.answer_key.distractors == []


def test_a_task_without_three_certified_options_is_typed(passive):
    # The present plural cell has one haben form, so no multiple-choice task keeps it.
    present = [e for e in passive if e.item.answer_key.canonical_answer == 'werden']
    assert present and all(e.exercise.format == 'type_form' for e in present)


def test_every_listed_acting_subject_is_a_typing_task_with_a_reason(passive):
    from delearn.app_setup.bank_passive import active_subjects
    listed = active_subjects()
    by_id = {e.item.item_id: e for e in passive}
    assert listed and set(listed) <= set(by_id)
    assert all(by_id[i].exercise.format == 'type_form' and by_id[i].exercise.choices == [] for i in listed)
    assert all(reason.strip() for reason in listed.values())
