"""The re-key of the packaged grammar banks onto balanced units: round trip, no silent loss, untouched old files."""
import hashlib
from importlib.resources import files

import pytest

from delearn.api.models import BankBundle
from delearn.app_setup.bank_rekey import METHOD, Context, Exclusion, rekey_bundle, rekey_entry, unrekey_entry
from delearn.domain.contracts import UnitRef, is_rule_cell


def packaged(name):
    return BankBundle.model_validate_json(files('delearn').joinpath('data/' + name).read_text(encoding='utf-8'))


@pytest.fixture(scope='module')
def old():
    return BankBundle(entries=[*packaged('dtz-bank.json').entries, *packaged('work-bank.json').entries])


@pytest.fixture(scope='module')
def context():
    return Context.packaged()


@pytest.fixture(scope='module')
def result(old, context):
    return rekey_bundle(old, context)


def test_round_trip_keeps_the_content_and_changes_only_the_unit_and_its_stamps(old, context, result):
    new, records, excluded = result
    by_id = {e.item.item_id: e for e in old.entries}
    for entry, record in zip(new.entries, records):
        before = by_id[record.item_id]
        a, b = before.item.answer_key, entry.item.answer_key
        assert (a.canonical_sentence, a.canonical_answer, a.accepted_answers, a.gap_span, a.exercise_id) == \
               (b.canonical_sentence, b.canonical_answer, b.accepted_answers, b.gap_span, b.exercise_id)
        assert [(d.choice_id, d.surface, d.rule_id, d.violated_skills) for d in a.distractors] == \
               [(d.choice_id, d.surface, d.rule_id, d.violated_skills) for d in b.distractors]
        assert before.exercise.model_dump(exclude={'revision'}) == entry.exercise.model_dump(exclude={'revision'})
        assert before.exercise.attribution == entry.exercise.attribution
        assert before.item.sources == entry.item.sources and before.item.topics == entry.item.topics
        assert before.item.target_skill == entry.item.target_skill
        assert entry.item.revision == before.item.revision + 1
        assert a.target_units != b.target_units and b.target_units[0].unit_id == record.new_unit_id
        assert all(METHOD in s.reason_codes for s in entry.item.validation)
        assert [s.result for s in entry.item.validation] == [s.result for s in before.item.validation]


def test_the_inverse_mapping_returns_the_old_entry_exactly(old, context, result):
    new, records, _ = result
    by_id = {e.item.item_id: e for e in old.entries}
    for entry, record in zip(new.entries, records):
        assert unrekey_entry(entry, record).model_dump() == by_id[record.item_id].model_dump()


def test_no_entry_is_lost_silently(old, result):
    new, records, excluded = result
    assert len(old.entries) == len(new.entries) + len(excluded)
    assert len(old.entries) == 409
    assert {e.item.item_id for e in old.entries} == {r.item_id for r in records} | {x.item_id for x in excluded}
    assert all(x.reason for x in excluded)
    assert {x.reason for x in excluded} == {'stem_change_verb_outside_the_lexical_inventory', 'lemma_outside_the_lexical_inventory'}


def test_the_mapping_is_a_function_of_the_item(old, context):
    first = [rekey_entry(e, context) for e in old.entries]
    second = [rekey_entry(e, context) for e in old.entries]
    assert [(r[0].model_dump(), r[1]) if not isinstance(r, Exclusion) else r for r in first] == \
           [(r[0].model_dump(), r[1]) if not isinstance(r, Exclusion) else r for r in second]


def test_grammar_facts_that_belong_to_a_word_join_its_lexical_unit_and_rule_facts_join_a_cell(result, context):
    new, records, _ = result
    for entry, record in zip(new.entries, records):
        unit = entry.item.answer_key.target_units[0]
        UnitRef.model_validate(unit.model_dump())
        if record.skill in ('partizip_ii', 'perfekt_aux', 'praeteritum_strong'):
            assert unit.unit_id in context.units
        if record.skill in ('passive_aux', 'prep_case'):
            assert is_rule_cell(unit)
        if record.skill == 'noun_gender':
            assert unit.unit_id in context.units or is_rule_cell(unit)
    passive = {r.new_unit_id for r in records if r.skill == 'passive_aux'}
    assert len(passive) == 4 and all(u.startswith('de:AUX:werden|rule.passive.') for u in passive)
    preps = {r.new_unit_id.split('|')[0] for r in records if r.skill == 'prep_case'}
    assert preps <= {'de:OTHER:' + p for p in ('mit', 'bei', 'nach', 'von', 'zu', 'aus', 'für', 'durch', 'ohne', 'um', 'in', 'an', 'auf')}


# sha256 of the packaged data files, line endings normalised; the old files must stay byte-identical.
PINNED = {
    'dtz-bank.json': '967d44c2ab1ed2e12789847fdef9d1a35f86cea78d6b60931d72ea0c0b6529c6',
    'work-bank.json': '3734e1dc5f87833eb958f53e37364c22737e0381e37731b61cbb49a757207e13',
    'translation-bank.json': '0fb76730c1d401acaab08f00b5b7ce284f009c7c7638a06655936108ee930243',
    'lexical-bank.json': 'fdb5386e89be9d3f52135c2a700fd57cda9e07e1f680ee6b1140df9d5db41b5d',
    'lexical-inventory.json': 'c3dd8a502d36b2fa3c674c35de26d27c73de306af736b80c39f4c8d53f623010',
    'lexical-facts.json': '5cf7744fa43c8e0726432528e0dd419a0e651ecdd9ee83e0f67c600ae69bb507',
    'lexical-judgements.json': 'df1c03ec8b035ad82e12ebfbae02a211277defe44dd5251719e2b1501e9dfa4f',
    'lexical-frames.json': 'd128a7f43c403d3f9252d8514bdcbee25db9541d743685fb2135ee63d71d1181',
    'lexical-curation.json': '2a60a660c1cd224453885a4d82dec9b32288d37b6b555cfe67fd849e04319b04',
    'translation-curation.json': 'dcdb2188412506f1936ca8449a393f9216342f563e27bed48a9d3e13f36bbef4',
    'dtz-bank.provenance.json': 'cb9c0694f7cef9e844c7b8488ac3291cb617b1fd48c9a56fa980047f1210b53b',
    'work-bank.provenance.json': '547c46ad375a87513876e33a414fdf6df28afa11659a2a95a620d4133959db94',
}
OLD_FILES = set(PINNED)


@pytest.mark.parametrize('name', sorted(OLD_FILES))
def test_the_old_packaged_files_are_byte_identical(name):
    text = files('delearn').joinpath('data/' + name).read_bytes().replace(b'\r\n', b'\n')
    assert hashlib.sha256(text).hexdigest() == PINNED[name]


def _present(old, person, number):
    for e in old.entries:
        morph = e.item.answer_key.tested_constraints[0].expected_morph
        if e.item.target_skill == 'praesens_form' and (morph.person, morph.number) == (person, number):
            return e
    raise LookupError((person, number))


def test_a_present_item_joins_the_lexical_fact_only_when_it_asks_that_fact(old):
    from delearn.app_setup.bank_rekey import lexical_unit, target_unit
    entry = _present(old, 3, 'Sing')
    host = entry.item.answer_key.tested_constraints[0].target_lemma_id.split(':', 2)[2]
    stem = lexical_unit('VERB', host, 'praes.v1')
    same = Context({stem.unit_id}, {stem.unit_id: frozenset({entry.item.answer_key.canonical_answer})})
    other = Context({stem.unit_id}, {stem.unit_id: frozenset({'a different er-form'})})
    assert target_unit(entry, same).unit_id == stem.unit_id
    moved = target_unit(entry, other)
    assert isinstance(moved, str) or moved.form_id == 'rule.praes.p3.sing.v1'


def test_a_first_person_item_of_a_lexical_verb_trains_the_regular_cell_not_the_third_person_fact():
    from delearn.app_setup.bank_rekey import lexical_unit, target_unit
    entry = _present(packaged('balanced-bank.json'), 1, 'Sing')
    host = entry.item.answer_key.tested_constraints[0].target_lemma_id.split(':', 2)[2]
    stem = lexical_unit('VERB', host, 'praes.v1')
    context = Context({stem.unit_id}, {stem.unit_id: frozenset({'er-form'})})
    assert target_unit(entry, context).form_id == 'rule.praes.p1.sing.v1'


def test_every_balanced_present_item_on_a_lexical_unit_asks_that_units_answer(context):
    balanced = packaged('balanced-bank.json')
    joined = [e for e in balanced.entries if e.item.target_skill == 'praesens_form' and e.item.answer_key.target_units[0].form_id == 'praes.v1']
    assert joined
    for e in joined:
        key = e.item.answer_key
        assert key.tested_constraints[0].expected_morph.person == 3 and context.asks(key.target_units[0], key.canonical_answer), key.canonical_answer
