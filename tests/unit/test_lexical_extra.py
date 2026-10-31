"""The extra lexical bank: stem-changing Präsens items and the gender items of the nouns outside the inventory."""
from importlib.resources import files

from delearn.api.models import BankBundle
from delearn.lexical.build import build_bundle, validate_bundle
from delearn.lexical.leak import gender_by_suffix
from delearn.translation.build import load_inventory


def packaged(name):
    return BankBundle.model_validate_json(files('delearn').joinpath(f'data/{name}.json').read_text(encoding='utf-8'))


def test_the_packaged_extra_bank_is_a_fresh_build_and_valid():
    fresh, _ = build_bundle(profile='extra')
    packaged_bank = files('delearn').joinpath('data/lexical-extra-bank.json').read_text(encoding='utf-8')
    assert packaged_bank == fresh.model_dump_json(indent=2) + '\n'
    validate_bundle(BankBundle.model_validate_json(packaged_bank))


def test_the_base_bank_holds_no_extra_shape():
    base = packaged('lexical-bank')
    extra = packaged('lexical-extra-bank')
    assert {e.item.target_skill for e in extra.entries} == {'lex_praes', 'lex_gender'}
    assert not {e.item.item_id for e in base.entries} & {e.item.item_id for e in extra.entries}
    assert not any(e.item.target_skill == 'lex_praes' for e in base.entries)


def test_the_extra_nouns_are_feminine_dictionary_facts_the_suffix_table_does_not_settle():
    inventory = {row.lemma for row in load_inventory().lemmas}
    nouns = [e for e in packaged('lexical-extra-bank').entries if e.item.target_skill == 'lex_gender']
    assert len(nouns) == 5
    for entry in nouns:
        lemma = entry.item.answer_key.target_units[0].lemma
        assert lemma not in inventory and gender_by_suffix(lemma) is None
        assert entry.item.answer_key.canonical_answer == 'die'
        assert entry.item.source_kind == 'lexical_inventory' and entry.item.judge_model_identity is None
        assert entry.item.sources[0].dataset == 'lexical-extra-nouns' and entry.item.sources[0].uri.startswith('https://de.wiktionary.org/wiki/')
