"""The dictionary rows behind the plural present forms and the suffix nouns: every such source in the balanced bank is listed, with its fields."""
from importlib.resources import files

from delearn.api.models import BankBundle
from delearn.app_setup import grammar_extra


def balanced():
    return BankBundle.model_validate_json(files('delearn').joinpath('data/balanced-bank.json').read_text(encoding='utf-8'))


def sources(entry):
    return [s for c in entry.material.cells for s in c.sources] + list(entry.item.answer_key.tested_constraints[0].evidence_sources)


def test_every_plural_form_and_suffix_noun_source_of_the_balanced_bank_is_a_row_of_the_file():
    found = {s.record_id: s for e in balanced().entries for s in sources(e) if grammar_extra.is_extra(s)}
    assert found, 'the balanced bank is expected to hold plural present forms'
    assert [rid for rid, s in found.items() if not grammar_extra.covered(s)] == []


def test_every_row_of_the_file_is_used_by_the_balanced_bank():
    used = {s.record_id for e in balanced().entries for s in sources(e) if grammar_extra.is_extra(s)}
    assert set(grammar_extra.rows()) == used


def test_a_source_that_differs_from_its_row_is_not_covered():
    source = next(s for e in balanced().entries for s in sources(e) if grammar_extra.is_extra(s))
    assert grammar_extra.covered(source)
    assert not grammar_extra.covered(source.model_copy(update={'attribution': 'someone else'}))
    assert not grammar_extra.covered(source.model_copy(update={'license_id': 'other'}))
    assert not grammar_extra.covered(source.model_copy(update={'record_id': 'Flexion:unknown:wir unknown'}))
