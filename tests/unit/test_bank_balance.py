"""The balance report: it never fails on an old bank, fails on a seeded violation, and gates the balanced bank files."""
from importlib.resources import files

import pytest

from delearn.api.models import BankBundle
from delearn.trust.standing import packaged_llm_authors
from delearn.app_setup.bank_balance import QuotaViolation, evaluate, gate, load_quotas, main, measure, render, report


def packaged(name):
    return BankBundle.model_validate_json(files('delearn').joinpath('data/' + name).read_text(encoding='utf-8'))


def balanced_entries():
    names = ('balanced-bank.json', 'translation-bank.json', 'lexical-bank.json', 'lexical-extra-bank.json')
    return [e for name in names for e in packaged(name).entries]


def old_entries():
    return [e for name in ('dtz-bank.json', 'work-bank.json', 'translation-bank.json', 'lexical-bank.json') for e in packaged(name).entries]


def test_the_report_runs_on_the_old_banks_and_names_what_breaks():
    metrics, results = report(old_entries())
    failed = {r.metric for r in results if not r.ok}
    assert metrics['grammar_entries'] == 409
    assert 'surface_max.passive_aux' in failed and 'prep.distinct' in failed
    assert 'rules hold' in render(metrics, results)


def test_the_command_reports_without_failing_unless_asked(tmp_path, capsys):
    path = tmp_path / 'old.json'
    path.write_text(packaged('work-bank.json').model_dump_json(), encoding='utf-8')
    assert main(['--bank', str(path)]) == 0
    assert 'FAIL' in capsys.readouterr().out
    assert main(['--bank', str(path), '--check']) == 1


def test_a_seeded_violation_fails_the_gate():
    passive = [e for e in old_entries() if e.item.target_skill == 'passive_aux']
    wird = [e for e in passive if e.item.answer_key.canonical_answer == 'wird']
    other = [e for e in passive if e.item.answer_key.canonical_answer != 'wird']
    seeded = wird[:9] + other[:1]
    metrics = measure(seeded, load_quotas())
    assert metrics['surface_max.passive_aux'] == pytest.approx(.9)
    with pytest.raises(QuotaViolation) as caught:
        gate(seeded)
    assert 'surface_max.passive_aux' in {f.metric for f in caught.value.failures}


def test_a_metric_that_cannot_be_computed_fails_a_minimum_and_not_a_maximum():
    quotas = {'rules': [{'metric': 'a', 'min': 1}, {'metric': 'b', 'max': 1}]}
    assert [r.ok for r in evaluate({'a': None, 'b': None}, quotas)] == [False, True]


def test_the_balanced_bank_passes_the_gate():
    results = gate(balanced_entries(), models=packaged_llm_authors())
    assert results and all(r.ok for r in results if r.mode == 'gate')
    assert {r.metric for r in results if r.mode == 'known_gap'} == {'person.praesens_form.2pl', 'author.model_max', 'cell:de:OTHER:durch|rule.prep.acc.v1',
                                                                      'cell:de:OTHER:ohne|rule.prep.acc.v1', 'cell:de:OTHER:praesens.regular|rule.praes.p2.plur.v1'}
