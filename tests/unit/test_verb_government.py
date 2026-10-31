"""Verb government in preposition cells: sentences whose verb fixes the case are refused, clean spatial rows are not."""
from importlib.resources import files

import pytest

from delearn.api.models import BankBundle
from delearn.app_setup.bank_balance import government_violations
from delearn.generation.checks import FIXED_GOVERNMENT, GovernmentCheck, verb_government

# (cell, sentence, gap article): sentences in which the verb, not the spatial rule, decides the case.
GOVERNED = [
    ('de:OTHER:auf|rule.prep.acc.v1', 'Ein Brief mit dem Fahrplan kommt, und ich warte auf den Brief.', 'den'),
    ('de:OTHER:an|rule.prep.acc.v1', 'Der Antrag liegt im Jobcenter, und meine Freundin erinnert mich an den Brief vom Amt.', 'den'),
    ('de:OTHER:an|rule.prep.acc.v1', 'Vor der Prüfung denke ich oft an das Studium und an meine Ziele.', 'das'),
    ('de:OTHER:an|rule.prep.acc.v1', 'Im Unterricht denken wir oft an die Ausbildung in Deutschland.', 'die'),
    ('de:OTHER:an|rule.prep.acc.v1', 'Am Ständer neben meinem Fahrrad schreibe ich schnell eine Nachricht an den Chef.', 'den'),
    ('de:OTHER:an|rule.prep.acc.v1', 'Meine Kollegin denkt vor der Besprechung im Hotel an die Kleidung.', 'die'),
    ('de:OTHER:auf|rule.prep.acc.v1', 'Am Infostand bewirbt sich eine Frau mit ihrem Lebenslauf auf den Arbeitsplatz.', 'den'),
    ('de:OTHER:auf|rule.prep.acc.v1', 'Im Formular bezieht sich diese Frage auf die Firma, bei der ich arbeite.', 'die'),
    ('de:OTHER:an|rule.prep.acc.v1', 'Im Onlineshop fragt der Kunde nach der Ware und erinnert sich an den Drucker.', 'den'),
    ('de:OTHER:an|rule.prep.acc.v1', 'Vor der Klassenfahrt denke ich an die Kleidung für mein Kind.', 'die'),
]

# Spatial sentences with the same prepositions, none governed by its verb.
SPATIAL = [
    ('de:OTHER:auf|rule.prep.acc.v1', 'Die Mitarbeiterin legt die Abrechnung auf den Tisch.', 'den'),
    ('de:OTHER:an|rule.prep.dat.v1', 'Der Mann steht am Morgen an der Haltestelle und liest eine Zeitung.', 'der'),
    ('de:OTHER:in|rule.prep.acc.v1', 'Wir gehen am Samstag in die Stadt und kaufen Brot.', 'die'),
]


@pytest.fixture(scope='module')
def check():
    return GovernmentCheck()


def span(sentence, cell, gap):
    preposition = cell.split(':')[2].split('|')[0]
    start = sentence.index(f'{preposition} {gap} ') + len(preposition) + 1
    return start, start + len(gap)


@pytest.mark.parametrize('cell,sentence,gap', GOVERNED)
def test_a_sentence_whose_verb_governs_the_preposition_is_refused(check, cell, sentence, gap):
    result = check.evaluate_sentence(cell, sentence, *span(sentence, cell, gap))
    assert result.result == 'fail' and result.reason_codes == [FIXED_GOVERNMENT]
    assert result.evidence['pairs'][0]['source_url'].startswith('https://de.wiktionary.org/wiki/')


@pytest.mark.parametrize('cell,sentence,gap', SPATIAL)
def test_a_spatial_sentence_passes(check, cell, sentence, gap):
    result = check.evaluate_sentence(cell, sentence, *span(sentence, cell, gap))
    assert result.result == 'pass' and result.reason_codes == []


def test_a_cell_that_is_not_a_preposition_cell_is_not_checked(check):
    result = check.evaluate_sentence('de:OTHER:suffix.die|rule.gender.suffix.v1', 'Ich warte auf die Lieferung.', 15, 18)
    assert result.result == 'pass' and result.evidence == {'applicable': False}


def test_no_preposition_row_of_the_packaged_balanced_bank_is_refused():
    bank = BankBundle.model_validate_json(files('delearn').joinpath('data/balanced-bank.json').read_text(encoding='utf-8'))
    rows = [e for e in bank.entries if e.item.answer_key.target_units[0].unit_id.startswith('de:OTHER:') and '.prep.' in e.item.answer_key.target_units[0].unit_id]
    assert len(rows) > 100
    assert government_violations(rows) == []


def test_the_pair_file_cites_one_wiktionary_entry_per_pair():
    cells, pairs, digest, forms = verb_government()
    assert 40 <= len(pairs) <= 80 and {'an', 'auf'} <= cells
    assert all(p['source_url'] == 'https://de.wiktionary.org/wiki/' + p['verb'] and p['evidence'] for p in pairs.values())
    assert {'warten', 'denken', 'erinnern', 'schreiben', 'bewerben', 'beziehen'} <= {v for v, _ in pairs}
    assert 'bewirbt' in forms and 'bewerben' in forms['bewirbt']
    raw = files('delearn').joinpath('data/verb-government.json').read_text(encoding='utf-8')
    assert 'CC BY-SA' in raw
