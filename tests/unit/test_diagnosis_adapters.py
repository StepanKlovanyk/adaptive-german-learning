"""Read-only raw-resource adapter and portable development panel checks."""
import gzip
import json

import pytest

from delearn.diagnosis.evaluation import (DevelopmentCase, DevelopmentPanel, audit_panel, evaluate_panel)
from delearn.diagnosis.resources import SlotLicense
from delearn.diagnosis.sqlite_lexicon import load_lexicon
from delearn.linguistics.paradigms import _extract
from delearn.repro import digest, sha256
from tests.diagnosis_cases import SOURCE, all_tasks


def panel_fixture():
    cases = []
    for skill, rows in all_tasks().items():
        for i, (key, lexicon, good, bad) in enumerate(rows):
            c = key.tested_constraints[0]
            for kind, surface, outcome, labels in [('positive', good, 'correct', []), ('negative', bad, 'incorrect', [skill])]:
                cases.append(DevelopmentCase(case_id=f'{skill}-{i}-{kind}', key=key, learner_surface=surface,
                                             cells=lexicon.cells(c.lookup_lemma_ids), licenses=[lexicon.license(c)],
                                             enumeration=lexicon._enumeration, expected_outcome=outcome, expected_skills=labels))
        key, lexicon, *_ = rows[0]
        c = key.tested_constraints[0]
        for i, surface in enumerate(('???', 'xyz', 'unbekannteswort', '', '12345')):
            cases.append(DevelopmentCase(case_id=f'{skill}-{i}-unknown', key=key, learner_surface=surface,
                                         cells=lexicon.cells(c.lookup_lemma_ids), licenses=[lexicon.license(c)], enumeration=lexicon._enumeration,
                                         expected_outcome='unknown', expected_skills=[]))
    return DevelopmentPanel(dataset_id='handcrafted-v1', split='development', cases=cases)


def test_panel_roundtrip_evaluation_and_audit():
    panel = panel_fixture()
    panel = DevelopmentPanel.model_validate_json(panel.model_dump_json())
    result = evaluate_panel(panel)
    assert result['total'] == result['matched'] == 203
    assert all(c == {'correct_controls': 12, 'incorrect_controls': 12, 'abstention_controls': 5, 'matched': 29, 'total': 29}
               for c in result['by_skill'].values())
    audit = audit_panel(panel)
    assert audit['keys'] == audit['multiple_choice_keys'] == 84 and audit['typing_keys'] == 0
    assert audit['certificates'] >= 84
    # Failure remains in the attempted denominator, not a dropped row.
    changed = panel.cases[0].model_copy(update={'expected_outcome': 'unknown'})
    failed = panel.model_copy(update={'cases': [changed]})
    assert evaluate_panel(failed)['matched'] == 0 and evaluate_panel(failed)['total'] == 1


def test_panel_rejects_test_split_and_duplicate_ids():
    panel = panel_fixture()
    with pytest.raises(ValueError):
        DevelopmentPanel.model_validate({**panel.model_dump(), 'split': 'test'})
    with pytest.raises(ValueError, match='Duplicate'):
        DevelopmentPanel(dataset_id='fixture', split='development', cases=[panel.cases[0], panel.cases[0]])
    with pytest.raises(ValueError, match='Empty'):
        DevelopmentPanel(dataset_id='fixture', split='development', cases=[])


def test_sqlite_adapter_is_read_only_source_linked_and_partial(tmp_path):
    raw = tmp_path / 'authored.jsonl.gz'
    records = [
        {'lang_code': 'de', 'word': 'fahren', 'pos': 'verb', 'forms': [
            {'form': 'fuhr', 'tags': ['past', 'indicative', 'first-person', 'singular']},
            {'form': 'gefahren', 'tags': ['participle-2']},
            {'form': 'fahren', 'tags': ['infinitive']},
            {'form': 'fahre', 'tags': ['present', 'subjunctive', 'first-person', 'singular', 'plural']}]},
        {'lang_code': 'de', 'word': 'sein', 'pos': 'verb', 'forms': [
            {'form': 'bin', 'tags': ['present', 'indicative', 'first-person', 'singular']}]},
    ]
    with gzip.open(raw, 'wt', encoding='utf-8') as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    db = tmp_path / 'paradigms.sqlite'
    resource = {'upstream_release': 'authored-v1', 'sha256s': [sha256(raw)], 'license_id': 'project-authored',
                'provenance': {'metadata': {'entry_url_template': 'https://example.invalid/{word}'}}}
    _extract(raw, db, resource)
    before = sha256(db)
    lexicon = load_lexicon(db, ['de:VERB:fahren', 'de:AUX:sein'], digest(resource), licenses=[])
    assert sha256(db) == before
    lookup = lexicon.lookup('fuhr', ['de:VERB:fahren'], 'preterite')
    assert lookup.enumeration_status == 'partial'
    assert lookup.cells[0].morph.tense == 'Past' and lookup.cells[0].morph.person == 1
    assert lookup.cells[0].morph.verb_form == 'Fin'
    assert lookup.cells[0].sources[0].record_id == '1:0'
    assert lexicon.lookup('gefahren', ['de:VERB:fahren'], 'perfect').cells[0].morph.verb_form == 'Part'
    assert lexicon.lookup('fahren', ['de:VERB:fahren'], 'present').cells[0].morph.verb_form == 'Inf'
    ambiguous = lexicon.lookup('fahre', ['de:VERB:fahren'], 'present').cells[0].morph
    assert ambiguous.number is None and ambiguous.mood == 'Sub'
    assert lexicon.lookup('bin', ['de:AUX:sein'], 'perfect').cells[0].morph.auxiliary == 'sein'
    with pytest.raises(ValueError, match='missing'):
        load_lexicon(tmp_path / 'missing.sqlite', [], digest(resource), licenses=[])
    with pytest.raises(ValueError, match='Unsupported'):
        load_lexicon(db, ['de:DET:definite'], digest(resource), licenses=[])
