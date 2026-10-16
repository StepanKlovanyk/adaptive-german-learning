"""Regression boundaries with authored, non-corpus strings."""
from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import pytest
from delearn.evaluation_data import common, merlin, synthetic
from delearn.evaluation_data.records import Certificate, Label, ModelInput, Seal
from test_evaluation_data import sources

pytestmark = pytest.mark.research


def record(text):
    return {'id': 'authored', 'text': text, 'raw': text, 'author': 'author'}


def test_inserted_th1_words_do_not_glue():
    nodes = [{'id': 'insertion', 'left': 2, 'right': 3, 'ann': {'TH1': 'new'}}, {'id': 'word', 'left': 3, 'right': 7, 'ann': {'TH1': 'word'}}]
    sentence, offsets = merlin.reconstruct('A  word.', 0, 8, nodes)
    assert sentence == 'A new word.'
    assert offsets[(3, 7)] == (6, 10)


def test_official_text_th1_not_th2(tmp_path):
    path = tmp_path / 'text.zip'
    with ZipFile(path, 'w') as z:
        z.writestr('merlin-text-v1.2/meta_ltext_THs/german/authored.txt', 'Learner text:\nWrong\n----------------\nTarget hypothesis 1:\nCorrect grammar .\n----------------\nTarget hypothesis 2:\nStylistic rewrite .')
    assert merlin.load_official_th1(path) == {'authored': 'Correct grammar .'}


def test_no_imperative_from_present_surface(sources):
    _, lex, _ = sources
    nouns, verbs, _ = synthetic.load_lexicon(lex)
    event = {'ann': {'EA_category': 'G_Agr'}}
    assert merlin.map_edit(event, 'schriebst', 'schreibe', 'Bitte schreibe einen Text.', verbs, nouns, 6) is None
    mapped = merlin.map_edit(event, 'schriebst', 'schreibe', 'Ich schreibe einen Text.', verbs, nouns, 4)
    assert mapped[0] == 'verb_form'
    assert mapped[2].person == 1
    assert mapped[2].number == 'Sing'


def test_ersatzinfinitive_not_passive(sources):
    _, lex, _ = sources
    nouns, verbs, _ = synthetic.load_lexicon(lex)
    fake = dict(verbs['öffnen']['cells'][0], surface='öffnen', tags=['participle-2', 'perfect'])
    verbs['öffnen']['cells'].append(fake)
    proposals = synthetic.propose(record('Die Tür wird er öffnen.'), nouns, verbs)
    assert not any(p['skill'] == 'passive_aux' for p in proposals)


def test_foreign_verb_surface_not_malformed_gold(sources):
    _, lex, _ = sources
    nouns, verbs, _ = synthetic.load_lexicon(lex)
    verbs['schreiben']['global_surfaces'].add('geschriebt')
    rejected = []
    proposals = synthetic.propose(record('Ich habe einen Text geschrieben.'), nouns, verbs, rejected)
    assert not any(p['skill'] == 'partizip_ii' for p in proposals)
    assert any(x['reason'] == 'participle_corruption_collides_with_listed_verb_surface' for x in rejected)


def test_no_subjunctive_ich_form_chosen_for_third_person(sources):
    _, lex, _ = sources
    nouns, verbs, _ = synthetic.load_lexicon(lex)
    p = next(p for p in synthetic.propose(record('Er schreibt einen Text.'), nouns, verbs) if p['skill'] == 'praesens_form')
    assert p['bad'] == 'schreibst'  # not the mood-ambiguous form "schreibe"


def test_e3_axis_label_mismatch_rejected(sources, tmp_path):
    corpus, lex, _ = sources
    out = tmp_path / 'out'
    synthetic.build(corpus, lex, out)
    axis = list(common.rows(out / 'gold' / 'e3_axes.jsonl'))
    assert axis
    axis[0]['task_validity'] = 'unknown' if axis[0]['task_validity'] != 'unknown' else 'valid'
    common.jsonl(out / 'gold' / 'e3_axes.jsonl', axis)
    with pytest.raises(ValueError, match='E3 axes changed'):
        common.validate_dataset(out)


def test_checked_in_strict_schemas_are_current():
    root = Path(__file__).resolve().parents[2]
    for record_type in (Certificate, Label, ModelInput, Seal):
        import json
        saved = json.loads((root / 'schemas' / 'evaluation-data' / (record_type.__name__ + '.schema.json')).read_text(encoding='utf-8'))
        assert saved == record_type.model_json_schema()


def test_genitive_not_inferred_as_dative(sources):
    _, lex, _ = sources
    nouns, verbs, _ = synthetic.load_lexicon(lex)
    event = {'ann': {'EA_category': 'G_Morphol_Wrong', 'G_Morphol_Wrong_type': 'case'}}
    assert merlin.map_edit(event, 'des', 'der', 'Teile der Tür.', verbs, nouns, 6) is None


def test_target_cell_must_support_inferred_subject(sources):
    _, lex, _ = sources
    nouns, verbs, _ = synthetic.load_lexicon(lex)
    event = {'ann': {'EA_category': 'G_Agr'}}
    assert merlin.map_edit(event, 'schreiben', 'schreibt', 'Meine Frau schreibt und ich auch.', verbs, nouns, 11) is None


def test_agreement_annotation_can_license_article_group(sources):
    _, lex, _ = sources
    nouns, verbs, _ = synthetic.load_lexicon(lex)
    event = {'ann': {'EA_category': 'G_Agr'}}
    mapped = merlin.map_edit(event, 'Das', 'Der', 'Der Bus ist sauber.', verbs, nouns, 0)
    assert mapped[0] == 'article_case' and mapped[3] == 'Bus'
    assert merlin.map_edit(event, 'dem', 'der', 'Teile der Tür.', verbs, nouns, 6) is None


def test_merlin_uses_full_verb_catalog_not_synthetic_whitelist(tmp_path):
    import gzip
    import json
    lex = tmp_path / 'lex.jsonl.gz'
    entry = {'lang_code': 'de', 'word': 'testen', 'pos': 'verb', 'forms': [{'form': 'teste', 'tags': ['present'], 'pronouns': ['ich']}]}
    with gzip.open(lex, 'wt', encoding='utf-8') as f:
        f.write(json.dumps(entry) + '\n')
    assert 'testen' not in synthetic.load_lexicon(lex)[1]
    nouns, verbs, _ = synthetic.load_lexicon(lex, all_verbs=True)
    index = merlin.target_index(verbs)
    mapped = merlin.map_edit({'ann': {'EA_category': 'G_Agr'}}, 'testest', 'teste', 'Ich teste.', verbs, nouns, 4, index)
    assert mapped[0] == 'verb_form' and mapped[3] == 'testen'
    assert index[0]['teste'][0][1]['ref'] == 'kaikki:1:0'


def test_merlin_index_ignores_ersatzinfinitive(sources):
    _, lex, _ = sources
    _, verbs, _ = synthetic.load_lexicon(lex)
    verbs['öffnen']['cells'].extend([{'surface': 'öffnen', 'tags': ['participle-2']}, {'surface': 'worden', 'tags': ['participle-2']}])
    _, participles = merlin.target_index(verbs)
    assert not participles.get('öffnen') and not participles.get('worden')
    assert participles['geöffnet'] == {'öffnen'}


def test_every_certified_proposal_has_a_retention_or_exclusion(sources, tmp_path, monkeypatch):
    import bz2
    corpus, lex, _ = sources
    with bz2.open(corpus, 'at', encoding='utf-8') as f:
        f.write('999\tdeu\tDer Bus wird geöffnet.\tauthor\t\\N\t\\N\n')
    original_order = synthetic.order
    def fixed(namespace, value, **kwargs):
        if namespace == 'lemma_holdout':
            return '00000000' if value == 'Bus' else '00000001'
        return original_order(namespace, value, **kwargs)
    monkeypatch.setattr(synthetic, 'order', fixed)
    out = tmp_path / 'out'
    report = synthetic.build(corpus, lex, out)
    exclusions = list(common.rows(out / 'exclusions.jsonl'))
    assert any(x['reason'] == 'nonheldout_target_in_reserved_stress_cluster' and x['skill'] == 'passive_aux' for x in exclusions)
    primary = [x for x in common.validate_dataset(out) if x.variant == 'corrupted']
    assert len(primary) + sum('proposal_id' in x for x in exclusions) == report['source_counts']['certified_proposals']


def test_heldout_lemmas_and_reservations(sources, tmp_path):
    import json
    corpus, lex, _ = sources
    out = tmp_path / 'out'
    synthetic.build(corpus, lex, out)
    labels = common.validate_dataset(out)
    heldout = set(json.loads((out / 'holdout.json').read_text(encoding='utf-8'))['heldout_lemmas'])
    assert not any(x.lemma_id.split(':')[-1] in heldout for x in labels if x.split != 'lemma_template_stress')
    reserved = {x['source_record_id'] for x in common.rows(out / 'corpus_reservation.jsonl')}
    assert {x.source_record_id for x in labels} <= reserved
