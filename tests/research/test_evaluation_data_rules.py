"""Authored linguistic boundary fixtures, not measured corpus judgments."""
import gzip
import json

import pytest

from delearn.evaluation_data import common, merlin, synthetic
from delearn.evaluation_data.policy import repair_clusters, review_quarantine
from test_evaluation_data import sources
from test_evaluation_data_boundaries import record

pytestmark = pytest.mark.research


def append_entries(path, entries):
    with gzip.open(path, 'at', encoding='utf-8') as stream:
        for entry in entries:
            stream.write(json.dumps({'lang_code': 'de', **entry}, ensure_ascii=False) + '\n')


def proposed(text, lex):
    nouns, verbs, _ = synthetic.load_lexicon(lex)
    excluded = []
    return synthetic.propose(record(text), nouns, verbs, excluded), excluded


def test_passive_agreement_not_state_substitution(sources):
    _, lex, _ = sources
    ps, _ = proposed('Die Tür wird geöffnet.', lex)
    p = next(p for p in ps if p['skill'] == 'passive_aux')
    assert p['bad'] == 'werden' and p['grammar'] == 'invalid'
    synthetic.certify(p)
    with pytest.raises(ValueError, match='passive'):
        synthetic.certify({**p, 'bad': 'ist'})


def test_alias_and_all_paradigms_prevent_false_number_certificate(sources):
    _, lex, _ = sources
    append_entries(lex, [
        {'word': 'Glauben', 'pos': 'noun', 'tags': ['masculine'], 'forms': [
            {'form': 'Glauben', 'tags': ['dative', 'singular'], 'article': 'dem'}]},
        {'word': 'Glaube', 'pos': 'noun', 'tags': ['masculine'], 'forms': [
            {'form': 'Glauben', 'tags': ['dative', 'plural'], 'article': 'den'}]},
    ])
    nouns, _, _ = synthetic.load_lexicon(lex)
    assert ('Glauben', 'Dat') not in nouns
    assert nouns.licenses('Glauben', 'den', 'Dat')[0]['lemma'] == 'Glaube'
    ps, _ = proposed('Ich fahre mit dem Glauben.', lex)
    assert not any(p['skill'] == 'prep_case' for p in ps)


def test_all_candidate_noun_readings_not_only_intended_lemma(sources):
    _, lex, _ = sources
    append_entries(lex, [{'word': 'Alias', 'pos': 'noun', 'tags': ['feminine'], 'forms': [
        {'form': 'Bus', 'tags': ['nominative', 'singular'], 'article': 'die'}]}])
    ps, rejected = proposed('Der Bus ist sauber.', lex)
    assert not any(p['skill'] == 'noun_gender' for p in ps)
    assert rejected[0]['reason'] == 'candidate_noun_phrase_has_licensed_alternative'


def test_mood_inventory_kept_separate_from_indicative_keys(sources):
    _, lex, _ = sources
    append_entries(lex, [{'word': 'schreiben', 'pos': 'verb', 'forms': [
        {'form': 'schreibe', 'tags': ['imperative'], 'pronouns': ['du']}]}])
    ps, rejected = proposed('Du schreibst den Brief.', lex)
    assert not any(p['skill'] == 'praesens_form' for p in ps)
    assert any(r['reason'] == 'candidate_has_alternative_mood_reading' for r in rejected)


def test_real_subject_span_not_presentational_es(sources):
    _, lex, _ = sources
    ps, _ = proposed('Es schreibt niemand den Brief.', lex)
    p = next(p for p in ps if p['skill'] == 'praesens_form')
    facts = dict(p['facts'])
    assert facts['subject'] == 'niemand'
    assert facts['subject_span'] == '12:19'
    assert facts['subject_function'] == 'agreement_controller'
    synthetic.certify(p)
    assert not any(p['skill'] == 'praesens_form' for p in proposed('Es schreibt der Autor.', lex)[0])


@pytest.mark.parametrize('text', ['Aus der Tür.', 'Durch den Bus - fahre ich.', 'Ich schrieb wir fahren weiter.'])
def test_reference_quality_exclusions(sources, text):
    assert proposed(text, sources[1])[0] == []


def test_perfect_requires_positive_anti_state_evidence(sources):
    _, lex, _ = sources
    ps, rejected = proposed('Ich habe geschrieben.', lex)
    assert not any(p['skill'] == 'perfekt_aux' for p in ps)
    assert any(r['reason'] == 'state_or_adjectival_reading_not_excluded' for r in rejected)
    p = next(p for p in proposed('Ich habe den Brief geschrieben.', lex)[0] if p['skill'] == 'perfekt_aux')
    assert p['grammar'] == 'invalid'


@pytest.mark.parametrize(('lemma', 'past', 'bad'), [('bringen', 'brachte', 'bringte'), ('denken', 'dachte', 'denkte'), ('wissen', 'wusste', 'wisste')])
def test_non_regular_preterite_scope(sources, lemma, past, bad):
    _, lex, _ = sources
    append_entries(lex, [{'word': lemma, 'pos': 'verb', 'forms': [
        {'form': past, 'tags': ['past'], 'pronouns': ['ich']}]}])
    p = next(p for p in proposed(f'Ich {past} den Brief.', lex)[0] if p['skill'] == 'praeteritum_strong')
    assert p['bad'] == bad
    assert dict(p['facts'])['skill_scope'] == 'non_regular_preterite'
    synthetic.certify(p)


def test_listed_subjunctive_collision_is_not_a_past_negative(sources):
    # Kennte is standard Konjunktiv II, not a secure grammar-negative spelling.
    _, lex, _ = sources
    append_entries(lex, [{'word': 'kennen', 'pos': 'verb', 'forms': [
        {'form': 'kannte', 'tags': ['past'], 'pronouns': ['ich']},
        {'form': 'kennte', 'tags': ['subjunctive-ii'], 'pronouns': ['ich']}]}])
    ps, excluded = proposed('Ich kannte den Brief.', lex)
    assert not any(p['skill'] == 'praeteritum_strong' for p in ps)
    assert any(r['reason'] == 'regularization_collides_with_listed_verb_surface' for r in excluded)


@pytest.mark.parametrize(('lemma', 'forms'), [('wenden', ['wandte', 'wendete']), ('senden', ['sandte', 'sendete'])])
def test_standard_past_variants_never_regularized_as_errors(sources, lemma, forms):
    _, lex, _ = sources
    append_entries(lex, [{'word': lemma, 'pos': 'verb', 'forms': [
        {'form': f, 'tags': ['past'], 'pronouns': ['ich']} for f in forms]}])
    for form in forms:
        assert not any(p['skill'] == 'praeteritum_strong' for p in proposed(f'Ich {form} den Brief.', lex)[0])
    _, verbs, _ = synthetic.load_lexicon(lex)
    assert set(forms) <= verbs[lemma]['surfaces']


def test_malformed_candidate_adjective_homography(sources):
    _, lex, _ = sources
    append_entries(lex, [{'word': 'geschriebt', 'pos': 'adj', 'forms': []}])
    ps, rejected = proposed('Ich habe den Brief geschrieben.', lex)
    assert not any(p['skill'] == 'partizip_ii' for p in ps)
    assert any(r['reason'] == 'candidate_adjective_homograph' for r in rejected)


def test_participle_requires_linked_auxiliary_and_not_copula(sources):
    _, lex, _ = sources
    nouns, verbs, _ = synthetic.load_lexicon(lex)
    event = {'ann': {'EA_category': 'G_Inflect_Inexist', 'G_Inflect_Inexist_type': 'verb'}}
    assert merlin.map_edit(event, 'geschriebt', 'geschrieben', 'geschrieben.', verbs, nouns, 0) is None
    assert merlin.map_edit(event, 'geschriebt', 'geschrieben', 'Die Leute sind geschrieben.', verbs, nouns, 15) is None
    assert merlin.map_edit(event, 'geschriebt', 'geschrieben', 'Ich habe geschrieben.', verbs, nouns, 9)[0] == 'verb_form'


def test_auxiliary_inflection_metadata_stays_verb_form(sources):
    _, lex, _ = sources
    append_entries(lex, [{'word': 'haben', 'pos': 'verb', 'forms': [
        {'form': 'habe', 'tags': ['present'], 'pronouns': ['ich']},
        {'form': 'hat', 'tags': ['present'], 'pronouns': ['er']},
        {'form': 'haben', 'tags': ['present'], 'pronouns': ['wir']}]}])
    nouns, verbs, _ = synthetic.load_lexicon(lex, all_verbs=True)
    event = {'ann': {'EA_category': 'G_Agr'}}
    for original in ('hat', 'haben'):
        mapped = merlin.map_edit(event, original, 'habe', 'Ich habe geschrieben.', verbs, nouns, 4)
        assert mapped[0] == 'verb_form'
        assert mapped[2].pos == 'AUX' and mapped[2].auxiliary == 'haben'
    assert merlin.map_edit(event, 'hat', 'habe', 'Ich habe den Brief.', verbs, nouns, 4)[2].pos == 'VERB'


def test_register_only_final_e_not_grammar_gold(sources):
    _, lex, _ = sources
    nouns, verbs, _ = synthetic.load_lexicon(lex)
    assert merlin.map_edit({'ann': {'EA_category': 'G_Agr'}}, 'schreib', 'schreibe', 'Ich schreibe.', verbs, nouns, 4) is None
    assert merlin.register_variant('schreib', 'schreibe', verbs, 'Ich schreibe.', 4)
    assert not merlin.register_variant('Ihr', 'Ihre', verbs, 'Ihre Firma.', 0)
    assert not merlin.register_variant('schreib', 'schreibe', verbs, 'Er schreibe.', 3)


def anchor(raw, source, target, name, start=0):
    left = raw.index(source, start)
    return {'id': name, 'left': left, 'right': left + len(source), 'ann': {'TH1': target}}


@pytest.mark.parametrize(('raw', 'changes'), [
    ('in kleiner polnischen Firma', [(' ', 'einer', 'article'), ('kleiner', 'kleinen', 'ending')]),
    ('die Firmen', [('', 'von', 'preposition'), ('die', 'den', 'article')]),
    ('zu meiner Karriere', [('zu', 'für', 'preposition'), ('meiner', 'meine', 'ending')]),
    ('gute Kontakt', [('gute', 'guten', 'ending'), ('Kontakt', 'Kontakte', 'number')]),
])
def test_dependent_changes_form_one_repair_unit(raw, changes):
    nodes = [anchor(raw, *change) for change in changes]
    # An adjective/number annotation makes the nominal category explicit.
    nodes.append({'id': 'source', 'left': nodes[-1]['left'], 'right': nodes[-1]['right'], 'ann': {'EA_category': 'G_Morphol_Wrong'}})
    units, by_anchor = repair_clusters(raw, nodes, set())
    assert len(units) == 1
    assert len(units[0]['anchor_ids']) == 2 and units[0]['dependency_edges']
    assert len({by_anchor[n['id']]['repair_unit_id'] for n in nodes if 'TH1' in n['ann']}) == 1


def test_auxiliary_participle_and_subject_dependencies():
    raw = 'Er ist geschriebt.'
    nodes = [anchor(raw, 'Er', 'Ich', 'subject'), anchor(raw, 'ist', 'habe', 'auxiliary'), anchor(raw, 'geschriebt', 'geschrieben', 'participle')]
    units, _ = repair_clusters(raw, nodes, {'habe'}, {'geschrieben'})
    assert len(units) == 1 and len(units[0]['anchor_ids']) == 3
    assert {e['reason'] for e in units[0]['dependency_edges']} == {'subject_finite_agreement', 'auxiliary_verbal_complement'}


def test_mapping_changes_when_another_subject_repair_supplies_the_license(sources):
    nouns, verbs, _ = synthetic.load_lexicon(sources[1])
    event = {'ann': {'EA_category': 'G_Agr'}}
    assert merlin.map_edit(event, 'schreibst', 'schreibe', 'Ich schreibe.', verbs, nouns, 4)
    assert merlin.map_edit(event, 'schreibst', 'schreibe', 'Er schreibe.', verbs, nouns, 3) is None


def test_review_quarantine_freezes_rejects_and_uncertain_not_accepts(tmp_path):
    review = tmp_path / 'review.jsonl'
    common.jsonl(review, [{'record_type': 'synthetic_pair', 'source_record_id': str(i), 'verdict': v} for i, v in enumerate(('accept', 'reject', 'uncertain'))])
    excluded, sha = review_quarantine(review, tmp_path, 'tatoeba')
    assert excluded == {'1', '2'} and sha == common.file_hash(review)
    assert len(list(common.rows(tmp_path / 'review_quarantine.jsonl'))) == 2


def test_full_merlin_ledger_nochange_unannotated_and_repeat(sources, tmp_path, monkeypatch):
    _, lex, _ = sources
    raw = 'Ich schreibst.'
    target = anchor(raw, 'schreibst', 'schreibe', 'target')
    nodes = [target, anchor(raw, 'Ich', 'Ich', 'subject'),
             {'id': 'sentence', 'left': 0, 'right': len(raw), 'ann': {'sentence': '1'}},
             {'id': 'diff', 'left': target['left'], 'right': target['right'], 'ann': {'TH1Diff': 'CHA'}},
             {'id': 'annotation', 'left': target['left'], 'right': target['right'], 'ann': {'EA_category': 'G_Agr'}},
             {'id': 'duplicate-layer', 'left': target['left'], 'right': target['right'], 'ann': {'EA_category': 'G_Agr'}},
             {'id': 'broad-punctuation', 'left': 0, 'right': len(raw), 'ann': {'EA_category': 'O_Punct'}}]
    dummy = tmp_path / 'archive.zip'
    dummy.write_bytes(b'input identity for mocked archive readers')
    monkeypatch.setattr(merlin, 'load_archive', lambda path: ({'authored': raw, 'unannotated': 'Wrong.'}, {'authored': nodes, 'unannotated': [anchor('Wrong.', 'Wrong', 'Right', 'unannotated-target')]}, {'release': '1.2'}))
    monkeypatch.setattr(merlin, 'load_metadata', lambda path: {doc: {'_author_id': doc} for doc in ('authored', 'unannotated')})
    monkeypatch.setattr(merlin, 'load_official_th1', lambda path: {'authored': 'Ich schreibe.', 'unannotated': 'Right.'})
    first, second = tmp_path / 'first', tmp_path / 'second'
    merlin.build(dummy, dummy, dummy, lex, first)
    merlin.build(dummy, dummy, dummy, lex, second)
    assert {p.relative_to(first): p.read_bytes() for p in first.rglob('*') if p.is_file()} == {p.relative_to(second): p.read_bytes() for p in second.rglob('*') if p.is_file()}
    complete = list(common.rows(first / 'schema_review_ten_texts.jsonl'))
    rows = complete[0]['edit_ledger']
    assert {r['status'] for r in rows} == {'retained', 'excluded'}
    assert any(r['reason'] == 'no_change' for r in rows)
    assert complete[1]['warnings'] == ['changed_TH1_without_source_annotations']
    assert complete[1]['edit_ledger'][0]['reason'] == 'no_diff_annotation'
    assert complete[0]['annotation_ledger'][0]['status'] == 'retained'
    assert complete[0]['annotation_ledger'][1]['status'] == 'retained'
    assert complete[0]['annotation_ledger'][2]['status'] == 'excluded'
    retained_edit = next(r for r in rows if r['status'] == 'retained')
    assert retained_edit['resolved_annotation_ids'] == ['annotation', 'duplicate-layer']
    assert len(list(common.rows(first / 'extraction_ledger.jsonl'))) == 1
    assert all(x.grammaticality == 'unknown' for x in common.validate_dataset(first) if x.variant == 'clean')
