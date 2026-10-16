"""Construction regressions; optional frozen-source checks use external data."""
import os
from pathlib import Path

import pytest

from delearn.evaluation_data import common, merlin, synthetic, syntax
from delearn.evaluation_data.policy import repair_clusters, reference_profile
from test_evaluation_data import sources
from test_evaluation_data_rules import append_entries, proposed, anchor

pytestmark = pytest.mark.research


@pytest.mark.parametrize('text', [
    'Ich bin in der Mitte des Buches und dieser erste Teil hat mir sehr gefallen.',
    'Ich habe ihn gefragt und er hat nein gesagt.',
    'Ich habe viel Geld gehabt und Frauen haben mich geliebt.',
])
def test_verbal_complex_does_not_cross_own_finite_conjunct(text):
    doc = syntax.parse(text)
    assert not syntax.verbal_complement(doc[1], list(doc)[-2])


def test_prepositional_pronoun_is_not_an_accusative_object():
    doc = syntax.parse('Ich habe letztens an dich gedacht.')
    assert syntax.object_evidence(doc, doc[-2]) == []
    doc = syntax.parse('Ich habe dich gefragt.')
    evidence = dict(syntax.object_evidence(doc, doc[-2]))
    assert evidence['object_dependency'] == 'oa'
    assert evidence['object_span'] == '9:13'
    assert evidence['object_governor_span'] == '14:21'


@pytest.mark.parametrize(('base', 'lemma', 'particle', 'key', 'text', 'skill'), [
    ('lesen', 'durchlesen', 'durch', 'las', 'Ich las das Buch durch.', 'praeteritum_strong'),
    ('schließen', 'zuschließen', 'zu', 'schloss', 'Ich schloss die Tür zu.', 'praeteritum_strong'),
    ('nehmen', 'wahrnehmen', 'wahr', 'nahm', 'Ich nahm das wahr.', 'praeteritum_strong'),
    ('denken', 'nachdenken', 'nach', 'dachte', 'Ich dachte darüber nach.', 'praeteritum_strong'),
    ('halten', 'aushalten', 'aus', 'halte', 'Ich halte es nicht aus.', 'praesens_form'),
])
def test_full_particle_paradigm_supplies_key_and_holdout_host(sources, base, lemma, particle, key, text, skill):
    forms = [{'form': key, 'tags': ['past' if skill == 'praeteritum_strong' else 'present'], 'pronouns': ['ich']}]
    if skill == 'praesens_form':
        forms.append({'form': 'hältst', 'tags': ['present'], 'pronouns': ['du']})
    append_entries(sources[1], [{'word': base, 'pos': 'verb', 'forms': forms},
                               {'word': lemma, 'pos': 'verb', 'forms': [{**c, 'form': c['form'] + ' ' + particle} for c in forms]}])
    p = next(p for p in proposed(text, sources[1])[0] if p['skill'] == skill)
    assert p['lemma'] == lemma
    assert p['cells'][0]['raw']['form'] == key + ' ' + particle
    assert dict(p['facts'])['inflection_base_lemma'] == base
    assert dict(p['facts'])['particle_dependency'] == 'svp'
    synthetic.certify(p)


def test_imperative_punctuation_is_not_lost(sources):
    append_entries(sources[1], [{'word': 'liegen', 'pos': 'verb', 'forms': [
        {'form': 'liegst', 'tags': ['present'], 'pronouns': ['du']},
        {'form': 'liege', 'tags': ['present'], 'pronouns': ['ich']},
        {'form': 'liege!', 'tags': ['imperative', 'singular']}]}])
    ps, excluded = proposed('Du liegst im Sterben.', sources[1])
    assert not any(p['skill'] == 'praesens_form' for p in ps)
    assert any(r['reason'] == 'candidate_has_alternative_mood_reading' for r in excluded)


def test_conventional_utterance_is_explicit_not_a_finite_clause(sources):
    nouns, _, _ = synthetic.load_lexicon(sources[1])
    assert reference_profile('Danke für den Verweis!', nouns)['clause_status'] == 'conventional_utterance'
    assert reference_profile('Aus der Tür.', nouns)['clause_status'] == 'fragment_or_unresolved'


@pytest.mark.parametrize(('original', 'key', 'host', 'cells'), [
    ('ferdint', 'verdiene', 'verdienen', ['verdiene', 'verdient', 'verdienen']),
    ('Gratulieren', 'gratuliere', 'gratulieren', ['gratuliere', 'gratulieren']),
])
def test_composite_raw_word_is_not_a_pure_finite_repair(original, key, host, cells):
    verbs = {host: {'surfaces': set(cells), 'cells': [{'surface': c, 'pronouns': ['ich']} for c in cells]}}
    assert merlin.composite_verb_edit(original, key, host, 'Fin', verbs)


@pytest.mark.parametrize(('host', 'original', 'key', 'sentence', 'pronoun', 'person'), [
    ('brauchen', 'brauch', 'braucht', 'Man braucht Hilfe.', 'er', 3),
    ('kaufen', 'kauf', 'kauft', 'Er kauft Brot.', 'er', 3),
    ('sein', 'bis', 'bist', 'Du bist hier.', 'du', 2),
    ('wollen', 'woll', 'will', 'Ich will kommen.', 'ich', 1),
    ('müssen', 'müss', 'muss', 'Ich muss gehen.', 'ich', 1),
])
def test_bare_finite_stems_are_agreement_not_composite(sources, host, original, key, sentence, pronoun, person):
    forms = [{'form': key, 'tags': ['present'], 'pronouns': [pronoun]}]
    if host in {'brauchen', 'kaufen'}:
        forms.append({'form': original + '!', 'tags': ['imperative', 'singular'], 'pronouns': ['du']})
    append_entries(sources[1], [{'word': host, 'pos': 'verb', 'forms': forms}])
    nouns, verbs, _ = synthetic.load_lexicon(sources[1], all_verbs=True)
    assert merlin.finite_decompositions(original, host, verbs) == {''}
    assert not merlin.composite_verb_edit(original, key, host, 'Fin', verbs)
    mapped = merlin.map_edit({'ann': {'EA_category': 'G_Agr'}}, original, key, sentence, verbs, nouns, sentence.index(key))
    assert mapped is not None and mapped[0] == 'verb_form'
    assert (mapped[2].person, mapped[2].number) == (person, 'Sing')


def test_bare_stem_admission_still_needs_bound_subject_and_excludes_apocope(sources):
    append_entries(sources[1], [{'word': 'kaufen', 'pos': 'verb', 'forms': [
        {'form': 'kaufe', 'tags': ['present'], 'pronouns': ['ich']},
        {'form': 'kauft', 'tags': ['present'], 'pronouns': ['er']}]}])
    nouns, verbs, _ = synthetic.load_lexicon(sources[1], all_verbs=True)
    event = {'ann': {'EA_category': 'G_Agr'}}
    assert merlin.map_edit(event, 'kauf', 'kaufe', 'Ich kaufe Brot.', verbs, nouns, 4) is None
    assert merlin.register_variant('kauf', 'kaufe', verbs, 'Ich kaufe Brot.', 4)
    # A mention of man is not the controller of an impersonal finite predicate.
    assert merlin.map_edit(event, 'kauf', 'kauft', 'Mit man kauft es sich gut.', verbs, nouns, 8) is None
    assert merlin.composite_verb_edit('kaff', 'kauft', 'kaufen', 'Fin', verbs)


def test_bound_first_person_does_not_license_second_person_command(sources):
    append_entries(sources[1], [{'word': 'beginnen', 'pos': 'verb', 'forms': [
        {'form': 'beginne', 'tags': ['present'], 'pronouns': ['ich']},
        {'form': 'beginnt', 'tags': ['present'], 'pronouns': ['ihr', 'er']},
        {'form': 'beginnt!', 'tags': ['imperative', 'plural'], 'pronouns': ['ihr']}]}])
    nouns, verbs, _ = synthetic.load_lexicon(sources[1], all_verbs=True)
    mapped = merlin.map_edit({'ann': {'EA_category': 'G_Agr'}}, 'beginnt', 'beginne', 'Ich beginne bald.', verbs, nouns, 4)
    assert mapped is not None and mapped[2].person == 1


def test_wrapped_finite_cells_license_source_without_expanding_keys(sources):
    append_entries(sources[1], [{'word': 'sein', 'pos': 'verb', 'forms': [
        {'form': 'ist', 'tags': ['present'], 'pronouns': ['er']},
        {'form': 'wir sind', 'tags': ['active', 'indicative', 'present', 'plural', 'first-person'], 'source': 'Flexion:sein'},
        {'form': 'wir seien', 'tags': ['active', 'subjunctive-i', 'present', 'plural', 'first-person']}]}])
    nouns, verbs, _ = synthetic.load_lexicon(sources[1], all_verbs=True)
    cells = verbs['sein']['source_finite_cells']
    assert [c['surface'] for c in cells] == ['sind']
    assert cells[0]['raw']['form'] == 'wir sind' and cells[0]['ref'].startswith('kaikki:')
    assert 'sind' not in merlin.target_index(verbs)[0]
    assert 'sind' not in nouns.verb_readings and 'sind' not in nouns.finite_surfaces
    assert not merlin.composite_verb_edit('sind', 'ist', 'sein', 'Fin', verbs)
    mapped = merlin.map_edit({'ann': {'EA_category': 'G_Agr'}}, 'sind', 'ist', 'Man ist hier.', verbs, nouns, 4)
    assert mapped is not None and mapped[2].person == 3


@pytest.mark.parametrize(('host', 'original', 'key', 'sentence', 'pronoun', 'wrapped'), [
    ('brauchen', 'brauche', 'braucht', 'Man braucht Zeit.', 'er', 'er/sie/es brauche'),
    ('sein', 'sei', 'bin', 'Ich bin hier.', 'ich', 'ich sei'),
])
def test_bound_subject_still_preserves_wrapped_subjunctive_alternative(sources, host, original, key, sentence, pronoun, wrapped):
    append_entries(sources[1], [{'word': host, 'pos': 'verb', 'forms': [
        {'form': key, 'tags': ['present'], 'pronouns': [pronoun]},
        {'form': original + '!', 'tags': ['imperative', 'singular'], 'pronouns': ['du']},
        {'form': wrapped, 'tags': ['active', 'subjunctive-i', 'present', 'singular']}]}])
    nouns, verbs, _ = synthetic.load_lexicon(sources[1], all_verbs=True)
    assert any(pronoun in c['pronouns'] for c in verbs[host]['source_finite_readings'] if c['surface'] == original)
    assert merlin.map_edit({'ann': {'EA_category': 'G_Agr'}}, original, key, sentence, verbs, nouns, sentence.index(key)) is None


@pytest.mark.parametrize(('host', 'raw', 'key'), [('wollen', 'wöl', 'will'), ('müssen', 'müs', 'muss')])
def test_modal_stem_license_does_not_normalize_arbitrary_spelling(host, raw, key):
    verbs = {host: {'surfaces': {key}, 'cells': [{'surface': key, 'pronouns': ['ich']}]}}
    assert merlin.composite_verb_edit(raw, key, host, 'Fin', verbs)


def test_nested_nominals_and_equal_case_prepositions_are_independent():
    raw = 'Interesse an die Arbeit der Computers.'
    nodes = [anchor(raw, 'die', 'der', 'article'), anchor(raw, 'Computers', 'Computer', 'noun')]
    _, by = repair_clusters(raw, nodes)
    assert by['article']['anchor_ids'] == ['article']
    raw = 'in der deutscher Sprache. Am hinaus.'
    nodes = [anchor(raw, 'in', 'bei', 'prep'), anchor(raw, 'deutscher', 'deutschen', 'ending'), anchor(raw, 'Am', 'Im', 'idiom')]
    _, by = repair_clusters(raw, nodes)
    assert all(len(u['anchor_ids']) == 1 for u in by.values())


def test_inserted_predicate_and_argument_not_nearby_spelling():
    # Two insertions occupy adjacent source whitespace in this authored fixture;
    # actual corpus anchors are tested below without altering their geometry.
    raw = 'Meine Arbeitweise und Aufmerksamkeit  aus.'
    left = raw.index('  ')
    nodes = [anchor(raw, 'Arbeitweise', 'Arbeitsweise', 'spelling'),
             {'id': 'predicate', 'left': left, 'right': left+1, 'ann': {'TH1': 'machen'}},
             {'id': 'argument', 'left': left+1, 'right': left+2, 'ann': {'TH1': 'mich'}}]
    _, by = repair_clusters(raw, nodes)
    assert by['predicate']['anchor_ids'] == ['argument', 'predicate']
    assert by['spelling']['anchor_ids'] == ['spelling']


def test_real_frozen_records_and_rebuilt_dispositions():
    """Run with EVALUATION_BASE_DATA/EVALUATION_NEW_DATA after rebuilding.

    No downloaded corpus or review sidecar is checked into the repository.
    These source/edit identities bind the regressions to actual archive rows.
    """
    old, new = os.getenv('EVALUATION_BASE_DATA'), os.getenv('EVALUATION_NEW_DATA')
    if not old or not new:
        pytest.skip('external frozen and rebuilt datasets not configured')
    old, new = Path(old), Path(new)
    labels = list(common.rows(new / 'synthetic-final/gold/labels.jsonl'))
    errors = [x for x in labels if x['variant'] == 'corrupted']
    for source in ('584100', '10601076', '7089681', '4884504'):
        assert not any(x['source_record_id'] == source and x['gold_skills'] == ['perfekt_aux'] for x in errors)
    assert not any(x['source_record_id'] == '2204261' and x['gold_skills'] == ['praesens_form'] for x in errors)
    for source, host in [('1341635', 'durchlesen'), ('2445100', 'zuschließen'), ('2934180', 'wahrnehmen'), ('6619582', 'nachdenken'), ('370238', 'aushalten')]:
        # Selection may change under lexical holdout/caps, but old lexical
        # identities may never survive on any reselected particle construction.
        assert all(x['lemma_id'].endswith(':' + host) for x in errors if x['source_record_id'] == source and x['expected_form']['pos'] == 'VERB')
    rebuilt = list(common.rows(new / 'merlin-final/gold/labels.jsonl'))
    assert not any(x['source_record_id'] in {'1091_0000148:349067', '1071_0024841:86184'} for x in rebuilt)
    assert {'1031_0002083:88994', '1071_0248350:367787', '1031_0003224:432342',
            '1031_0003309:262714', '1031_0003366:243417', '1091_0000256:476466',
            '1071_0248323:371556'} <= {x['source_record_id'] for x in rebuilt}
    decisions = {e['text_id'] + ':' + e['diff_id']: e for e in common.rows(new / 'merlin-final/extraction_ledger.jsonl')}
    for source in ('1023_0109649:317849', '1071_0248311:429161', '1071_0248323:371556', '1031_0003309:262714'):
        assert 'composite' not in (decisions[source]['reason'] or '')
    assert decisions['1023_0109649:317849']['reason'] == 'participle_construction_or_annotation_scope_unresolved'
    assert decisions['1071_0248311:429161']['reason'] == 'dependent_repair_cluster_outside_single_slot_scope'
    assert decisions['1061_0120855:361476']['reason'] == 'finite_subject_mood_or_annotation_scope_unresolved'
    certificates = {c['pair_id']: c for c in common.rows(new / 'merlin-final/gold/certificates.jsonl')}
    for source in ('1061_0120877:179342', '1023_0109030:376425', '1031_0003384:116188'):
        label = next(x for x in rebuilt if x['source_record_id'] == source and x['variant'] == 'corrupted')
        cert = certificates[label['pair_id']]
        witnesses = {c for c in cert['competing_cells'] if c.startswith('kaikki:')}
        assert witnesses and not witnesses.intersection(cert['original_cells'])
        assert witnesses <= {f['name'] for f in cert['source_references']}
    assert all(x['grammaticality'] == 'unknown' for x in rebuilt if x['variant'] == 'clean')
    assert {'1023_0103841:58907', '1023_0103841:58911'} <= {x['source_record_id'] for x in rebuilt}
    rebuilt_complete = list(common.rows(new / 'merlin-final/schema_review_ten_texts.jsonl'))
    career = next(r for r in rebuilt_complete if r['text_id'] == '1023_0103827')
    possessive = next(e for e in career['edit_ledger'] if e['target_anchor_id'] == '175947')
    assert possessive['reason'] == 'dependent_repair_cluster_outside_single_slot_scope'
    complete = list(common.rows(old / 'merlin-final/schema_review_ten_texts.jsonl'))
    for row in complete:
        _, by = repair_clusters(row['original'], row['target_anchors'] + row['source_annotations'])
        if row['text_id'] == '1023_0103827':
            assert by['175946']['anchor_ids'] == ['175946', '175947']
            assert by['175941']['anchor_ids'] == ['175941']
            assert by['175949']['anchor_ids'] == ['175949']
        if row['text_id'] == '1023_0101695':
            assert by['313049']['anchor_ids'] == ['313049', '313050']
        if row['text_id'] == '1023_0103841':
            assert by['58973']['anchor_ids'] == ['58973']
    # Earlier quarantined source/edit rows must not be reintroduced.
    for dataset in ('synthetic-final', 'merlin-final'):
        barred = {r['source_record_id'] for r in common.rows(old / dataset / 'review_quarantine.jsonl')}
        actual = {r['source_record_id'] for r in common.rows(new / dataset / 'gold/labels.jsonl') if r['variant'] == 'corrupted'}
        assert not barred & actual
