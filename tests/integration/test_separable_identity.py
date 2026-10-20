"""Lexical identity checks against the real pinned parser and authored paradigms."""
import gzip
import json

import pytest

from delearn.domain.contracts import Constraint, Morph, Span
from delearn.generation.checks import SpacyAnalyzer
from delearn.generation.lexicon import LocalParadigms
from delearn.generation.models import Target
from delearn.linguistics.paradigms import _extract
from delearn.repro import digest, sha256
from tests.diagnosis_cases import SOURCE, cell, task

pytestmark = pytest.mark.integration


@pytest.fixture(scope='module')
def nlp():
    return SpacyAnalyzer().nlp


@pytest.fixture
def paradigms(tmp_path):
    raw = tmp_path / 'authored.jsonl.gz'
    with gzip.open(raw, 'wt', encoding='utf-8') as stream:
        for prefix in ('mit', 'an', 'auf', 'zu', 'ab'):
            stream.write(json.dumps({'word': prefix + 'nehmen', 'lang_code': 'de', 'pos': 'verb',
                'forms': [{'form': 'nimmt ' + prefix, 'tags': ['present', 'indicative', 'third-person', 'singular']} ]}) + '\n')
    path = tmp_path / 'paradigms.sqlite'
    _extract(raw, path, {'upstream_release': 'authored', 'sha256s': [sha256(raw)], 'license_id': 'CC0-1.0',
                        'provenance': {'metadata': {'entry_url_template': 'https://example.org/{word}'}}})
    return LocalParadigms(path, database_sha256=sha256(path), manifest_sha256=digest('authored'))


def target_key(sentence, lemma='nehmen', surface='nimmt', particle=None):
    form = cell('de:VERB:' + lemma, surface,
                Morph(pos='VERB', person=3, number='Sing', tense='Pres', mood='Ind', verb_form='Fin'), 'present')
    constraint = Constraint(constraint_id='lexical-identity', skill='praesens_form', kind='paradigm_cell',
        target_lemma_id=form.lemma_id, lookup_lemma_ids=[form.lemma_id],
        assessed_feature_names=['person', 'tense'], expected_cells=[form.cell_id], expected_morph=form.morph,
        fixed_context_spans=[], construction='present', evidence_sources=[SOURCE])
    key, lexicon = task([form], [form.cell_id], constraint, sentence=sentence.replace(surface, '{gap}', 1))
    target = Target(target_id='lexical-identity', unit=key.target_units[0], constraint=constraint,
        cells=[form], required_surface=surface, dictionary_manifest_sha256=lexicon.manifest_sha256,
        fixed_argument_facts={'separable_particle': particle} if particle else {})
    return target, key


@pytest.mark.parametrize('conjunction', ['um', 'ohne', 'anstatt'])
@pytest.mark.parametrize('use_dictionary', [True, False])
def test_infinitival_zu_does_not_change_matrix_verb_identity(nlp, paradigms, conjunction, use_dictionary):
    sentence = f'Er kommt heute ins Büro, {conjunction} den Bericht zu lesen.'
    marker = next(token for token in nlp(sentence) if token.text == 'zu')
    assert marker.dep_ == 'pm'
    assert marker.head.lemma_ == 'lesen'
    assert marker.head.morph.get('VerbForm') == ['Inf']
    target, key = target_key(sentence, 'kommen', 'kommt')
    result = SpacyAnalyzer(nlp, paradigms=paradigms if use_dictionary else None)(target, key)
    assert result.result == 'pass', result.model_dump()
    assert result.reason_codes == []


@pytest.mark.parametrize('sentence', [
    'Er nimmt heute seinen Arbeitsvertrag mit ins Büro.',
    'Er nimmt den Koffer mit.',
    'Er nimmt den neuen Auftrag heute an.',
    'Sie nimmt das Gespräch heute auf.',
    'Er nimmt seit der Behandlung zu.',
    'Sie nimmt den Hut vor der Tür ab.',
    'Er nimmt, wie immer, den Koffer mit.',
    'Mit nimmt er heute nur seinen Koffer.',
    'Er nimmt mit den Vertrag ins Büro.',
])
@pytest.mark.parametrize('use_dictionary', [True, False])
def test_base_verb_cannot_accept_separable_reading(nlp, paradigms, sentence, use_dictionary):
    target, key = target_key(sentence)
    analyzer = SpacyAnalyzer(nlp, paradigms=paradigms if use_dictionary else None)
    result = analyzer(target, key)
    assert result.result == 'abstain'
    assert result.reason_codes == ['separable_lexical_identity_unconfirmed']
    evidence = result.evidence['variants'][0]['separable_reading']
    assert bool(evidence['dictionary_cells']) == use_dictionary
    if sentence.endswith('ins Büro.'):
        assert evidence['possible_lemma'] == 'mitnehmen'
        assert evidence['dependency'] == 'mo'


@pytest.mark.parametrize('sentence,lemma,surface', [
    ('Er nimmt den Bus mit seinem Freund.', 'nehmen', 'nimmt'),
    ('Sie fährt mit dem Zug.', 'fahren', 'fährt'),
    ('Er nimmt den Bus an der Schule.', 'nehmen', 'nimmt'),
    ('Er nimmt den Bus auf dem Rückweg.', 'nehmen', 'nimmt'),
    ('Er fährt zu seiner Arbeit.', 'fahren', 'fährt'),
    ('Sie fährt ab dem Bahnhof mit dem Bus.', 'fahren', 'fährt'),
    ('Er nimmt das Buch, während sie mitkommt.', 'nehmen', 'nimmt'),
    ('Er nimmt das Buch und sie fährt mit.', 'nehmen', 'nimmt'),
    ('Mit seinem Freund nimmt er den Bus.', 'nehmen', 'nimmt'),
])
def test_prepositions_and_other_clauses_remain_eligible(nlp, paradigms, sentence, lemma, surface):
    target, key = target_key(sentence, lemma, surface)
    for dictionary in (None, paradigms):
        result = SpacyAnalyzer(nlp, paradigms=dictionary)(target, key)
        assert result.result == 'pass', result.model_dump()


@pytest.mark.parametrize('prefix,sentence', [
    ('mit', 'Er nimmt den Koffer mit.'),
    ('an', 'Er nimmt den Auftrag an.'),
    ('auf', 'Sie nimmt das Gespräch auf.'),
    ('zu', 'Er nimmt seit der Behandlung zu.'),
    ('ab', 'Sie nimmt den Hut ab.'),
])
def test_declared_compound_needs_positive_particle_confirmation(nlp, paradigms, prefix, sentence):
    verb = next(token for token in nlp(sentence) if token.text == 'nimmt')
    assert [(token.text, token.dep_) for token in verb.children if token.dep_ == 'svp'] == [(prefix, 'svp')]
    target, key = target_key(sentence, prefix + 'nehmen', particle=prefix)
    assert SpacyAnalyzer(nlp, paradigms=paradigms)(target, key).result == 'pass'


def test_declared_compound_cannot_promote_mo_to_positive_evidence(nlp, paradigms):
    target, key = target_key('Er nimmt heute seinen Arbeitsvertrag mit ins Büro.', 'mitnehmen', particle='mit')
    assert SpacyAnalyzer(nlp, paradigms=paradigms)(target, key).reason_codes == ['separable_particle_unconfirmed']


@pytest.mark.parametrize('prefix', ['an', 'auf', 'zu', 'ab'])
def test_dictionary_conflict_survives_particle_dependency_mislabel(nlp, paradigms, prefix):
    class RelabelledParser:
        meta, pipe_names = nlp.meta, nlp.pipe_names

        def __call__(self, sentence):
            doc = nlp(sentence)
            next(t for t in doc if t.text == prefix).dep_ = 'mo'
            return doc

    target, key = target_key('Er nimmt das Angebot heute ' + prefix + '.')
    result = SpacyAnalyzer(RelabelledParser(), paradigms=paradigms)(target, key)
    assert result.result == 'abstain'
    evidence = result.evidence['variants'][0]['separable_reading']
    assert evidence['dependency'] == 'mo' and evidence['dictionary_cells']


def test_nominal_attachment_without_dative_does_not_license_prepositional_mit(nlp, paradigms):
    class MisattachedParser:
        meta, pipe_names = nlp.meta, nlp.pipe_names

        def __call__(self, sentence):
            doc = nlp(sentence)
            particle = next(t for t in doc if t.text == 'mit')
            noun = next(t for t in doc if t.text == 'Vertrag')
            particle.dep_ = 'mo'
            noun.head, noun.dep_ = particle, 'nk'
            assert noun.morph.get('Case') == ['Acc']
            return doc

    target, key = target_key('Er nimmt den Vertrag mit ins Büro.')
    assert SpacyAnalyzer(MisattachedParser(), paradigms=paradigms)(target, key).result == 'abstain'


def test_missing_dictionary_pair_does_not_certify_base_identity(nlp, paradigms):
    target, key = target_key('Sie fährt heute mit.', 'fahren', 'fährt')
    result = SpacyAnalyzer(nlp, paradigms=paradigms)(target, key)
    assert result.result == 'abstain'
    assert result.evidence['variants'][0]['separable_reading']['dictionary_cells'] == []


def test_shadow_checks_actual_sentence_instead_of_original_key(nlp, paradigms):
    target, key = target_key('Er nimmt den Bus mit seinem Freund.')
    sentence = 'Er nimmt heute seinen Arbeitsvertrag mit ins Büro.'
    result = SpacyAnalyzer(nlp, paradigms=paradigms).evaluate(
        target, key, candidate_sentence=sentence, candidate_span=Span(start=3, end=8))
    assert result.result == 'abstain'
    assert result.evidence['variants'][0]['separable_reading']['possible_lemma'] == 'mitnehmen'


def test_dictionary_invariant_failure_is_not_a_linguistic_abstention(nlp, paradigms):
    target, key = target_key('Er nimmt den Koffer mit.')
    with paradigms.path.open('wb') as stream:
        stream.write(b'invalid database')
    import sqlite3
    with pytest.raises(sqlite3.DatabaseError):
        SpacyAnalyzer(nlp, paradigms=paradigms)(target, key)


def test_wrong_lemma_never_reaches_judge_or_active_bank(tmp_path, nlp, paradigms):
    from tests.integration.test_cascade import response, setup

    sentence = 'Er nimmt heute seinen Arbeitsvertrag mit ins Büro.'
    target, _ = target_key(sentence)
    calls = []

    def generator(payload):
        calls.append(payload['model'])
        assert payload['model'] == 'generator', 'Wrong lemma reached the judge'
        return response('gen-model', {'sentence': sentence})

    service, ledger, _ = setup(tmp_path, analyzer=SpacyAnalyzer(nlp, paradigms=paradigms), transport=generator)
    ledger.enqueue('nehmen', 'cohort', target)
    result = service.run('nehmen')
    assert result['status'] == 'pending'
    assert result['reason'] == 'separable_lexical_identity_unconfirmed'
    assert calls == ['generator', 'generator']
    with service.store.connection() as db:
        assert db.execute('SELECT COUNT(*) FROM active_items').fetchone()[0] == 0
