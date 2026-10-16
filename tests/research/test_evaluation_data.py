"""Authored examples test construction, not population linguistic accuracy."""
from __future__ import annotations

import ast
import bz2
import gzip
import json
import random
from pathlib import Path
from zipfile import ZipFile

import pytest
from pydantic import ValidationError

from delearn.evaluation_data import common, merlin, synthetic
from delearn.evaluation_data.records import Label, ModelInput, Seal

pytestmark = pytest.mark.research


@pytest.fixture
def sources(tmp_path):
    def cell(surface, tags, **kw):
        return {'form': surface, 'tags': tags, **kw}
    nouns = []
    for lemma, gender, article in [('Bus', 'masculine', 'der'), ('Brief', 'masculine', 'der'), ('Tür', 'feminine', 'die')]:
        noun_cells = [cell(lemma, ['nominative', 'singular'], article=article), cell(lemma, ['dative', 'singular'], article='dem' if article == 'der' else 'der'), cell(lemma, ['accusative', 'singular'], article='den' if article == 'der' else 'die')]
        nouns.append({'lang_code': 'de', 'word': lemma, 'pos': 'noun', 'tags': [gender], 'forms': noun_cells})
    verbs = []
    for lemma, pres, past, part, aux in [('schreiben', ['schreibe', 'schreibst', 'schreibt'], 'schrieb', 'geschrieben', ['haben']), ('öffnen', ['öffne', 'öffnest', 'öffnet'], 'öffnete', 'geöffnet', ['haben']), ('fahren', ['fahre', 'fährst', 'fährt'], 'fuhr', 'gefahren', ['haben', 'sein'])]:
        forms = [cell(s, ['present'], pronouns=p) for s, p in zip(pres, [['ich'], ['du'], ['er', 'sie', 'es']])]
        forms += [cell(past, ['past'], pronouns=['ich']), cell(part, ['participle-2', 'perfect'])]
        forms += [cell(a, ['auxiliary', 'perfect']) for a in aux]
        forms += [cell(part + ' werden', ['processual-passive', 'infinitive', 'present'])]
        verbs.append({'lang_code': 'de', 'word': lemma, 'pos': 'verb', 'forms': forms})
    determiner = {'lang_code': 'de', 'word': 'ein', 'pos': 'det', 'forms': [cell('ein', ['nominative', 'singular', 'masculine']), cell('eine', ['nominative', 'singular', 'feminine']), cell('einem', ['dative', 'singular', 'masculine'])]}
    lex = tmp_path / 'lex.jsonl.gz'
    with gzip.open(lex, 'wt', encoding='utf-8') as f:
        for r in nouns + verbs + [determiner]:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    sentences = ['Der Bus ist sauber.', 'Ich fahre mit dem Bus.', 'Ich habe den Brief geschrieben.', 'Ich schrieb den Brief.', 'Du schreibst den Brief.', 'Die Tür wird geöffnet.', 'Ich bin mit dem Bus gefahren.']
    corpus = tmp_path / 'sentences.tsv.bz2'
    with bz2.open(corpus, 'wt', encoding='utf-8') as f:
        for i, s in enumerate(sentences):
            f.write(f'{i}\tdeu\t{s}\tauthor\t\\N\t\\N\n')
    return corpus, lex, sentences


def test_all_seven_independent_families(sources):
    corpus, lex, sentences = sources
    nouns, verbs, _ = synthetic.load_lexicon(lex)
    proposals = [p for i, s in enumerate(sentences) for p in synthetic.propose({'id': str(i), 'text': s, 'raw': s, 'author': 'author'}, nouns, verbs)]
    assert set(common.SKILLS) == {p['skill'] for p in proposals}
    for p in proposals:
        synthetic.certify(p)
    passive = next(p for p in proposals if p['skill'] == 'passive_aux')
    assert passive['grammar'] == 'invalid' and passive['bad'] == 'werden'
    assert not any(p['skill'] == 'perfekt_aux' and p['lemma'] == 'fahren' for p in proposals)


def test_declarative_checker_rejects_wrong_rule(sources):
    _, lex, _ = sources
    nouns, verbs, _ = synthetic.load_lexicon(lex)
    text = 'Ich fahre mit dem Bus.'
    p = next(p for p in synthetic.propose({'id': 'a', 'text': text, 'raw': text, 'author': 'author'}, nouns, verbs) if p['skill'] == 'prep_case')
    with pytest.raises(ValueError, match='Case transformation'):
        synthetic.certify({**p, 'bad': 'die'})


def test_reject_syncretic_noun_number_and_ambiguous_subject(sources):
    _, lex, _ = sources
    nouns, verbs, _ = synthetic.load_lexicon(lex)
    text = 'Sie schreibt einen Brief.'
    assert not synthetic.propose({'id': 'a', 'text': text, 'raw': text, 'author': 'author'}, nouns, verbs)
    assert ('Bus', 'Nom') in nouns


def test_no_production_decision_imports():
    forbidden = {'diagnosis', 'diagnose', 'distractors', 'generation', 'cascade', 'judge', 'validation'}
    for path in Path(common.__file__).parent.glob('*.py'):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not set((node.module or '').split('.')) & forbidden
            elif isinstance(node, ast.Import):
                for name in node.names:
                    assert not set(name.name.split('.')) & forbidden
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {'__import__', 'eval', 'exec'}
    # Input records contain neither gold labels nor construction certificates.
    assert not {'gold_skills', 'gold_outcome', 'variant', 'pair_id', 'rule_id', 'certificate_hash', 'merlin_broad_group'} & ModelInput.model_fields.keys()


def test_synthetic_reproducibility_seal_and_tampering(sources, tmp_path):
    corpus, lex, _ = sources
    first, second = tmp_path / 'first', tmp_path / 'second'
    synthetic.build(corpus, lex, first)
    synthetic.build(corpus, lex, second)
    for p in first.rglob('*'):
        if p.is_file():
            assert p.read_bytes() == (second / p.relative_to(first)).read_bytes()
    labels = common.validate_dataset(first)
    assert len(labels) >= 14
    assert all(len(x.example_id) == 64 for x in labels)
    sealed = common.seal(first)
    assert common.verify_seal(first) == sealed
    with pytest.raises(FileExistsError):
        common.seal(first)
    (first / 'inputs' / 'test.jsonl').write_text('{}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='changed'):
        common.verify_seal(first)


def test_inventory_addition_rejected(sources, tmp_path):
    corpus, lex, _ = sources
    out = tmp_path / 'out'
    synthetic.build(corpus, lex, out)
    common.seal(out)
    (out / 'extra.txt').write_text('unexpected', encoding='utf-8')
    with pytest.raises(ValueError, match='inventory'):
        common.verify_seal(out)


def test_output_never_overwritten(sources, tmp_path):
    corpus, lex, _ = sources
    out = tmp_path / 'out'
    synthetic.build(corpus, lex, out)
    with pytest.raises(FileExistsError):
        synthetic.build(corpus, lex, out)


def test_cluster_exact_source_and_near_duplicates():
    base = ' '.join('word' + chr(97 + i) for i in range(24))
    changed = base + ' extra'
    records = [('one', base), ('two', changed), ('three', 'totally distinct short phrase'), ('four', '  ' + base + '  '), ('three', 'same source another sentence')]
    groups = common.cluster_sentences(records)
    assert groups['one'] == groups['two'] == groups['four']
    assert groups['one'] != groups['three']
    assert groups == common.cluster_sentences(list(reversed(records)))


def test_prefix_cluster_join_matches_exhaustive():
    rng = random.Random(1729)
    records = []
    for i in range(60):
        words = ['word' + chr(97 + (j % 26)) for j in range(26)]
        if i % 3:
            words[rng.randrange(26)] = 'different' + chr(97 + i % 26)
        records.append((str(i), ' '.join(words)))
    groups = common.cluster_sentences(records)
    parent = list(range(len(records)))
    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for i, (_, a) in enumerate(records):
        for j, (_, b) in enumerate(records[:i]):
            ga, gb = common.grams(a), common.grams(b)
            if 10 * len(ga & gb) >= 9 * len(ga | gb):
                parent[root(i)] = root(j)
    for i in range(len(records)):
        for j in range(len(records)):
            assert (groups[str(i)] == groups[str(j)]) == (root(i) == root(j))


def test_split_leakage_is_fatal(sources, tmp_path):
    corpus, lex, _ = sources
    out = tmp_path / 'out'
    synthetic.build(corpus, lex, out)
    raw = list(common.rows(out / 'gold' / 'labels.jsonl'))
    raw[0]['split'] = 'test' if raw[0]['split'] != 'test' else 'development'
    common.jsonl(out / 'gold' / 'labels.jsonl', raw)
    with pytest.raises(ValueError, match='leakage'):
        common.validate_dataset(out)


def test_strict_label_schema_and_spans(sources, tmp_path):
    corpus, lex, _ = sources
    out = tmp_path / 'out'
    synthetic.build(corpus, lex, out)
    label = next(common.rows(out / 'gold' / 'labels.jsonl'))
    with pytest.raises(ValidationError):
        Label.model_validate({**label, 'secret_gold_hint': 'anything'})
    with pytest.raises(ValidationError, match='span mismatch'):
        Label.model_validate({**label, 'candidate_surface': 'not-the-span'})
    for model in (Label, ModelInput, Seal):
        assert model.model_json_schema()['additionalProperties'] is False


@pytest.mark.parametrize('text', ['A first sentence. A second one.', 'Read https://example.org now.', 'An unfinished fragment', 'A quoted „sentence“.', 'A broken\ufffd sentence.'])
def test_corpus_filters_are_preregistered(text):
    assert synthetic.usable_sentence(text) is not None


def node(start, end, value, id='n'):
    return {'id': id, 'left': start, 'right': end, 'ann': {'TH1': value}}


def test_th1_reconstruction_uses_all_other_edits():
    raw = 'Alpha bad middle typo.'
    clean, offsets = merlin.reconstruct(raw, 0, len(raw), [node(6, 9, 'good'), node(17, 21, 'fixed', 'other')])
    assert clean == 'Alpha good middle fixed.'
    a, b = offsets[(6, 9)]
    assert clean[:a] + 'bad' + clean[b:] == 'Alpha bad middle fixed.'


def test_overlapping_and_conflicting_anchors_excluded():
    with pytest.raises(ValueError, match='Overlapping'):
        merlin.reconstruct('abcdef', 0, 6, [node(0, 3, 'x'), node(2, 4, 'y', 'other')])
    with pytest.raises(ValueError, match='Conflicting'):
        merlin.reconstruct('abcdef', 0, 6, [node(0, 3, 'x'), node(0, 3, 'y', 'other')])


def test_false_participle_source_pos_not_gold(sources):
    _, lex, _ = sources
    nouns, verbs, _ = synthetic.load_lexicon(lex)
    event = {'ann': {'EA_category': 'G_Agr', 'tok_pos_bohnet': 'VVPP'}}
    assert merlin.map_edit(event, 'kannt', 'kann', 'Eine erfundene Form kann helfen.', verbs, nouns, 20) is None
    assert merlin.map_edit(event, 'geschriebt', 'geschrieben', 'Ich habe geschrieben.', verbs, nouns, 9)[0] == 'verb_form'


def test_archive_adapter_rejects_wrong_release(tmp_path):
    path = tmp_path / 'archive.zip'
    with ZipFile(path, 'w') as z:
        z.writestr('merlin-relannis-v1.1/german/corpus.tab', '')
    with pytest.raises(ValueError, match='1.2 only'):
        merlin.load_archive(path)


def test_nfc_offset_map():
    raw = 'Tu\u0308r'
    offsets = common.nfc_offsets(raw)
    assert offsets == [0, 1, 2, 2, 3]
    assert common.normalized_sentence(' Tu\u0308r   offen ') == 'Tür offen'
