"""Tiny authored export-shaped inputs; no redistributed corpus sentences."""
import bz2
import json

import pytest

from test_cascade import target, SENTENCE
from delearn.generation.corpus import TatoebaIndex
from delearn.repro import sha256


def build(tmp_path, rows, reserved=None):
    detailed, cc0 = tmp_path / 'detail.tsv.bz2', tmp_path / 'cc0.tsv.bz2'
    detailed.write_bytes(bz2.compress(('\n'.join('\t'.join(row) for row in rows) + '\n').encode()))
    cc0.write_bytes(bz2.compress(('1\tdeu\t' + SENTENCE + '\n').encode()))
    path = tmp_path / 'corpus.sqlite'
    metadata = TatoebaIndex.build(path, detailed, cc0, detailed_sha256=sha256(detailed), cc0_sha256=sha256(cc0),
        release='authored-fixture', reserved_ids=reserved or set())
    return TatoebaIndex(path), metadata


def test_index_joins_cc0_preserves_author_and_excludes_reserved_ids(tmp_path):
    rows = [['1','deu', SENTENCE, '\\N', '', ''], ['2','deu', SENTENCE, 'author', '', ''],
            ['3','deu', SENTENCE, '\\N', '', ''], ['4','deu', SENTENCE, 'author', '', '']]
    corpus, metadata = build(tmp_path, rows, {'4'})
    assert metadata['counts'] == {'read': 4, 'indexed': 2, 'reserved': 1, 'missing_author': 1, 'not_german': 0}
    candidates = corpus.search(target(), reserved_ids=set())
    assert [c.sources[0].record_id for c in candidates] == ['1', '2']
    assert candidates[0].sources[0].license_id == 'CC0-1.0'
    assert candidates[1].sources[0].license_id == 'CC-BY-2.0-FR'
    assert 'author' in candidates[1].sources[0].attribution
    assert [c.sources[0].record_id for c in corpus.search(target(), reserved_ids={'1'})] == ['2']


def test_retrieval_rejects_substrings_repeated_forms_and_short_contexts(tmp_path):
    rows = [[str(i), 'deu', s, 'author', '', ''] for i, s in enumerate([
        SENTENCE.replace('geht', 'umgeht'), SENTENCE.replace('heute', 'geht'), 'Er geht.', SENTENCE], 1)]
    corpus, _ = build(tmp_path, rows)
    candidates = corpus.search(target(), reserved_ids=set())
    assert len(candidates) == 1 and candidates[0].sources[0].record_id == '4'


def test_export_schema_failure_does_not_publish_partial_index(tmp_path):
    with pytest.raises(ValueError, match='schema'):
        build(tmp_path, [['not', 'six', 'columns']])
    assert not (tmp_path / 'corpus.sqlite').exists()
    assert not (tmp_path / 'corpus.building').exists()


def test_corpus_hash_mismatch_rejected_before_index_creation(tmp_path):
    path = tmp_path / 'source.bz2'
    path.write_bytes(bz2.compress(b''))
    with pytest.raises(ValueError, match='hash'):
        TatoebaIndex.build(tmp_path / 'corpus.sqlite', path, path, detailed_sha256='0' * 64,
                          cc0_sha256=sha256(path), release='authored', reserved_ids=set())
