"""Offline tests for conservative set-valued paradigm extraction."""
import gzip
import json
import sqlite3

import pytest

from delearn.linguistics.paradigms import _extract, coverage_status

pytestmark = pytest.mark.unit


def _source_manifest():
    return {
        "upstream_release": "handcrafted Kaikki fixture",
        "sha256s": ["a" * 64],
        "license_id": "CC-BY-SA-4.0 OR GFDL-1.2-or-later",
        "provenance": {
            "metadata": {"entry_url_template": "https://en.wiktionary.org/wiki/{word}#German"}
        },
    }


def _records():
    return [
        {
            "word": "Bank",
            "lang_code": "de",
            "pos": "noun",
            "forms": [
                {"form": "Bank", "tags": ["nominative", "singular"], "article": "die"},
                {"form": "Bänke", "tags": ["nominative", "plural"], "article": "die"},
                {"form": "Bank", "tags": ["dative", "singular", "rare"], "article": "der", "raw_tags": ["regional"]},
            ],
        },
        {
            "word": "Bank",
            "lang_code": "de",
            "pos": "noun",
            "forms": [
                {"form": "Bank", "tags": ["nominative", "singular"], "article": "der"}
            ],
            "senses": [{"glosses": ["handcrafted second sense"]}],
        },
        {
            "word": "fahren",
            "lang_code": "de",
            "pos": "verb",
            "forms": [
                {"form": "fahren", "tags": ["infinitive"]},
                {"form": "sein", "tags": ["auxiliary", "perfect"]},
                {"form": "haben", "tags": ["auxiliary", "perfect"]},
            ],
        },
        {"word": "unbelegt", "lang_code": "de", "pos": "noun"},
        {"word": "house", "lang_code": "en", "pos": "noun", "forms": []},
    ]


def test_nfc_cells_preserve_article_and_auxiliary_candidate_sets(tmp_path):
    raw = tmp_path / "tiny.jsonl.gz"
    database = tmp_path / "lexicon.sqlite"
    with gzip.open(raw, "wt", encoding="utf-8", newline="\n") as stream:
        for record in _records():
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    result = _extract(raw, database, _source_manifest())
    assert result["total_lemmas"] == 3
    assert result["total_cells"] == 6
    assert result["ambiguous_article_cells"] == 1
    assert result["verbs_with_two_auxiliary_candidates"] == 1

    with sqlite3.connect(database) as connection:
        article_set = connection.execute(
            "SELECT article_candidates_json FROM form_cell f JOIN lemma l USING(lemma_id) "
            "WHERE l.lemma='Bank' AND f.normalized_surface='Bank' "
            "AND f.features_json LIKE '%Nom%'"
        ).fetchone()[0]
        auxiliaries = connection.execute(
            "SELECT auxiliary_candidates_json FROM lemma WHERE lemma='fahren'"
        ).fetchone()[0]
        unknown_coverage = connection.execute(
            "SELECT coverage FROM lemma WHERE lemma='unbelegt'"
        ).fetchone()[0]
        dative_features = connection.execute(
            "SELECT features_json FROM form_cell f JOIN lemma l USING(lemma_id) "
            "WHERE l.lemma='Bank' AND f.normalized_surface='Bank' AND f.features_json LIKE '%Dat%'"
        ).fetchone()[0]
        source_links = connection.execute(
            "SELECT COUNT(*) FROM form_cell f JOIN source_form sf USING(cell_id) "
            "JOIN source_record sr USING(dataset, release, record_id)"
        ).fetchone()[0]

    assert json.loads(article_set) == ["der", "die"]
    assert json.loads(auxiliaries) == ["haben", "sein"]
    assert unknown_coverage == "unknown"
    assert "rare" in json.loads(dative_features)["unmapped_tags"]
    assert source_links == result["source_form_rows"]


def test_coverage_never_infers_completeness_from_observed_forms():
    assert coverage_status([]) == "unknown"
    assert coverage_status([{"form": "ging", "tags": ["past"]}]) == "partial"
    assert coverage_status([], explicit_complete=True) == "enumerated"


def test_invalid_source_form_fails_at_boundary(tmp_path):
    raw = tmp_path / "bad.jsonl.gz"
    with gzip.open(raw, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps({"word": "Haus", "lang_code": "de", "pos": "noun", "forms": [{"form": 3}]}) + "\n")
    with pytest.raises(ValueError, match="surface string"):
        _extract(raw, tmp_path / "bad.sqlite", _source_manifest())
