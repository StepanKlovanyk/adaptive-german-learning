"""Handcrafted rows exercise numeric and lexeme boundaries."""
import gzip
import io

import polars as pl
import pytest

from delearn.data.audit import materialize
from delearn.data.duolingo import COLUMNS, SCHEMA, numeric_reasons, numeric_valid, parse_lexeme, source_tag_map
from delearn.repro import ROOT

pytestmark = pytest.mark.unit


@pytest.fixture
def tag_map():
    return source_tag_map(ROOT / "vendor/hlr_reference/lexeme_reference.txt")


def authored_row():
    return dict(zip(COLUMNS, [0.5, 100000, 86400, "authored-user", "de", "en", "authored-lexeme", "spielst/spielen<vblex><pri><p2><sg>", 6, 4, 2, 1], strict=True))


def test_anchored_lexeme_parser_preserves_raw(tag_map):
    raw = "spielst/spielen<vblex><pri><p2><sg>"
    p = parse_lexeme(raw, tag_map)
    assert (p.surface, p.lemma, p.pos) == ("spielst", "spielen", "vblex")
    assert p.raw == raw
    assert set(p.known_morph_tags) == {"pos:vblex", "tense:pri", "person:p2", "number:sg"}
    assert p.status == "parsed"


def test_wildcards_never_create_features(tag_map):
    p = parse_lexeme("spiel/spielen<vblex><*pers><*numb>", tag_map)
    assert p.wildcard_tags == ("*numb", "*pers")
    assert p.known_morph_tags == ("pos:vblex",)


@pytest.mark.parametrize("surface", ["<*sf>", ""])
def test_no_surface_has_no_morphology_coordinates(tag_map, surface):
    p = parse_lexeme(surface + "/spielen<vblex><pri><p2><sg>", tag_map)
    assert p.surface is None and p.lemma == "spielen"
    assert not p.known_morph_tags


@pytest.mark.parametrize("raw", [None, "", "spielen", "x/<n>", "x/spielen", "x/spielen<vblex>junk", "x/spielen<vblex>\n", "x/spielen<vblex><>", "x/spielen<vblex>+andere<n>"])
def test_malformed_or_compound_is_explicit_unknown(tag_map, raw):
    p = parse_lexeme(raw, tag_map)
    assert p.status == "unknown_lemma" and p.lemma is None
    assert p.known_morph_tags == ()


def test_unknown_tag_is_audited_not_inferred(tag_map):
    p = parse_lexeme("spiel/spielen<vblex><authored_unknown>", tag_map)
    assert p.unmapped_tags == ("authored_unknown",)
    assert p.known_morph_tags == ("pos:vblex",)


@pytest.mark.parametrize("column,value,reason", [("delta", -1, "invalid_time"), ("timestamp", -1, "invalid_time"), ("p_recall", float("nan"), "invalid_probability"), ("p_recall", 1.1, "invalid_probability"), ("session_seen", 0, "invalid_session_counts"), ("session_correct", 4, "invalid_session_counts"), ("history_correct", 7, "invalid_history_counts"), ("history_seen", None, "missing_numeric")])
def test_numeric_validators_agree(column, value, reason):
    row = authored_row()
    assert numeric_reasons(row) == []
    row[column] = value
    assert reason in numeric_reasons(row)
    assert not pl.DataFrame([row], schema=SCHEMA).select(numeric_valid()).item()


def test_materialization_keeps_source_order_and_exact_record_digests(tmp_path):
    row = authored_row()
    line = ",".join(str(row[c]) for c in COLUMNS)
    raw = tmp_path / "authored.gz"
    with gzip.open(raw, "wt", encoding="utf-8", newline="") as stream:
        stream.write(",".join(COLUMNS) + "\n" + line + "\n" + line + "\n")
    data = materialize(raw, tmp_path / "parts").collect()
    assert data["source_row_id"].to_list() == [0, 1]
    assert data["raw_record_sha256"].n_unique() == 1
    assert data.select(COLUMNS).row(0, named=True) == row


def test_truncated_gzip_fails(tmp_path):
    raw = tmp_path / "authored.gz"
    raw.write_bytes(gzip.compress(b"handcrafted content")[:-7])
    with pytest.raises((EOFError, gzip.BadGzipFile)):
        gzip.decompress(raw.read_bytes())


def test_wrong_csv_schema_fails(tmp_path):
    raw = tmp_path / "authored.gz"
    raw.write_bytes(gzip.compress(b"not,the,columns\n1,2,3\n"))
    with pytest.raises(ValueError, match="12-column"):
        materialize(raw, tmp_path / "parts")
