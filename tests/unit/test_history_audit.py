"""Handcrafted cumulative-counter diagnostics; these are not model features."""
import polars as pl
import pytest

from delearn.data.audit import full_history_audit

pytestmark = pytest.mark.unit


def test_cumulative_history_diagnostics_include_resets_and_ties(tmp_path):
    rows = [
        ("a", "de", "word", 10, 0, 5, 4, 2, 1),
        ("a", "de", "word", 20, 1, 7, 5, 1, 1),
        ("a", "de", "word", 30, 2, 1, 0, 1, 0),
        ("a", "de", "word", 30, 3, 1, 0, 1, 0),
        ("b", "de", "word", 20, 4, 99, 98, 1, 1),
    ]
    schema = {"user_id": pl.String, "learning_language": pl.String, "lexeme_id": pl.String, "timestamp": pl.Int64, "source_row_id": pl.UInt64, "history_seen": pl.Int64, "history_correct": pl.Int64, "session_seen": pl.Int64, "session_correct": pl.Int64}
    summary = full_history_audit(pl.DataFrame(rows, schema=schema, orient="row").lazy(), ["de"], tmp_path)["de"]
    assert summary["rows"] == 5
    assert summary["strict_transitions"] == 2
    assert summary["tied_transitions"] == 1
    assert summary["insufficient_increment_rows"] == 1
    assert summary["decreasing_seen_rows"] == 1
    assert summary["decreasing_correct_rows"] == 1
    assert summary["unobserved_activity_rows"] == 0


def test_language_filename_boundary_rejects_path_injection(tmp_path):
    with pytest.raises(ValueError, match="language identifier"):
        full_history_audit(pl.DataFrame().lazy(), ["../outside"], tmp_path)
