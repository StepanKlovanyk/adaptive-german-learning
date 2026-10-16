"""Authored traces test history causality without downloading or exposing data."""
import math

import numpy as np
import polars as pl
import pytest

from delearn.data.resolution import documented_tag_map
from delearn.data.splits import user_split
from delearn.experiments.checks import causality_checks
from delearn.experiments.features import load_feature_split
from delearn.experiments.fit import predictions
from delearn.knowledge.history import build_history, family_indices, fit_vocabulary


def trace(i, user="learner-a", timestamp=None, lexeme="lerne/lernen<vblex><pri><p1><sg>", correct=1, seen=1):
    return {"source_row_id": i, "p_recall": correct / seen, "timestamp": 100 + 10 * i if timestamp is None else timestamp, "delta": 86400, "user_id": user, "learning_language": "de", "ui_language": "en", "lexeme_id": "unit-" + lexeme, "lexeme_string": lexeme, "history_seen": 100, "history_correct": 80, "session_seen": seen, "session_correct": correct}


def authored():
    return pl.DataFrame([
        trace(0, timestamp=100, correct=2, seen=3),
        trace(1, timestamp=100, lexeme="lernst/lernen<vblex><pri><p2><sg>", correct=0),
        trace(2, timestamp=200), trace(3, timestamp=300),
        trace(4, user="learner-b", timestamp=100), trace(5, user="learner-b", timestamp=200),
    ])


def test_strict_timestamp_batches_and_session_totals_not_cumulative_histories():
    frame, tags = authored(), documented_tag_map()
    vocabulary = fit_vocabulary(frame, tags)
    x, rows = build_history(frame, vocabulary, tags)
    assert rows["lemma_prior_success"].to_list() == [0, 0, 2, 3, 0, 1]
    assert rows["lemma_prior_failure"].to_list() == [0, 0, 2, 2, 0, 0]
    assert x[2, 3] == math.sqrt(3)
    assert x[2, 4] == math.sqrt(3)
    assert x[0, 1] == 9
    assert x[0, 2] == math.sqrt(21)
    assert x[0, 3] == x[1, 3] == 1
    column = vocabulary["names"].index("morph_history_success|person:p2")
    assert x[1, column] == 1
    assert x[2, column] == 0  # only the current row's tags activate coordinates


def test_current_future_ties_prefix_and_cross_user_isolation():
    frame, tags = authored(), documented_tag_map()
    vocabulary = fit_vocabulary(frame, tags)
    result = causality_checks(frame, vocabulary)
    assert result["status"] == "passed"
    assert result["checks"]["independent_prefix_rows"] == 6
    assert result["checks"]["future_deletion"] == 2
    x, rows = build_history(frame, vocabulary, tags)
    changed = frame.with_columns(pl.when(pl.col("source_row_id") == 0).then(0).otherwise(pl.col("session_correct")).alias("session_correct"))
    mutated, _ = build_history(changed, vocabulary, tags)
    np.testing.assert_array_equal(x[0].toarray(), mutated[0].toarray())
    np.testing.assert_array_equal(x[1].toarray(), mutated[1].toarray())
    assert (x[2] != mutated[2]).nnz > 0  # the test is not vacuous
    np.testing.assert_array_equal(x[4:].toarray(), mutated[4:].toarray())
    future = frame.with_columns(pl.when(pl.col("source_row_id") == 3).then(999).otherwise(pl.col("history_seen")).alias("history_seen"))
    perturbed, _ = build_history(future, vocabulary, tags)
    np.testing.assert_array_equal(x[:3].toarray(), perturbed[:3].toarray())


def test_no_surface_wildcards_unknown_lemma_and_oov_training_only_vocabulary():
    tags = documented_tag_map()
    training = pl.DataFrame([trace(0)])
    vocabulary = fit_vocabulary(training, tags)
    heldout = pl.DataFrame([
        trace(1, lexeme="<*sf>/lernen<vblex><pri><p1><sg>"),
        trace(2, lexeme="lernst/lernen<vblex><pri><p2><sg><*case>"),
        trace(3, lexeme="multi/word/unsupported<n><sg>"),
        trace(4, lexeme="neu/neu<adj><suff><*number>"),
    ])
    x, metadata = build_history(heldout, vocabulary, tags)
    names = vocabulary["names"]
    for i in x[0].indices:
        assert not names[i].startswith(("lexeme|", "morph_"))
    assert metadata["missing_surface"][0]
    assert x[0, 3] == 1 and x[1, 3] == math.sqrt(2)
    assert set(x[2].indices) == {0, 1, 2}
    assert metadata["unknown_lemma"][2] and not metadata["missing_surface"][2]
    assert metadata["oov"].to_list() == [False, True, False, True]
    assert not any("*case" in name or "suff" in name or "adj" in name or "lernst/" in name for name in names)
    assert family_indices(vocabulary, "hlr_counts").tolist() == [0, 1, 2]
    assert set(family_indices(vocabulary, "hlr_lemma_history")) - set(family_indices(vocabulary, "hlr_lex")) == {3, 4}
    global_columns = family_indices(vocabulary, "hlr_global_indicators")
    assert not any(names[i].startswith("morph_history_") or names[i] in {"lemma_success", "lemma_failure"} for i in global_columns)


def test_missing_pos_does_not_discard_independently_documented_lexeme_and_morphology():
    tags = documented_tag_map()
    frame = pl.DataFrame([trace(0, lexeme="deren/der<rel><f><sg><gen>", correct=2, seen=2), trace(1, lexeme="sie/sie<prn><f><sg><gen>")])
    vocabulary = fit_vocabulary(frame, tags)
    x, rows = build_history(frame, vocabulary, tags)
    assert rows["lemma_id"][0] is None
    assert rows["missing_pos"].to_list() == [True, False]
    assert x[0, 3] == x[0, 4] == 0
    assert any(vocabulary["names"][i].startswith("lexeme|") for i in x[0].indices)
    assert x[1, vocabulary["names"].index("morph_history_success|case:gen")] == math.sqrt(3)
    assert x[1, 3] == 1
    assert causality_checks(frame, vocabulary)["status"] == "passed"


def test_split_user_isolation_and_fixed_registered_sizes():
    ids = [f"authored-user-{i:05}" for i in range(14383)]
    first, reversed_input = user_split(ids), user_split(ids[::-1])
    assert first.equals(reversed_input)
    groups = {name: set(first.filter(pl.col("split") == name)["user_id"]) for name in ("train", "validation", "test")}
    assert [len(groups[name]) for name in groups] == [11506, 1438, 1439]
    assert not groups["train"] & groups["validation"]
    assert not groups["train"] & groups["test"]
    assert not groups["validation"] & groups["test"]
    with pytest.raises(ValueError):
        user_split(ids, 2718)
    with pytest.raises(ValueError):
        user_split(["repeat", "repeat"])


def test_test_feature_and_prediction_boundary_is_closed(tmp_path):
    with pytest.raises(PermissionError):
        load_feature_split(tmp_path, "test")
    with pytest.raises(PermissionError):
        predictions("constant", np.array([.5]), None, pl.DataFrame({"split": ["test"]}))


def test_invalid_history_boundaries_fail_loudly():
    frame, tags = authored(), documented_tag_map()
    vocabulary = fit_vocabulary(frame, tags)
    with pytest.raises(ValueError):
        build_history(pl.concat([frame, frame.head(1)]), vocabulary, tags)
    with pytest.raises(ValueError):
        build_history(frame.with_columns(pl.lit(-1).alias("session_seen")), vocabulary, tags)
    with pytest.raises(ValueError):
        family_indices(vocabulary, "unregistered")
