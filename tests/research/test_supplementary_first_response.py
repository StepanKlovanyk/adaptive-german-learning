"""Small authored controls verify code, not full-source empirical regeneration."""
from __future__ import annotations

import csv
import gzip
import itertools
import json

import numpy as np
import pytest

from experiments.supplementary import first_response as bounds


def write_csv(tmp_path, rows, *, header=bounds.HEADER):
    path = tmp_path / "authored.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def row(user="synthetic-a", *, n=1, s=0, language="de", ui="en"):
    return [str(s / n), "100", "1", user, language, ui, "lexeme", "word/word<n>", "2", "1", str(n), str(s)]


def test_sharp_extrema_with_unequal_positive_weights():
    counts = [(1, 1), (2, 1), (3, 0), (3, 2)]
    weights = [1, 2, 3, 5]
    orders = [[order for order in itertools.product((0, 1), repeat=n) if sum(order) == s]
              for n, s in counts]
    attainable = [sum(w * order[0] for w, order in zip(weights, choice)) / sum(weights)
                  for choice in itertools.product(*orders)]
    lower = sum(w * max(0, s - n + 1) for w, (n, s) in zip(weights, counts)) / sum(weights)
    upper = sum(w * min(1, s) for w, (_, s) in zip(weights, counts)) / sum(weights)
    assert min(attainable) == lower
    assert max(attainable) == upper
    assert upper - lower == pytest.approx(7 / 11)
    controls = bounds.sharpness_controls()
    assert controls["sequences_exhausted"] == 510
    assert controls["count_configurations"] == 44


def test_scan_weighting_and_language_scope(tmp_path):
    rows = [row("synthetic-a"), *[row("synthetic-b", n=1, s=1) for _ in range(2)],
            *[row("synthetic-z", n=2, s=1, ui="uk") for _ in range(3)],
            row("synthetic-other", language="en")]
    source, german, users = bounds.scan(write_csv(tmp_path, rows))
    result = bounds.summarize(source, german, users)
    assert source["rows"] == 7
    assert german["raw_rows"] == 6
    assert german["ui_language_rows"] == {"en": 3, "uk": 3}
    assert german["equal_user"]["lower"]["mean"] == pytest.approx(1 / 3)
    assert german["equal_user"]["upper"]["mean"] == pytest.approx(2 / 3)
    assert german["equal_user"]["width"]["mean"] == pytest.approx(1 / 3)
    assert german["equal_user"]["session_proportion"]["mean"] == 0.5
    assert german["equal_row"]["lower"] == pytest.approx(2 / 6)
    assert german["equal_row"]["upper"] == pytest.approx(5 / 6)
    assert german["equal_row"]["width"] == 0.5
    assert german["attempt_weighted_session_success"] == pytest.approx(5 / 9)
    assert german["additional_within_session_attempts"] == 3
    assert "synthetic-a" not in json.dumps(result)


def test_bootstrap_matches_full_shared_rng_draws_and_lexicographic_order():
    users = {}
    for user, count, n, s in [("synthetic-z", 3, 2, 1), ("synthetic-b", 2, 1, 1), ("synthetic-a", 1, 1, 0)]:
        users[user] = bounds.Totals()
        for _ in range(count):
            users[user].add(n, s, s / n, 1, 2)
    result, configuration = bounds.user_estimates(users)
    assert result == bounds.user_estimates(dict(reversed(list(users.items()))))[0]
    indices = np.random.Generator(np.random.PCG64(771904)).integers(0, 3, size=(5000, 3), dtype=np.int64)
    expected_vectors = {
        "lower": [0, 1, 0], "upper": [0, 1, 1], "width": [0, 0, 1],
        "session_proportion": [0, 1, 0.5], "multiple_attempt_fraction": [0, 0, 1],
    }
    for metric, vector in expected_vectors.items():
        draws = np.array(vector)[indices].mean(axis=1)
        expected = np.quantile(draws, [0.025, 0.975], method="linear")
        assert result[metric]["user_resampling_ci95"] == pytest.approx(expected, abs=1e-15)
    assert configuration["draws"] == 5000
    assert configuration["chunk_draws"] == 20
    assert configuration["shared_draws_for_all_metrics"] is True


@pytest.mark.parametrize(("index", "value", "reason"), [
    (0, "nan", "invalid_probability"), (0, "1.1", "invalid_probability"),
    (1, "-1", "invalid_time"), (2, "-1", "invalid_time"),
    (8, "0", "invalid_history_counts"), (9, "3", "invalid_history_counts"),
    (10, "0", "invalid_session_counts"), (11, "2", "invalid_session_counts"),
    (10, "1.5", "numeric_parse_error"),
])
def test_invalid_source_values_are_reported_and_rejected(tmp_path, index, value, reason):
    invalid = row()
    invalid[index] = value
    source, german, users = bounds.scan(write_csv(tmp_path, [row(), invalid]))
    assert source["rows"] == 2
    assert source["invalid_by_reason"] == {"rows": 1, reason: 1}
    assert german["totals"]["rows"] == 1
    with pytest.raises(ValueError, match="invalid numeric/count"):
        bounds.summarize(source, german, users)


def test_structural_and_empty_input_boundaries(tmp_path):
    with pytest.raises(ValueError, match="header"):
        bounds.scan(write_csv(tmp_path, [], header=["wrong"]))
    with pytest.raises(ValueError, match="field count"):
        bounds.scan(write_csv(tmp_path, [["short"]]))
    with pytest.raises(ValueError, match="nonempty German user"):
        bounds.summarize(*bounds.scan(write_csv(tmp_path, [row(language="en")])))
    with pytest.raises(ValueError, match="nonempty German user"):
        bounds.user_estimates({"synthetic-empty": bounds.Totals()})


def test_prefix_limit_does_not_read_or_aggregate_remaining_rows(tmp_path):
    path = write_csv(tmp_path, [row(), row(n=1, s=1), ["bad field count after prefix"]])
    source, german, _ = bounds.scan(path, max_rows=2)
    assert source["rows"] == german["totals"]["rows"] == 2
    assert german["totals"]["lower"] == 1
    for limit in [0, -1, True, 1.5]:
        with pytest.raises(ValueError, match="positive integer"):
            bounds.scan(path, max_rows=limit)


def test_source_authentication_rejects_authored_data_even_with_matching_metadata(tmp_path):
    raw = write_csv(tmp_path, [row()])
    identity = bounds.file_identity(raw)
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"data": {"latestVersion": {
        "files": [{"dataFile": {"id": 3091087, "filesize": identity["bytes"],
                                "checksum": {"type": "MD5", "value": identity["md5"]}}}],
        "versionNumber": 1, "versionMinorNumber": 0, "versionState": "RELEASED",
        "termsOfUse": "https://creativecommons.org/licenses/by-nc/4.0/",
    }}}), encoding="utf-8")
    readme = tmp_path / "README.txt"
    readme.write_text("Authored definitions", encoding="utf-8")
    with pytest.raises(ValueError, match="authentication failed"):
        bounds.authenticate(raw, metadata, readme)
    assert not {"path", "filename"}.intersection(identity)


def test_cli_rejects_overwrite_and_invalid_limit_before_opening_source(tmp_path):
    output = tmp_path / "existing.json"
    output.write_text("keep", encoding="utf-8")
    args = ["--raw", "absent.gz", "--metadata", "absent.json", "--readme", "absent.md", "--out", str(output)]
    with pytest.raises(FileExistsError):
        bounds.main(args)
    assert output.read_text(encoding="utf-8") == "keep"
    with pytest.raises(SystemExit) as failure:
        bounds.main([*args, "--max-rows", "0"])
    assert failure.value.code == 2
