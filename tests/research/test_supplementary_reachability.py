"""Independent finite-world controls for the saved-endpoint reachability analysis."""
from __future__ import annotations

from fractions import Fraction
from itertools import product
import json
import math

import numpy as np
import polars as pl
import pytest

from experiments.supplementary import reachability as analysis


def endpoint(learner=0, policy="proposed", *, introduced=4, retained=2.):
    row = {key: (0 if dtype == pl.Int64 else 1. if dtype == pl.Float64 else "a" * 64)
           for key, dtype in analysis.ENDPOINT_SCHEMA.items()}
    row.update(learner=learner, policy=policy, scenario="all_cold", day=90,
               introduced=introduced, retained=retained, total_used=100.)
    return row


def panel():
    return [endpoint(i, policy, introduced=4 + i, retained=float(2 + i + shift))
            for i in range(2) for policy, shift in (("proposed", 0), ("leitner", 1), ("fixed", 2))]


def exact_expected_recalled(probabilities):
    """Enumerate binary recall outcomes rather than summing marginals."""
    expected = Fraction(0)
    for outcomes in product((0, 1), repeat=len(probabilities)):
        weight = Fraction(1)
        for outcome, probability in zip(outcomes, probabilities, strict=True):
            weight *= probability if outcome else 1 - probability
        expected += sum(outcomes) * weight
    return expected


def test_fixed_cardinality_obstruction_in_exact_tiny_world():
    for introduced in range(4):
        for active in product((Fraction(0), Fraction(1, 2), Fraction(1)), repeat=introduced):
            probabilities = (*active, *((Fraction(0),) * (3 - introduced)))
            expected = exact_expected_recalled(probabilities)
            assert expected <= introduced
            for comparator_value in (Fraction(0), Fraction(3, 2), Fraction(5, 2)):
                value = analysis.components(
                    {"introduced": introduced, "retained": expected},
                    {"introduced": 3, "retained": comparator_value})
                assert value["ceiling_shortfall"] == comparator_value - introduced
                if value["ceiling_shortfall"] > 0:
                    assert comparator_value > expected
    # Perfect recall attains the algebraic ceiling in this authored finite world.
    assert exact_expected_recalled((Fraction(1), Fraction(1), Fraction(0))) == 2


def test_symmetric_identity_matches_independent_exact_formula():
    for ia, ib in product(range(1, 4), repeat=2):
        for ka, kb in product((Fraction(0), Fraction(1, 2), Fraction(1)), repeat=2):
            retained_a, retained_b = ia * ka, ib * kb
            value = analysis.components(
                {"introduced": ia, "retained": retained_a},
                {"introduced": ib, "retained": retained_b})
            expected_coverage = (ib - ia) * (ka + kb) / 2
            expected_retention = (kb - ka) * (ia + ib) / 2
            assert value["coverage_component"] == expected_coverage
            assert value["conditional_retention_component"] == expected_retention
            assert expected_coverage + expected_retention == retained_b - retained_a
            assert value["coverage_first"] + value["retention_after_coverage"] == retained_b - retained_a
            assert value["retention_first"] + value["coverage_after_retention"] == retained_b - retained_a


def test_descriptive_identity_does_not_identify_quota_intervention():
    half = Fraction(1, 2)
    first = lambda a, i: half + Fraction(1, 4) * a
    second = lambda a, i: max(Fraction(0), min(Fraction(1),
        half + Fraction(3, 5) * a - Fraction(7, 20) * (i - 1)))
    observed = [[(1 + a, f(a, 1 + a), (1 + a) * f(a, 1 + a)) for a in (0, 1)]
                for f in (first, second)]
    assert observed[0] == observed[1] == [(1, half, half), (2, Fraction(3, 4), Fraction(3, 2))]
    effects = [2 * f(0, 2) - f(0, 1) for f in (first, second)]
    assert effects == [half, Fraction(-1, 5)]
    witness = analysis.counterexample()
    assert witness["intervention_effects"] == [str(value) for value in effects]
    value = analysis.components({"introduced": 1, "retained": half},
                                {"introduced": 2, "retained": Fraction(3, 2)})
    assert value["coverage_component"] == Fraction(witness["symmetric_coverage"]) == Fraction(5, 8)
    assert value["conditional_retention_component"] == Fraction(witness["symmetric_retention"]) == Fraction(3, 8)


def test_signed_deficits_and_zero_introductions_are_preserved():
    value = analysis.components({"introduced": 4, "retained": 2.},
                                {"introduced": 4, "retained": 3.})
    assert value["ceiling_shortfall"] == -1
    assert value["positive_part_ceiling_shortfall"] == 0
    zero = analysis.components({"introduced": 0, "retained": 0.},
                               {"introduced": 4, "retained": 3.})
    assert zero["ceiling_shortfall"] == 3
    assert "coverage_component" not in zero


def test_bootstrap_quantiles_against_exhaustive_two_learner_resampling():
    indices = np.asarray(list(product(range(2), repeat=2)), dtype=np.int32)
    value = analysis.summarize([-2., 4.], indices, family=True)
    assert value["mean"] == 1
    assert value["sd"] == math.sqrt(18)
    # The four equally weighted resampled means are -2, 1, 1, 4.
    assert value["ci95"] == pytest.approx([-1.775, 3.775])
    assert value["family_ci975"] == pytest.approx([-1.8875, 3.8875])
    assert analysis.quantile_scalar([-2., 1., 1., 4.], .0125) == pytest.approx(-1.8875)


def test_pairing_is_by_learner_identity_and_order_does_not_change_statistics():
    rows = panel()
    indices = np.asarray([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int32)
    original = analysis.analyze_scenario(analysis.validate_rows(rows, "all_cold", 2), indices, primary=True)
    reordered = analysis.analyze_scenario(analysis.validate_rows(rows[::-1], "all_cold", 2), indices, primary=True)
    assert original == reordered
    contrast = original["contrasts"]["leitner_minus_proposed"]
    assert contrast["ceiling_shortfall"]["mean"] == -1
    assert contrast["impossible_at_fixed_introduced_count"]["count"] == 0
    assert analysis.SCENARIOS == tuple(sorted(analysis.SCENARIOS))


def test_undefined_ratios_exclude_zero_introduction_without_losing_bound_support():
    rows = panel()
    for row in rows:
        row.update(introduced=0, retained=0.)
    groups = analysis.validate_rows(rows, "all_cold", 2)
    result = analysis.analyze_scenario(groups, np.asarray([[0, 1], [0, 0]], dtype=np.int32), primary=False)
    ratio = result["policies"]["proposed"]["retention_given_introduced"]
    assert ratio["n"] == 0 and ratio["mean"] is ratio["ci95"] is None
    contrast = result["contrasts"]["leitner_minus_proposed"]
    assert contrast["ceiling_shortfall"]["n"] == 2
    assert contrast["coverage_component"]["n"] == 0
    assert contrast["max_identity_error"] is None
    assert contrast["impossible_at_fixed_introduced_count"]["denominator"] == 2
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(("field", "value", "message"), [
    ("scenario", "budget_300", "scenario/day"), ("day", 89, "scenario/day"),
    ("day", True, "scenario/day"), ("learner", True, "identity"),
    ("learner", -1, "identity"), ("policy", "unknown", "identity"),
    ("introduced", True, "introduced count"), ("introduced", 4., "introduced count"),
    ("introduced", -1, "introduced count"), ("introduced", 501, "introduced count"),
    ("retained", True, "probability sum"), ("retained", 4.1, "probability sum"),
    ("retained", -0.1, "probability sum"), ("retained", float("nan"), "probability sum"),
    ("retained", float("inf"), "probability sum"), ("total_used", -1., "used time"),
    ("total_used", float("nan"), "used time"), ("time_violations", 1, "violation"),
    ("anti_loop_violations", True, "violation"),
    ("initial_truth_sha256", "g" * 64, "paired initial hashes"),
])
def test_reject_malformed_endpoint_values(field, value, message):
    rows = panel()
    rows[0][field] = value
    with pytest.raises(ValueError, match=message):
        analysis.validate_rows(rows, "all_cold", 2)


def test_reject_incomplete_duplicate_and_unequal_initial_support():
    for rows, message in ((panel()[:-1], "Missing paired policy"),
                          (panel() + [panel()[0]], "Duplicate endpoint"),
                          (panel()[:3], "learner support")):
        with pytest.raises(ValueError, match=message):
            analysis.validate_rows(rows, "all_cold", 2)
    for key in ("initial_observation_sha256", "initial_truth_sha256"):
        rows = panel()
        rows[0][key] = "b" * 64
        with pytest.raises(ValueError, match="Unequal paired initial hashes"):
            analysis.validate_rows(rows, "all_cold", 2)
        for row in rows:
            row[key] = None
        with pytest.raises(ValueError, match="Invalid initial hash"):
            analysis.validate_rows(rows, "all_cold", 2)


@pytest.mark.parametrize("change", ["missing", "extra", "wrong_type"])
def test_authentic_bytes_do_not_replace_explicit_schema_checks(tmp_path, change):
    frame = pl.DataFrame(panel(), schema=analysis.ENDPOINT_SCHEMA)
    if change == "missing":
        frame = frame.drop("total_used")
    elif change == "extra":
        frame = frame.with_columns(pl.lit(1).alias("unexpected"))
    else:
        frame = frame.with_columns(pl.col("learner").cast(pl.Int32))
    path = tmp_path / "endpoints.parquet"
    frame.write_parquet(path)
    with pytest.raises(ValueError, match="schema differs"):
        analysis.load_endpoints(path, "all_cold", analysis.digest(path), 2)


def test_hash_rejection_precedes_parquet_decode_and_source_execution(tmp_path):
    path = tmp_path / "endpoints.parquet"
    path.write_bytes(b"not parquet")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        analysis.load_endpoints(path, "all_cold", "0" * 64, 2)
    source = tmp_path / "learner.py"
    source.write_text("raise RuntimeError('must never execute')", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        analysis.run(tmp_path, source)


def test_load_endpoints_joins_authenticated_rows_and_checks_exact_cohort(tmp_path):
    path = tmp_path / "endpoints.parquet"
    pl.DataFrame(panel(), schema=analysis.ENDPOINT_SCHEMA).write_parquet(path)
    groups = analysis.load_endpoints(path, "all_cold", analysis.digest(path), 2)
    assert groups[1]["fixed"]["retained"] == 5.
    with pytest.raises(ValueError, match="learner support"):
        analysis.load_endpoints(path, "all_cold", analysis.digest(path), 3)


def test_cli_requires_explicit_paths_and_writes_only_after_validation(tmp_path):
    with pytest.raises(SystemExit):
        analysis.main([])
    source = tmp_path / "learner.py"
    source.write_bytes(b"invalid source")
    output = tmp_path / "output" / "results.json"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        analysis.main(["--runs-root", str(tmp_path), "--learner-source", str(source),
                       "--output", str(output)])
    assert not output.parent.exists()


def test_cli_refuses_existing_output_before_reading_inputs(tmp_path, monkeypatch):
    output = tmp_path / "results.json"
    sentinel = b"preserve this existing report\n"
    output.write_bytes(sentinel)

    def unexpected_run(*args):
        raise AssertionError("Inputs must not be read when output already exists")

    monkeypatch.setattr(analysis, "run", unexpected_run)
    with pytest.raises(FileExistsError, match="Output already exists"):
        analysis.main(["--runs-root", str(tmp_path / "missing-runs"),
                       "--learner-source", str(tmp_path / "missing-source.py"),
                       "--output", str(output)])
    assert output.read_bytes() == sentinel


def test_cli_exclusive_create_preserves_report_created_after_preflight(tmp_path, monkeypatch):
    output = tmp_path / "results.json"
    sentinel = b"report created by another process\n"

    def concurrent_report(*args):
        output.write_bytes(sentinel)
        return {"verification": {}}

    monkeypatch.setattr(analysis, "run", concurrent_report)
    with pytest.raises(FileExistsError):
        analysis.main(["--runs-root", str(tmp_path), "--learner-source", "learner.py",
                       "--output", str(output)])
    assert output.read_bytes() == sentinel
