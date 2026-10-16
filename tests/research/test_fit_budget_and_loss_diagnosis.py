"""A uniform computational budget and validation-only descriptive loss attribution."""
import math

import numpy as np
import polars as pl
import pytest

from delearn.experiments.fit import selection_boundary
from delearn.experiments.validation_diagnostics import validation_profile
from delearn.repro import ROOT, config, load_json


def authored_validation():
    raw = np.array([.1, .5, .99, .995, 1e-9, 1.])
    y = np.array([1., .5, .75, 0., 1., 0.])
    rows = pl.DataFrame({"trace_id": list(range(6)), "user_id": ["authored-a"] * 4 + ["authored-b"] * 2, "split": ["validation"] * 6, "y": y, "session_seen": [4] * 6, "session_correct": (4 * y).astype(np.int64), "weight": [.125] * 4 + [.25] * 2, "p": np.clip(raw, 1e-6, 1 - 1e-6), "retention_raw": raw})
    baseline = rows.with_columns(pl.lit(.8).alias("p"), pl.lit(.8).alias("retention_raw"))
    return rows, baseline


def test_iteration_amendment_is_uniform_and_does_not_extend_grid():
    protocol = load_json(ROOT / "experiments/e1/protocol.json")
    amendment = protocol["computational_amendments"][-1]
    assert amendment["approved_by"] == "maintainer"
    assert amendment["previous_max_iterations"] == 200
    assert amendment["max_iterations"] == protocol["fit"]["max_iterations"] == config()["fit"]["max_iterations"] == 5000
    assert protocol["fit"]["lambda_grid"] == [1e-6, 1e-4, .01, 1.]
    assert len(config()["fit"]["starts"]) == 3
    assert config()["fit"]["ftol"] == 1e-7
    assert config()["fit"]["gtol"] == 1e-5


@pytest.mark.parametrize("regularization,edge", [(1e-6, "lower"), (1e-4, "interior"), (.01, "interior"), (1., "upper")])
def test_selection_record_marks_registered_grid_edges(regularization, edge):
    result = selection_boundary(regularization, [1e-6, 1e-4, .01, 1.])
    assert result["edge"] == edge
    assert result["is_boundary_selection"] == (edge != "interior")
    assert result["smallest_registered_lambda"] == 1e-6
    assert result["largest_registered_lambda"] == 1.
    assert result["grid_extended"] is False
    with pytest.raises(ValueError):
        selection_boundary(1e-8, [1e-6, 1e-4, .01, 1.])


def test_validation_probability_distribution_and_loss_partition_are_literal():
    rows, baseline = authored_validation()
    report = validation_profile(rows, baseline)
    expected = math.fsum(r["weight"] * (-r["y"] * math.log(r["p"]) - (1 - r["y"]) * math.log1p(-r["p"])) for r in rows.iter_rows(named=True))
    assert report["primary_validation_log_loss"] == pytest.approx(expected, abs=1e-12)
    assert report["observed_session_fractions"]["equal_user_weighted_mean"] == .53125
    assert report["probabilities"]["weighted_ecdf_quantiles"]["0.5"] == .5
    assert report["bands"]["p_below_0_5"]["rows"] == 2
    assert report["bands"]["p_below_0_5"]["user_weight"] == .375
    assert report["bands"]["p_above_0_99"]["rows"] == 2
    assert report["bands"]["p_0_5_through_0_99"]["rows"] == 2
    assert sum(b["primary_log_loss_share"] for b in report["bands"].values()) == pytest.approx(1.)
    assert sum(b["excess_loss_contribution_vs_constant"] for b in report["bands"].values()) == pytest.approx(report["excess_log_loss_vs_constant"])
    assert report["literal_probability_clips"]["union"]["rows"] == 2
    assert report["literal_probability_clips"]["union"]["user_weight"] == .5
    assert report["success_term_contribution"] + report["failure_term_contribution"] == pytest.approx(expected)


def test_loss_diagnosis_rejects_test_split_and_inconsistent_predictions():
    rows, baseline = authored_validation()
    with pytest.raises(PermissionError):
        validation_profile(rows.with_columns(pl.lit("test").alias("split")), baseline)
    with pytest.raises(ValueError):
        validation_profile(rows.with_columns(pl.lit(.3).alias("p")), baseline)
    with pytest.raises(ValueError):
        validation_profile(rows, baseline.with_columns(pl.lit(.4).alias("y")))
