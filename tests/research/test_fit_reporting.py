"""Descriptive diagnostics cannot alter predictors or license causal claims."""
from copy import deepcopy

import numpy as np
import polars as pl
import pytest
from scipy import sparse

from delearn.data.resolution import documented_tag_map
from delearn.experiments.feature_diagnostics import feature_diagnostics
from delearn.experiments.fit import optimize
from delearn.experiments.fit_audit import audit_training_fit
from delearn.knowledge.fitting import acceptance_controls, make_start_plan
from delearn.knowledge.history import build_history, fit_vocabulary
from delearn.knowledge.hlr import Objective
from delearn.repro import ROOT, config, load_json


def authored_training():
    records = []
    for i in range(12):
        form = "lerne/lernen<vblex><pri><p1><sg>" if i % 2 else "lernst/lernen<vblex><pri><p2><sg>"
        records.append({"source_row_id": i, "p_recall": float(i % 3 != 0), "timestamp": 100 + 10 * i, "delta": 86400, "user_id": "authored-a" if i < 6 else "authored-b", "learning_language": "de", "ui_language": "en", "lexeme_id": "authored-unit-" + str(i % 2), "lexeme_string": form, "history_seen": i + 1, "history_correct": i // 2, "session_seen": 1, "session_correct": int(i % 3 != 0), "split": "train", "weight": 1 / 12})
    frame = pl.DataFrame(records)
    tags = documented_tag_map()
    vocabulary = fit_vocabulary(frame, tags)
    x, rows = build_history(frame, vocabulary, tags)
    return x, rows, vocabulary


def test_representation_diagnostics_do_not_center_or_reparameterize_features():
    x, rows, vocabulary = authored_training()
    before = x.copy()
    theta = np.linspace(-.1, .1, x.shape[1], dtype=np.float64)
    objective = Objective(x, rows["delta_days"].to_numpy(), rows["y"].to_numpy(), rows["weight"].to_numpy(), .01)
    value, gradient = objective(theta)
    models = ["hlr_counts", "hlr_lex", "hlr_history", "hlr_global_indicators"]
    report = feature_diagnostics(x, rows, vocabulary, models)
    np.testing.assert_array_equal(x.data, before.data)
    np.testing.assert_array_equal(x.indices, before.indices)
    np.testing.assert_array_equal(x.indptr, before.indptr)
    assert objective(theta)[0] == value
    np.testing.assert_array_equal(objective(theta)[1], gradient)
    assert not report["design_transformed"] and not report["penalty_changed"]
    assert report["history_static_components"]
    assert report["models"]["hlr_history"]["largest_absolute_core_correlations"]
    witness = report["models"]["hlr_global_indicators"]["full_design_condition"]
    assert witness["status"] == "infinite_exact_static_indicator_redundancy"
    assert witness["witness_maximum_residual"] == 0
    mutated_targets = rows.with_columns((1 - pl.col("y")).alias("y"))
    assert report == feature_diagnostics(x, mutated_targets, vocabulary, models)
    with pytest.raises(PermissionError):
        feature_diagnostics(x, rows.with_columns(pl.lit("test").alias("split")), vocabulary, models)


def test_ece_is_descriptive_and_primary_inference_is_unchanged():
    protocol = load_json(ROOT / "experiments/e1/protocol.json")
    reporting = protocol["reporting_amendments"][0]
    assert reporting["approved_by"] == "maintainer"
    assert "descriptively only" in reporting["ece"]
    assert "must not support population-calibration claims" in reporting["ece"]
    assert "not identified causal effects" in reporting["history_interpretation"]
    assert protocol["primary_contrast"]["metric"] == "user_macro_log_loss"
    assert protocol["bootstrap"]["resamples"] == 5000
    assert protocol["bootstrap"]["seed"] == 860281


@pytest.mark.parametrize("mutation", [None, "accepted", "saturation", "budget"])
def test_independent_training_audit_checks_all_starts_and_gate(mutation):
    settings = config()["fit"]
    x = sparse.csr_matrix([[1.]], dtype=np.float64)
    rows = pl.DataFrame({"delta_days": [30.], "y": [.5], "weight": [1.]})
    _, status = optimize(x, rows, 1e-6, "log_loss", settings)
    plan = make_start_plan(rows["delta_days"].to_numpy(), rows["y"].to_numpy(), rows["weight"].to_numpy(), "log_loss", settings)
    altered = deepcopy(status)
    if mutation == "accepted":
        altered["accepted"] = False
    elif mutation == "saturation":
        altered["starts"][0]["saturation"]["probability_lower"]["rows"] = 0
    elif mutation == "budget":
        altered["starts"][1]["options"]["maxiter"] = 5001
    if mutation:
        with pytest.raises(ValueError):
            audit_training_fit(altered, x, rows, 1e-6, "log_loss", settings, plan, acceptance_controls(settings))
    else:
        assert audit_training_fit(altered, x, rows, 1e-6, "log_loss", settings, plan, acceptance_controls(settings))["starts"] == 3
