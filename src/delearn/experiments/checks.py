"""Numerical and real-input causality checks, without held-out model scoring."""
from __future__ import annotations

import math

import numpy as np
import polars as pl
from scipy import sparse

from delearn.data.resolution import documented_tag_map
from delearn.knowledge.history import build_history, identity
from delearn.knowledge.hlr import H_MAX, H_MIN, Z_MAX, Z_MIN, Objective, retention, row_loss_gradient


def numerical_checks() -> dict:
    h = np.exp2(np.linspace(-5, 7, 100))
    curve_error = max(float(np.max(np.abs(retention(np.zeros_like(h), h) - 1))), float(np.max(np.abs(retention(h, h) - .5))), float(np.max(np.abs(retention(2 * h, h) - .25))))
    if curve_error > 1e-12:
        raise ValueError("Curve identity tolerance missed")
    rng = np.random.Generator(np.random.PCG64(2718))
    z = rng.uniform(-2, 3, 120)
    delta = np.exp2(z) * rng.uniform(.2, 3, len(z))
    y = rng.uniform(.1, .9, len(z))
    step = 1e-6
    errors = {}
    for loss in ("log_loss", "squared"):
        _, analytic = row_loss_gradient(z, delta, y, loss)
        plus, _ = row_loss_gradient(z + step, delta, y, loss)
        minus, _ = row_loss_gradient(z - step, delta, y, loss)
        finite = (plus - minus) / (2 * step)
        error = float(np.linalg.norm(finite - analytic) / max(1e-12, np.linalg.norm(finite) + np.linalg.norm(analytic)))
        errors[loss] = max(error, float(np.max(np.abs(finite - analytic) / np.maximum(1e-10, np.abs(finite) + np.abs(analytic)))))
        if errors[loss] >= 1e-5:
            raise ValueError("Nonsaturated gradient tolerance missed")
        endpoint_z = np.array([Z_MIN, Z_MAX, Z_MIN - 1, Z_MAX + 1, 0., 0., 0.])
        endpoint_delta = np.array([1., 1., 1., 1., 0., 1e8, 1e-12])
        _, derivative = row_loss_gradient(endpoint_z, endpoint_delta, np.full(7, .5), loss)
        if np.any(derivative != 0):
            raise ValueError("Endpoint/clip derivative is not the defined zero subgradient")
        boundary = np.array([Z_MIN, Z_MAX])
        outside = boundary + np.array([-step, step])
        at, _ = row_loss_gradient(boundary, np.ones(2), np.full(2, .5), loss)
        outward, _ = row_loss_gradient(outside, np.ones(2), np.full(2, .5), loss)
        if not np.array_equal(at, outward):
            raise ValueError("Clipped one-sided endpoint branch differs")
    x = sparse.csr_matrix(np.column_stack([np.ones(32), rng.normal(0, .2, (32, 6))]), dtype=np.float64)
    theta = rng.normal(0, .1, 7)
    objective = Objective(x, rng.uniform(.2, 2., 32), rng.uniform(.1, .9, 32), np.full(32, 1 / 32), .01, batch_rows=7)
    _, analytic = objective(theta)
    finite = np.array([(objective(theta + np.eye(7)[i] * step)[0] - objective(theta - np.eye(7)[i] * step)[0]) / (2 * step) for i in range(7)])
    sparse_error = float(np.linalg.norm(finite - analytic) / (np.linalg.norm(finite) + np.linalg.norm(analytic)))
    if sparse_error >= 1e-5:
        raise ValueError("Sparse regularized objective gradient tolerance missed")
    return {"curve_cases": 100, "curve_max_absolute_error": curve_error, "curve_tolerance": 1e-12, "gradient_cases_per_loss": 120, "gradient_relative_errors": errors, "sparse_gradient_relative_error": sparse_error, "gradient_tolerance_strict": 1e-5, "endpoint_checks": "passed", "time_conversion": "86400 seconds = 1 day"}


def equal_features(a, rows_a, b, rows_b, ids=None) -> None:
    index_b = {row_id: i for i, row_id in enumerate(rows_b["source_row_id"].to_list())}
    for i, row_id in enumerate(rows_a["source_row_id"].to_list()):
        if ids is None or row_id in ids:
            if row_id not in index_b or (a[i] != b[index_b[row_id]]).nnz:
                raise ValueError("Causal feature mutation changed a protected row")


def causality_checks(raw: pl.DataFrame, vocabulary: dict, stored: sparse.csr_matrix | None = None, metadata: pl.DataFrame | None = None) -> dict:
    tags = documented_tag_map()
    x, rows = build_history(raw, vocabulary, tags)
    if stored is not None:
        if metadata is None:
            raise ValueError("Stored feature metadata is required")
        equal_features(x, rows, stored, metadata)
    counts = {"current_label": 0, "future_mutation": 0, "future_deletion": 0, "same_time_label": 0, "user_isolation": 0, "prefix_equivalence": 0, "independent_prefix_rows": 0}
    # Independent per-row recomputation sums raw earlier sessions directly rather
    # than calling the streaming state updater. Vocabulary and tags remain fixed.
    names = vocabulary["names"]
    columns = {name: i for i, name in enumerate(names)}
    source_rows = list(rows.iter_rows(named=True))
    parsed = {r["source_row_id"]: identity(r["learning_language"], r["lexeme_string"], tags) for r in source_rows}
    candidates = sorted(set(np.linspace(0, len(source_rows) - 1, min(200, len(source_rows)), dtype=int)))
    for i in candidates:
        row, current = source_rows[i], parsed[source_rows[i]["source_row_id"]]
        previous = [r for r in source_rows if r["user_id"] == row["user_id"] and r["timestamp"] < row["timestamp"]]
        expected = {0: 1., 1: math.sqrt(1 + row["history_correct"]), 2: math.sqrt(1 + row["history_seen"] - row["history_correct"])}
        if current.lemma_id is not None:
            lemma_rows = [r for r in previous if parsed[r["source_row_id"]].lemma_id == current.lemma_id]
            expected[3] = math.sqrt(1 + sum(r["session_correct"] for r in lemma_rows))
            expected[4] = math.sqrt(1 + sum(r["session_seen"] - r["session_correct"] for r in lemma_rows))
            key = "lemma_indicator|" + current.lemma_id
            if key in columns:
                expected[columns[key]] = 1.
        if current.lexeme_key is not None and "lexeme|" + current.lexeme_key in columns:
            expected[columns["lexeme|" + current.lexeme_key]] = 1.
        for tag in current.tags:
            key = "morph_history_success|" + tag
            if key in columns:
                prior = [r for r in previous if tag in parsed[r["source_row_id"]].tags]
                expected[columns[key]] = math.sqrt(1 + sum(r["session_correct"] for r in prior))
                expected[columns["morph_history_failure|" + tag]] = math.sqrt(1 + sum(r["session_seen"] - r["session_correct"] for r in prior))
                expected[columns["morph_indicator|" + tag]] = 1.
        actual = dict(zip(x[i].indices.tolist(), x[i].data.tolist(), strict=True))
        if expected != actual:
            raise ValueError("Independent strictly-earlier prefix sums disagree")
        counts["independent_prefix_rows"] += 1
    for user in sorted(raw["user_id"].unique().to_list())[:8]:
        user_rows = rows.filter(pl.col("user_id") == user)
        target = user_rows.row(user_rows.height // 2, named=True)
        row_id, timestamp = target["source_row_id"], target["timestamp"]
        changed = raw.with_columns(pl.when(pl.col("source_row_id") == row_id).then(pl.col("session_seen") - pl.col("session_correct")).otherwise(pl.col("session_correct")).alias("session_correct"))
        a, b = build_history(changed, vocabulary, tags)
        protected = set(rows.filter((pl.col("user_id") != user) | (pl.col("timestamp") <= timestamp))["source_row_id"].to_list())
        equal_features(x, rows, a, b, protected)
        counts["current_label"] += 1
        counts["same_time_label"] += 1
        changed = raw.with_columns(pl.when((pl.col("user_id") == user) & (pl.col("timestamp") > timestamp)).then(pl.col("session_seen") - pl.col("session_correct")).otherwise(pl.col("session_correct")).alias("session_correct"))
        a, b = build_history(changed, vocabulary, tags)
        equal_features(x, rows, a, b, protected)
        counts["future_mutation"] += 1
        prefix = raw.filter((pl.col("user_id") != user) | (pl.col("timestamp") <= timestamp))
        a, b = build_history(prefix, vocabulary, tags)
        equal_features(x, rows, a, b, protected)
        counts["future_deletion"] += 1
        counts["prefix_equivalence"] += 1
        changed = raw.with_columns(pl.when(pl.col("user_id") != user).then(pl.col("session_seen") - pl.col("session_correct")).otherwise(pl.col("session_correct")).alias("session_correct"))
        a, b = build_history(changed, vocabulary, tags)
        equal_features(x, rows, a, b, set(user_rows["source_row_id"].to_list()))
        counts["user_isolation"] += 1
    shuffled, shuffled_rows = build_history(raw.reverse(), vocabulary, tags)
    equal_features(x, rows, shuffled, shuffled_rows)
    return {"status": "passed", "rows": rows.height, "users": rows["user_id"].n_unique(), "checks": counts, "same_time_permutation": "passed", "maximum_feature_difference": 0., "test_scores": "not_run"}
