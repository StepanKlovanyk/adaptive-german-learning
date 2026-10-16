"""Independent verification from saved outputs and original raw selectors."""
from __future__ import annotations

import csv
import gzip
import math
import random
from pathlib import Path

import numpy as np
import polars as pl

from delearn.data.resolution import documented_tag_map
from delearn.reference.metrics import diagnostics, serialized_diagnostics
from delearn.reference.porting import verify_port
from delearn.repro import ROOT, load_json, sha256, verify_run
from delearn.verify import verify_resources


def verify_resolution(path: Path) -> dict:
    m = verify_run(path)
    if m.experiment != "e1-audit-resolution":
        raise ValueError("Not an audit-resolution run")
    r = load_json(path / "resolution.json")
    findings = load_json(path / "findings.json")
    if findings["approved_by"] != "maintainer" or findings["model_claims_status"] != "unblocked":
        raise ValueError("Audit decision is not approved")
    source = ROOT / "runs" / r["audit_run"]
    if sha256(source / "audit.json") != r["original_audit_sha256"]:
        raise ValueError("Original audit changed")
    pairs = pl.read_parquet(path / "inconsistent_pairs.parquet")
    expected = pl.read_parquet(source / "history_inconsistencies.parquet").select("user_id", "lexeme_id").unique().sort("user_id", "lexeme_id")
    if not pairs.equals(expected) or sha256(path / "inconsistent_pairs.parquet") != r["sensitivity"]["pairs_sha256"]:
        raise ValueError("Sensitivity pair mask changed")
    german = pl.read_parquet(source / "german.parquet")
    excluded = german.join(expected, on=["user_id", "lexeme_id"], how="semi").sort("source_row_id").select("source_row_id", "user_id", "lexeme_id")
    if not excluded.equals(pl.read_parquet(path / "sensitivity_rows.parquet")):
        raise ValueError("Sensitivity excludes something other than complete flagged pairs")
    tags = documented_tag_map()
    from delearn.data.duolingo import parse_lexeme
    unmapped_rows = sum(row["len"] for row in german.group_by("lexeme_string").len().iter_rows(named=True) if parse_lexeme(row["lexeme_string"], tags).unmapped_tags)
    if unmapped_rows != r["tag_coverage"]["still_unmapped_rows"]:
        raise ValueError("Revised tag coverage differs")
    return {"model_claims_status": "unblocked", "tag_coverage": r["tag_coverage"], "sensitivity": r["sensitivity"]}


def verify_reference(path: Path) -> dict:
    manifest = verify_run(path)
    if manifest.experiment != "e1-reference":
        raise ValueError("Not a reference reproduction run")
    verify_port()
    resources = verify_resources()
    report = load_json(path / "metrics.json")
    n, n_train, n_test = report["raw_rows"], report["train_rows"], report["test_rows"]
    if not report["full"] or (n, n_train, n_test) != (12854226, 11568803, 1285423) or report["excluded_rows"] != 0:
        raise ValueError("Not a complete original-order positional reference split")
    if report["runtime"]["label"] != "source-port reproduction, cross-runtime parity unverified":
        raise ValueError("Runtime label does not match the available validation")
    if list(report["results"]) != ["1729", "2718", "31415"]:
        # JSON object key order is immaterial; the registered family is not.
        if set(report["results"]) != {"1729", "2718", "31415"}:
            raise ValueError("Missing registered reference seeds")
    parity = ROOT / "runs" / report["parity_run"]
    if sha256(parity / "parity.json") != report["parity_report_sha256"]:
        raise ValueError("Parity evidence differs")
    check = load_json(parity / "parity.json")
    if check["packed_per_update_max_absolute_error"] > 1e-10 or check["packed_rows_checked"] < 100000:
        raise ValueError("Packed representation parity is insufficient")
    rng = np.random.Generator(np.random.PCG64(1729))
    sample_ids = {n_train, n - 1} | set(map(int, rng.integers(n_train, n, size=1022)))
    raw_rows = {}
    with gzip.open(ROOT / "data/raw/duolingo/learning_traces.13m.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        for row_id, row in enumerate(reader):
            if row_id in sample_ids:
                raw_rows[row_id] = row
    if set(raw_rows) != sample_ids:
        raise ValueError("Raw input lacks selected test rows")
    summaries = {}
    for seed in (1729, 2718, 31415):
        out = path / f"seed-{seed}"
        result = report["results"][str(seed)]
        table = pl.read_parquet(out / "predictions.parquet")
        if table.height != n_test or not np.array_equal(table["trace_id"].to_numpy(), np.arange(n_train, n, dtype=np.int64)):
            raise ValueError("Saved test rows do not equal the original positional tail")
        if table["split"].unique().to_list() != ["reference_test"]:
            raise ValueError("Reference output is mixed with another experiment")
        if not table["source_manifest_sha256"].eq(sha256(ROOT / "fixtures/manifests/duolingo.json")).all():
            raise ValueError("Prediction source provenance differs")
        y, p, h, hh = [table[c].to_numpy() for c in ("y", "p", "target_half_life", "half_life")]
        independent = diagnostics(y, p, h, hh)
        errors = {key: abs(independent[key] - result[key]) for key in ("mae", "reference_cor_raw_p", "reference_cor_raw_h")}
        if max(errors.values()) > 1e-10:
            raise ValueError("Independent full prediction metrics disagree")
        legacy = pl.read_csv(out / "reference.preds", separator="\t")
        if legacy.height != n_test:
            raise ValueError("Four-decimal output is incomplete")
        serialized = serialized_diagnostics(*[legacy[c].to_numpy() for c in ("p", "pp", "h", "hh")])
        for key in ("serialized_mae", "r_recipe_session_auc", "serialized_spearman_h"):
            if abs(serialized[key] - result[key]) > 1e-10:
                raise ValueError("Serialized output diagnostics disagree")
        order = np.load(out / "training_permutation.npy", mmap_mode="r", allow_pickle=False)
        regenerated = np.arange(n_train, dtype="<u8")
        random.Random(seed).shuffle(regenerated)
        if not np.array_equal(order, regenerated) or sha256(out / "training_permutation.npy") != result["training_permutation_sha256"]:
            raise ValueError("Training permutation is not reproducible")
        del regenerated, order
        counts = load_json(out / "feature_counts.json")
        if any(counts[k] != n_train for k in ("right", "wrong", "bias")) or result["training_updates"] != n_train or result["training_passes"] != 1:
            raise ValueError("Training pass or learning-rate counters differ")
        fitted = load_json(out / "fitted_weights.json")
        weights = load_json(out / "weights.json")
        if sha256(out / "fitted_weights.json") != result["fitted_weights_sha256"] or any(weights[k] != v for k, v in fitted.items()):
            raise ValueError("Fitted coefficients changed during evaluation")
        sampled = table.filter(pl.col("trace_id").is_in(sorted(sample_ids)))
        maximum_prediction_error = 0.
        for row in sampled.iter_rows(named=True):
            raw = raw_rows[row["trace_id"]]
            for key in ("user_id", "lexeme_id", "lexeme_string", "learning_language", "ui_language"):
                if raw[key] != row[key]:
                    raise ValueError("Saved raw test identity differs")
            t = float(raw["delta"]) / 86400
            right = int(raw["history_correct"])
            wrong = int(raw["history_seen"]) - right
            fv = [("right", math.sqrt(1 + right)), ("wrong", math.sqrt(1 + wrong)), ("bias", 1.), (raw["learning_language"] + ":" + raw["lexeme_string"], 1.)]
            dp = 0
            for key, value in fv:
                dp += weights[key] * value
            try:
                half_life = min(max(2. ** dp, 15 / 1440), 274.)
            except OverflowError:
                half_life = 274.
            probability = min(max(2. ** (-t / half_life), .0001), .9999)
            target = min(max(float(raw["p_recall"]), .0001), .9999)
            target_h = min(max(-t / math.log(target, 2), 15 / 1440), 274.)
            if row["y"] != target or row["target_half_life"] != target_h or row["delta_days"] != t:
                raise ValueError("Saved reference targets or time conversion differ from raw input")
            maximum_prediction_error = max(maximum_prediction_error, abs(probability - row["p"]), abs(half_life - row["half_life"]))
        if maximum_prediction_error > 1e-10:
            raise ValueError("Independent raw-source prediction check failed")
        if not .12 <= independent["mae"] <= .14:
            raise ValueError("MAE requires investigation; no tuning permitted")
        summaries[str(seed)] = {**independent, **serialized, "metric_max_absolute_error": max(errors.values()), "raw_prediction_checks": len(sampled), "raw_prediction_max_absolute_error": maximum_prediction_error, "permutation": "regenerated and identical", "training_updates": n_train}
    return {"source": resources, "full": True, "raw_rows": n, "train_rows": n_train, "test_rows": n_test, "runtime": report["runtime"], "seeds": summaries, "german_models": "not_run"}
