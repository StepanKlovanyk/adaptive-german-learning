"""Uncalibrated-only anonymous export for the post hoc calibration analysis."""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import threading
import time

import polars as pl
import psutil


def export_package(directory: Path, validation: pl.DataFrame, test: pl.DataFrame, protocol: dict, salt: str) -> dict:
    if len(salt.encode("utf-8")) < 32:
        raise ValueError("Anonymization salt must have at least 32 bytes")
    directory.mkdir(parents=True, exist_ok=False)
    mapping = {u: hashlib.sha256((salt + "|" + u).encode("utf-8")).hexdigest() for u in set(validation["user_id"]) | set(test["user_id"])}
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Anonymous identity collision")
    columns = protocol["export"]["columns"]
    parts, ordered_users = [], {}
    for split, table in (("validation", validation), ("test", test)):
        ordered_users[split] = [mapping[u] for u in sorted(set(table["user_id"]))]
        part = table.with_columns(pl.Series("user_hash", [mapping[u] for u in table["user_id"]]), pl.lit(split).alias("split"))
        if "validation_fold" not in part.columns:
            part = part.with_columns(pl.lit(-1, dtype=pl.Int64).alias("validation_fold"))
        part = part.rename({"raw__" + m: "p_" + m for m in protocol["models"]}).select(columns)
        parts.append(part)
    exported = pl.concat(parts, how="vertical").sort("split", "trace_row_id")
    parquet = any(importlib.util.find_spec(name) is not None for name in ("pyarrow", "fastparquet"))
    filename = "predictions.parquet" if parquet else "predictions.csv.gz"
    if parquet:
        exported.write_parquet(directory / filename)
    else:
        with gzip.GzipFile(filename=str(directory / filename), mode="wb", mtime=0) as stream:
            exported.write_csv(stream)
    readme = """# Post hoc calibration analysis: independent recomputation inputs

Exploratory only. This package contains **uncalibrated predictions only**; no
calibrated predictions, fitted calibrator parameters or calibrated results.
The frozen E1 classification remains **D**, and the test split has been seen.
The primary exploratory estimate is ten-fold user-grouped validation CV;
all-validation calibration applied to test is secondary and post hoc.

## Columns

- `trace_row_id`: original source-row identity, not a newly grouped observation.
- `user_hash`: salted SHA-256 pseudonym; original IDs and salt are withheld.
- `split`: validation or test. No training users or data are included.
- `delta_days`: original lag in days (seconds divided once by 86400).
- `target`: session_correct/session_seen, not rounded source recall.
- `session_seen`: positive integer count in this session; not a loss weight.
- `validation_fold`: registered fold 0 through 9; -1 for test. All rows of one
  validation user share a fold. This preserves original hash-based assignment
  without disclosing original identifiers.
- `p_<model>`: uncalibrated float64 probability for each of the eight frozen
  models, including the original training-only constant and Leitner.

## Losses, calibration and bootstrap

For each row use `-target*log(p)-(1-target)*log1p(-p)`; average rows within
user, then users equally. MAE follows the same averaging. Calibrator fitting
uses these equal-user row weights on calibration-training users only.
Temperature (one positive inverse-temperature parameter, no intercept) is the
registered primary map; the one-parameter half-life power is the fixed
alternative. Clip inputs and outputs to [1e-6,1-1e-6]. Full optimizer, acceptance,
fold and metric definitions are reproduced verbatim below. Never select a
candidate from observed results. For CV fit each map on nine folds and predict
the tenth. For secondary test freeze maps fitted on all validation users first.

Resample U users uniformly with replacement, U draws per replicate, 5,000
replicates with NumPy Generator(PCG64(860281)). Restart the generator per split;
use identical indices for every model, metric and contrast. Use the anonymous
user ordering below, corresponding to ascending original user IDs, **not**
lexicographic user_hash ordering. Compute means of per-user values or paired
per-user differences. Take linear-interpolated percentiles at .025 and .975.
Do not refit calibrators in bootstrap replicates. Intervals are conditional on
the fit, selected validation panel, fixed folds and empirical user support;
they do not include HLR selection or full calibrator fitting uncertainty.
ECE is descriptive only: ten fixed bins, equal-user row weights, no CI.
Validation was used for HLR hyperparameter selection; CV does not remove that
prior selection bias. The test split is not new confirmatory evidence.

## Frozen decision rule and original test context

Invalid causal/isolation/count/numerical/reproducibility/independent checks imply
A. Otherwise hlr_lex must beat both original constant and Leitner with strictly
negative upper paired-user 95% log-loss bounds; failure implies D. Only if that
guardrail holds does a strictly negative upper bound for hlr_history - hlr_lex
imply B; otherwise C (strictly positive lower bound means the extension is worse).
Post hoc calibration cannot change this original decision or authorize deployment.

Original, uncalibrated test summary (rounded): hlr_lex - constant log-loss
+0.252 [ +0.231, +0.274 ]; hlr_lex - Leitner -1.148;
hlr_history - hlr_lex -0.018 [ -0.021, -0.016 ].
MAE: constant 0.166, hlr_lex 0.151. Trial-mass AUC: constant 0.500,
hlr_lex 0.558. These are original context, not calibrated outcomes.

## Loading and size

For CSV use `pandas.read_csv('predictions.csv.gz', float_precision='round_trip')`.
For Parquet use `pandas.read_parquet('predictions.parquet')` with a parquet engine.
All rows fit in less than 2 GB RAM; a fresh-process pandas load and peak resident
memory check is recorded separately in the analysis run, not as results here.
The whole package must be less than 100 MB (decimal).

Data source: Duolingo learning traces, Settles and Meeder (2016), Harvard
Dataverse DOI 10.7910/DVN/N8XJME, CC BY-NC 4.0. Noncommercial research only;
pseudonymization is not a guarantee against linkage using other trace metadata.

## Registered protocol

```json
"""
    readme += json.dumps(protocol, indent=2, ensure_ascii=False) + "\n```\n\n## Bootstrap user order\n\n```json\n"
    readme += json.dumps(ordered_users, indent=2) + "\n```\n"
    (directory / "README.md").write_text(readme, encoding="utf-8")
    size = sum(p.stat().st_size for p in directory.iterdir())
    if size >= 100_000_000:
        raise ValueError("Recomputation package exceeds size limit")
    return {"analysis": "post hoc calibration analysis", "exploratory": True, "filename": filename, "rows": exported.height, "size_bytes": size, "columns": columns, "calibrated_results_included": False}


def check_pandas(directory: Path) -> dict:
    """Run in a fresh interpreter with pandas available, without changing the lock."""
    process = psutil.Process()
    peak, stop = [process.memory_info().rss], threading.Event()

    def sample():
        while not stop.wait(.005):
            peak[0] = max(peak[0], process.memory_info().rss)

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    try:
        import pandas as pd
        start = time.perf_counter()
        path = directory / "predictions.parquet"
        frame = pd.read_parquet(path) if path.exists() else pd.read_csv(directory / "predictions.csv.gz", float_precision="round_trip")
        info = process.memory_info()
        peak[0] = max(peak[0], info.rss, getattr(info, "peak_wset", 0))
        if peak[0] >= 2_000_000_000:
            raise ValueError("Pandas package load exceeds memory limit")
        if frame.isna().any().any() or not frame["user_hash"].str.fullmatch("[a-f0-9]{64}").all():
            raise ValueError("Package schema validation failed")
        # Verify actual float64 round trip, not merely that parsing completed.
        expected = pl.read_parquet(path) if path.exists() else pl.read_csv(directory / "predictions.csv.gz")
        for name in expected.columns:
            if expected[name].dtype == pl.Float64 and not (expected[name].to_numpy() == frame[name].to_numpy()).all():
                raise ValueError("Package float round trip failed")
        return {"analysis": "post hoc calibration analysis", "exploratory": True, "status": "passed", "pandas_version": pd.__version__, "rows": len(frame), "columns": frame.columns.tolist(), "dataframe_bytes_deep": int(frame.memory_usage(deep=True).sum()), "peak_rss_bytes": peak[0], "load_seconds": time.perf_counter() - start, "memory_limit_bytes": 2_000_000_000, "float_round_trip": True}
    finally:
        stop.set()
        monitor.join()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Check uncalibrated post hoc calibration analysis export in pandas")
    parser.add_argument("--check", type=Path, required=True)
    print(json.dumps(check_pandas(parser.parse_args().check)))
