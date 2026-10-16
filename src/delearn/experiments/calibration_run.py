"""Read-only frozen inputs, new run only: exploratory post hoc calibration analysis."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import polars as pl

from delearn.experiments.calibration import PROTOCOL, PROTOCOL_SHA256, apply_map, assign_folds, checked_protocol, cross_validated, fit_map, score, score_schema
from delearn.experiments.calibration_export import export_package
from delearn.experiments.evaluation_provenance import historical_run
from delearn.experiments.independent_calibration import recompute
from delearn.repro import ROOT, Run, load_json, save_json, sha256


def preflight(run_id: str, package: Path) -> None:
    if (ROOT / "runs" / run_id).exists():
        raise FileExistsError("Refusing to overwrite an existing run")
    if package.exists():
        raise FileExistsError("Refusing to overwrite an existing package")
    if package.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Recomputation package must be outside the repository")


def load_inputs(fit: Path, test_run: Path, protocol: dict) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    spec = protocol["inputs"]
    paths = {fit / "freeze.json": spec["fit_freeze_sha256"], test_run / "predictions.parquet": spec["test_predictions_sha256"], test_run / "result.json": spec["test_result_sha256"]}
    paths.update({fit / "models" / model / "validation.parquet": expected for model, expected in spec["validation_predictions_sha256"].items()})
    if any(sha256(path) != expected for path, expected in paths.items()):
        raise ValueError("Registered frozen input hash mismatch")
    fit_manifest, test_manifest = historical_run(fit), historical_run(test_run)
    if fit_manifest.experiment != "e1-fit" or test_manifest.experiment != "e1-test":
        raise ValueError("Wrong historical input kinds")
    frozen_result = load_json(test_run / "result.json")
    if frozen_result["decision"]["classification"] != "D" or frozen_result["provenance"]["freeze_sha256"] != spec["fit_freeze_sha256"]:
        raise ValueError("Test result does not bind the registered frozen fit and decision")
    metadata = ["trace_id", "user_id", "split", "delta_days", "y", "session_seen", "session_correct"]
    validation = None
    for model in protocol["models"]:
        table = pl.read_parquet(fit / "models" / model / "validation.parquet").sort("trace_id")
        if validation is None:
            validation = table.select(metadata)
        elif not validation.select(metadata).equals(table.select(metadata)):
            raise ValueError("Frozen validation predictions are misaligned")
        validation = validation.with_columns(table["p"].alias("raw__" + model))
    validation = validation.rename({"trace_id": "trace_row_id", "y": "target"})
    test = pl.read_parquet(test_run / "predictions.parquet").select("source_row_id", "user_id", "split", "delta_days", "y", "session_seen", "session_correct", *protocol["models"])
    test = test.rename({"source_row_id": "trace_row_id", "y": "target", **{m: "raw__" + m for m in protocol["models"]}}).sort("trace_row_id")
    for role, table in (("validation", validation), ("test", test)):
        if table["split"].unique().to_list() != [role] or table["user_id"].n_unique() != spec[role + "_users"] or table["trace_row_id"].n_unique() != table.height:
            raise ValueError("Frozen partition identity check failed")
        if role == "validation" and table.height != spec["validation_rows"]:
            raise ValueError("Frozen validation row count differs")
        y = (table["session_correct"] / table["session_seen"]).to_numpy()
        if not np.array_equal(y, table["target"].to_numpy()) or not np.isfinite(y).all() or (table["session_seen"] <= 0).any() or np.any((y < 0) | (y > 1)):
            raise ValueError("Frozen target check failed")
        for model in protocol["models"]:
            p = table["raw__" + model].to_numpy()
            if not np.isfinite(p).all() or np.any((p < 1e-6) | (p > 1 - 1e-6)):
                raise ValueError("Invalid frozen probability")
    if set(validation["user_id"]) & set(test["user_id"]) or set(validation["trace_row_id"]) & set(test["trace_row_id"]):
        raise ValueError("Frozen validation/test isolation failed")
    provenance = {"fit_freeze_sha256": spec["fit_freeze_sha256"], "fit_manifest_sha256": sha256(fit / "manifest.json"), "test_manifest_sha256": sha256(test_run / "manifest.json"), "registered_inputs": spec, "frozen_classification": "D", "input_policy": "Read authenticated saved predictions only; no raw data or HLR fitting required."}
    return validation, test, provenance


def independent_check(path: Path, production: dict, protocol: dict) -> dict:
    names, pairs = score_schema(protocol)
    other = recompute(path, names, pairs, protocol["bootstrap"]["seed"], protocol["bootstrap"]["resamples"])
    errors = {key: float(np.max(np.abs(production[key] - other[key]))) for key in ("levels", "differences", "bootstrap", "points", "ci95")}
    maximum = max(errors.values())
    users_match = np.array_equal(production["users"], other["users"])
    return {"analysis": "post hoc calibration analysis", "exploratory": True, "status": "passed" if maximum <= 1e-12 and users_match else "failed", "maximum_absolute_discrepancy": maximum, "errors": errors, "user_order_matches": users_match, "tolerance": 1e-12, "implementation": "independent_calibration.recompute; scalar logarithms, fsum, separate bootstrap and quantile interpolation"}


def execute(*, run_id: str, fit: Path, test_run: Path, package: Path, salt_file: Path) -> None:
    # Protocol hash and output refusal precede all calibration fitting/scoring.
    protocol = checked_protocol()
    preflight(run_id, package)
    if salt_file.resolve().is_relative_to(ROOT.resolve()) or salt_file.resolve().is_relative_to(package.resolve()):
        raise ValueError("Keep the salt outside the repository and export package")
    salt = salt_file.read_text(encoding="utf-8").strip()
    if len(salt.encode("utf-8")) < 32:
        raise ValueError("Anonymization salt must have at least 32 bytes")
    status = subprocess.check_output(["git", "-c", "core.autocrlf=false", "status", "--porcelain"], cwd=ROOT, text=True)
    if status.strip():
        raise ValueError("Commit analysis code before running the post hoc calibration analysis")
    validation, test, provenance = load_inputs(fit, test_run, protocol)
    command = ["dlab", "e1", "calibrate", "--fit-dir", "<frozen-fit>", "--test-dir", "<frozen-test>", "--package-dir", "<external-package>", "--salt-file", "<external-salt>", "--run", run_id]
    with Run(run_id, "e1-posthoc-calibration", command) as run:
        shutil.copyfile(PROTOCOL, run.path / "preregistration.json")
        save_json(run.path / "provenance.json", {**provenance, "protocol_sha256": PROTOCOL_SHA256, "analysis": protocol["analysis"], "exploratory": True})
        folds = assign_folds(validation["user_id"].to_numpy(), protocol)
        validation = validation.with_columns(pl.Series("validation_fold", folds))
        validation.select("user_id", "validation_fold").unique().sort("user_id").write_parquet(run.path / "folds.parquet")
        package_report = export_package(package, validation, test, protocol, salt)
        # Isolated extra dependency: pandas is a verification tool, not a new model dependency.
        checked = subprocess.run(["uv", "run", "--with", "pandas", "python", "-m", "delearn.experiments.calibration_export", "--check", str(package)], cwd=ROOT, capture_output=True, text=True)
        if checked.returncode:
            raise ValueError("Fresh-process pandas package check failed")
        package_report["pandas_check"] = json.loads(checked.stdout)
        package_report["files"] = {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in package.iterdir() if p.is_file()}
        save_json(run.path / "package_check.json", package_report)
        run.log("Exploratory post hoc calibration analysis: anonymous uncalibrated package and pandas memory check passed")

        cv, fold_fits = cross_validated(validation, protocol)
        cv.write_parquet(run.path / "validation_oof_predictions.parquet")
        save_json(run.path / "fold_calibrators.json", {"analysis": protocol["analysis"], "exploratory": True, "fits": fold_fits})
        cv_summary, cv_arrays = score(cv, protocol)
        cv_summary["role"] = protocol["validation_cv"]["role"]
        save_json(run.path / "validation_cv.json", cv_summary)
        np.savez_compressed(run.path / "validation_bootstrap.npz", **cv_arrays)
        cv_check = independent_check(run.path / "validation_oof_predictions.parquet", cv_arrays, protocol)
        save_json(run.path / "validation_independent_check.json", cv_check)
        if cv_check["status"] != "passed":
            raise ValueError("Independent validation check failed; retain evidence and amend before correction")
        run.log("Primary exploratory validation CV and independent check saved; freezing all-validation calibrators")

        full_fits = []
        for method in protocol["calibrators"]["candidates"]:
            for model in protocol["models"]:
                fitted = fit_map(validation["raw__" + model].to_numpy(), validation["target"].to_numpy(), validation["user_id"].to_numpy(), method, protocol)
                full_fits.append({**fitted, "model": model})
        save_json(run.path / "all_validation_calibrators.json", {"analysis": protocol["analysis"], "exploratory": True, "fits": full_fits})
        for fitted in load_json(run.path / "all_validation_calibrators.json")["fits"]:
            name = fitted["method"] + "__" + fitted["model"]
            test = test.with_columns(pl.Series(name, apply_map(test["raw__" + fitted["model"]].to_numpy(), fitted["method"], fitted["parameter"])))
        test.write_parquet(run.path / "posthoc_test_predictions.parquet")
        test_summary, test_arrays = score(test, protocol)
        test_summary["role"] = protocol["secondary_test"]["role"]
        save_json(run.path / "posthoc_test.json", test_summary)
        np.savez_compressed(run.path / "test_bootstrap.npz", **test_arrays)
        test_check = independent_check(run.path / "posthoc_test_predictions.parquet", test_arrays, protocol)
        save_json(run.path / "test_independent_check.json", test_check)
        if test_check["status"] != "passed":
            raise ValueError("Independent test check failed; retain evidence and amend before correction")
        # Reauthenticate all input bytes after execution; no frozen input was changed.
        load_inputs(fit, test_run, protocol)
        save_json(run.path / "result.json", {"analysis": protocol["analysis"], "exploratory": True, "frozen_classification": "D", "protocol_sha256": PROTOCOL_SHA256, "primary_calibrator": protocol["calibrators"]["primary"], "primary_estimate": "validation_cv.json", "secondary_posthoc_estimate": "posthoc_test.json", "independent_check_maximum_absolute_discrepancy": max(cv_check["maximum_absolute_discrepancy"], test_check["maximum_absolute_discrepancy"]), "independent_checks_passed": True, "frozen_inputs_unchanged": True, "package_check": "package_check.json", "decision_language": protocol["decision_language"], "limitations": [protocol["validation_cv"]["limitation"], protocol["bootstrap"]["limitations"]]})
        run.log("Exploratory post hoc test scoring and independent check passed. Frozen E1 classification D is unchanged.")
