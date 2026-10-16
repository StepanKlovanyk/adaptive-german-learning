"""Registered German model selection on validation users, never test scoring."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse

from delearn.experiments.checks import causality_checks, numerical_checks
from delearn.experiments.features import checked_run_id, load_feature_split, verify_original_outputs
from delearn.knowledge.artifacts import ModelArtifact
from delearn.knowledge.fitting import acceptance_controls, make_start_plan, multistart_fit, saturation
from delearn.knowledge.history import family_indices
from delearn.knowledge.hlr import EPS, H_MAX, H_MIN, Objective, log_losses, predict_z, retention
from delearn.reference.runner import Measurement
from delearn.repro import ROOT, Run, digest, load_json, save_json, sha256, verify_run

TRAINABLE = ("hlr_counts", "hlr_lex", "hlr_lemma_history", "hlr_morph_history", "hlr_history", "hlr_global_indicators")


def select_regularization(candidates: list[dict], tolerance: float = 1e-6) -> dict:
    if not candidates or any(not np.isfinite(c["selection_loss"]) for c in candidates):
        raise ValueError("Selection needs finite validation results")
    minimum = min(c["selection_loss"] for c in candidates)
    return max((c for c in candidates if c["selection_loss"] <= minimum + tolerance), key=lambda c: c["regularization"])


def selection_boundary(regularization: float, grid: list[float]) -> dict:
    if not grid or grid != sorted(set(grid)) or regularization not in grid:
        raise ValueError("Boundary reporting requires a selected member of the ordered registered grid")
    edge = "lower" if regularization == grid[0] else "upper" if regularization == grid[-1] else "interior"
    return {"is_boundary_selection": edge != "interior", "edge": edge, "selected_lambda": regularization, "smallest_registered_lambda": grid[0], "largest_registered_lambda": grid[-1], "registered_grid": grid, "grid_extended": False}


def optimize(x, rows, regularization: float, loss: str, settings: dict, *, start_plan: dict | None = None) -> tuple[np.ndarray, dict]:
    if "split" in rows.columns and "test" in rows["split"].unique().to_list():
        raise PermissionError("Optimizer cannot access the test split")
    return multistart_fit(x, rows["delta_days"].to_numpy(), rows["y"].to_numpy(), rows["weight"].to_numpy(), regularization, loss, settings, start_plan)


def row_feature_hashes(x: sparse.csr_matrix) -> list[str]:
    result = []
    for i in range(x.shape[0]):
        a, b = x.indptr[i:i + 2]
        result.append(hashlib.sha256(x.indices[a:b].astype("<i4", copy=False).tobytes() + x.data[a:b].astype("<f8", copy=False).tobytes()).hexdigest())
    return result


def predictions(model: str, coefficients: np.ndarray, x: sparse.csr_matrix | None, rows: pl.DataFrame) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    if rows["split"].unique().to_list() != ["validation"]:
        raise PermissionError("Fitting can only produce validation predictions")
    if model == "constant":
        raw = np.full(rows.height, coefficients[0])
        return np.clip(raw, EPS, 1 - EPS), None, raw
    if model == "leitner":
        exponent = (2 * rows["history_correct"] - rows["history_seen"]).to_numpy()
        half_life = np.exp2(np.clip(exponent, np.log2(H_MIN), np.log2(H_MAX)))
        raw = retention(rows["delta_days"].to_numpy(), half_life)
        return np.clip(raw, EPS, 1 - EPS), half_life, raw
    if x is None:
        raise ValueError("Trainable model requires its frozen feature matrix")
    return predict_z(np.asarray(x @ coefficients), rows["delta_days"].to_numpy())


def save_predictions(path: Path, run: Run, model: str, coefficients, x, rows, feature_hashes, loss: str) -> dict:
    p, h, raw = predictions(model, coefficients, x, rows)
    y, w = rows["y"].to_numpy(), rows["weight"].to_numpy()
    ll = float(np.dot(w, log_losses(y, p)))
    squared = float(np.dot(w, (y - p) ** 2))
    table = rows.select("source_row_id", "user_id", "timestamp", "lexeme_id", "lemma_id", "split", "y", "session_seen", "session_correct", "weight", "delta_days", "history_age_days", "oov", "missing_surface", "unknown_lemma", "missing_pos").rename({"source_row_id": "trace_id"}).with_columns(
        pl.lit(run.run_id).alias("run_id"), pl.lit(model).alias("model_id"),
        pl.lit(sha256(ROOT / "fixtures/manifests/duolingo.json")).alias("source_manifest_sha256"),
        pl.Series("p", p), pl.Series("retention_raw", raw), pl.Series("feature_hash", feature_hashes, dtype=pl.String),
        pl.lit(None, dtype=pl.Float64).alias("half_life") if h is None else pl.Series("half_life", h),
    )
    table.write_parquet(path)
    return {"validation_log_loss": ll, "validation_squared_loss": squared, "validation_mae": float(np.dot(w, np.abs(y - p))), "selection_loss": squared if loss == "squared" else ll, "users": rows["user_id"].n_unique(), "rows": rows.height}


def model_artifact(run: Run, directory: Path, model: str, coefficients: np.ndarray, indices: np.ndarray, vocabulary: dict, data_directory: Path, regularization: float | None, loss: str, status: dict, selected: bool) -> dict:
    directory.mkdir(parents=True, exist_ok=False)
    np.save(directory / "coefficients.npy", coefficients, allow_pickle=False)
    np.save(directory / "feature_indices.npy", indices, allow_pickle=False)
    artifact = {"schema_version": "1.0", "id": run.run_id + ":" + directory.relative_to(run.path).as_posix(), "model_kind": model if model in {"constant", "leitner"} else "modern_hlr", "model_id": model, "coefficient_count": int(coefficients.size), "coefficients_file": "coefficients.npy", "coefficients_sha256": sha256(directory / "coefficients.npy"), "feature_indices_file": "feature_indices.npy", "feature_indices_sha256": sha256(directory / "feature_indices.npy"), "feature_names": [vocabulary["names"][int(i)] for i in indices], "feature_vocab_sha256": sha256(data_directory / "vocabulary.json"), "split_sha256": sha256(data_directory / "users.parquet"), "training_rows_sha256": sha256(data_directory / "train/rows.parquet"), "training_config_sha256": digest(run.cfg), "data_manifest_sha256": sha256(ROOT / "fixtures/manifests/duolingo.json"), "regularization": regularization, "fitting_loss": loss, "optimizer": status, "selected_on_validation": selected, "parameter_origin": "analytic_training_mean" if model == "constant" else "fixed_registered_proxy" if model == "leitner" else "original_training_users_only", "created_at": datetime.now(timezone.utc)}
    validated = ModelArtifact.model_validate(artifact).model_dump(mode="json")
    save_json(directory / "model.json", validated)
    return validated


def fit(run: Run, data_run: str, config_path: str) -> None:
    if config_path.replace("\\", "/") != "configs/e1.yaml":
        raise ValueError("Only the registered repository-relative fit configuration is supported")
    directory = checked_run_id(data_run)
    m = verify_run(directory)
    if m.experiment != "e1-german-data":
        raise ValueError("Not a frozen German feature run")
    run.split_hashes = [sha256(directory / "users.parquet")]
    feature_manifest = load_json(directory / "features.json")
    for name, expected in feature_manifest["files"].items():
        if sha256(directory / name) != expected:
            raise ValueError("Frozen features changed")
    protocol = load_json(run.path / "preregistration.json")
    if protocol["fit"]["lambda_grid"] != [1e-6, 1e-4, .01, 1.] or protocol["fit"]["max_iterations"] != 5000 or run.cfg["fit"]["max_iterations"] != 5000:
        raise ValueError("Unregistered fitting grid or iteration budget")
    if protocol["optimizer_amendments"][-1]["starts"] != run.cfg["fit"]["starts"]:
        raise ValueError("Registered multistart amendment and configuration differ")
    vocabulary = load_json(directory / "vocabulary.json")
    with Measurement() as measurement:
        numeric = numerical_checks()
        save_json(run.path / "numerical_checks.json", numeric)
        train_x, training = load_feature_split(directory, "train")
        validation_x, validation = load_feature_split(directory, "validation")
        if set(training["user_id"]) & set(validation["user_id"]):
            raise ValueError("Training/validation users overlap")
        sample = pl.read_parquet(directory / "causality_sample.parquet")
        causality = causality_checks(sample, vocabulary)
        save_json(run.path / "causality_checks.json", causality)
        from delearn.experiments.feature_diagnostics import feature_diagnostics
        representations = feature_diagnostics(train_x, training, vocabulary, protocol["models"] + protocol["sensitivity_models"])
        save_json(run.path / "feature_diagnostics.json", representations)
        settings = run.cfg["fit"]
        gate = acceptance_controls(settings)
        save_json(run.path / "fit_acceptance.json", gate)
        if not gate["passed"]:
            raise RuntimeError("Plateau or identifiable-data recovery acceptance control failed")
        start_plans = {loss: make_start_plan(training["delta_days"].to_numpy(), training["y"].to_numpy(), training["weight"].to_numpy(), loss, settings) for loss in ("log_loss", "squared")}
        save_json(run.path / "start_plans.json", start_plans)
        from delearn.experiments.controls import development_controls
        controls = development_controls(train_x, training, validation_x, validation, vocabulary, run.cfg["fit"])
        save_json(run.path / "development_checks.json", controls)
        run.log(f"Development-only shuffled-target control: {controls['shuffled_targets']['results']}")
        summaries, failures = {}, []
        all_models = protocol["models"] + protocol["sensitivity_models"]
        constant = float(np.dot(training["weight"].to_numpy(), training["y"].to_numpy()))
        settings = run.cfg["fit"]
        for model in all_models:
            loss = "squared" if model.endswith("_squared") else "log_loss"
            if model in {"constant", "leitner"}:
                coefficients = np.array([constant], dtype=np.float64) if model == "constant" else np.empty(0, dtype=np.float64)
                status = {"success": True, "status": "analytic" if model == "constant" else "not_fitted", "iterations": 0, "parameter": constant if model == "constant" else None}
                out = run.path / "models" / model
                indices = np.empty(0, dtype=np.int32)
                model_artifact(run, out, model, coefficients, indices, vocabulary, directory, None, loss, status, True)
                metrics = save_predictions(out / "validation.parquet", run, model, coefficients, None, validation, [digest({"baseline": model})] * validation.height, loss)
                if model == "leitner":
                    baseline_clips = saturation((2 * training["history_correct"] - training["history_seen"]).to_numpy().astype(np.float64), training["delta_days"].to_numpy(), training["weight"].to_numpy())
                else:
                    zero = {"rows": 0, "fraction": 0., "user_weight": 0.}
                    baseline_clips = {"probability_lower": zero if constant > EPS else {"rows": training.height, "fraction": 1., "user_weight": 1.}, "probability_upper": zero if constant < 1 - EPS else {"rows": training.height, "fraction": 1., "user_weight": 1.}, "half_life_lower": None, "half_life_upper": None}
                summaries[model] = {**metrics, "regularization": None, "optimizer": status, "training_saturation": baseline_clips, "boundary_selection": None, "grid_evaluations": 0, "refit": "not_applicable"}
                run.log(f"Validation baseline {model}: {summaries[model]}")
                continue
            indices = family_indices(vocabulary, model)
            tx, vx = train_x[:, indices].tocsr(), validation_x[:, indices].tocsr()
            hashes = row_feature_hashes(vx)
            candidates = []
            for regularization in protocol["fit"]["lambda_grid"]:
                with Measurement() as timing:
                    coefficients, status = optimize(tx, training, regularization, loss, settings, start_plan=start_plans[loss])
                    out = run.path / "candidates" / model / f"lambda-{regularization:g}"
                    model_artifact(run, out, model, coefficients, indices, vocabulary, directory, regularization, loss, status, False)
                    metrics = save_predictions(out / "validation.parquet", run, model, coefficients, vx, validation, hashes, loss)
                candidate = {**metrics, "regularization": regularization, "optimizer": status, "resources": timing.report(), "artifact": out.relative_to(run.path).as_posix()}
                candidates.append(candidate)
                save_json(out / "metrics.json", candidate)
                run.log(f"Validation candidate {model} lambda={regularization:g}: LL={metrics['validation_log_loss']:.12f}, selection={metrics['selection_loss']:.12f}, iterations={status['iterations']}, converged={status['success']}, accepted={status['accepted']}, start={status['selected_start']}")
                if not status["accepted"]:
                    failures.append({"model": model, "regularization": regularization, "optimizer": status})
            chosen = select_regularization(candidates)
            coefficients, status = optimize(tx, training, chosen["regularization"], loss, settings, start_plan=start_plans[loss])
            out = run.path / "models" / model
            model_artifact(run, out, model, coefficients, indices, vocabulary, directory, chosen["regularization"], loss, status, True)
            metrics = save_predictions(out / "validation.parquet", run, model, coefficients, vx, validation, hashes, loss)
            original = np.load(run.path / chosen["artifact"] / "coefficients.npy", allow_pickle=False)
            if not np.array_equal(coefficients, original):
                raise ValueError("Deterministic selected training-only refit differs from candidate")
            if not status["accepted"]:
                failures.append({"model": model, "refit": True, "optimizer": status})
            summaries[model] = {**metrics, "regularization": chosen["regularization"], "boundary_selection": selection_boundary(chosen["regularization"], protocol["fit"]["lambda_grid"]), "optimizer": status, "grid_evaluations": 4, "candidates": candidates, "refit": "training only; identical to selected candidate", "features": len(indices)}
            run.log(f"Selected {model}: lambda={chosen['regularization']:g}, validation LL={metrics['validation_log_loss']:.12f}, grid position={summaries[model]['boundary_selection']['edge']}")
        from delearn.experiments.validation_diagnostics import validation_loss_report
        validation_diagnostic = validation_loss_report(run.path, all_models)
        save_json(run.path / "validation_diagnostics.json", validation_diagnostic)
    summary = {"data_run": data_run, "registered_lambda_grid": protocol["fit"]["lambda_grid"], "smallest_registered_lambda": min(protocol["fit"]["lambda_grid"]), "grid_extended": False, "validation_diagnostics_sha256": sha256(run.path / "validation_diagnostics.json"), "feature_diagnostics_sha256": sha256(run.path / "feature_diagnostics.json"), "feature_manifest_sha256": sha256(directory / "features.json"), "models": summaries, "optimizer_failures": failures, "ready_for_independent_review": not failures, "test_predictions": "not_run", "test_scores": "not_run", "decision_classification": "not_run", "resources": measurement.report()}
    save_json(run.path / "selection.json", summary)
    freeze_fit(run, directory, all_models, not failures)
    if failures:
        raise RuntimeError("Optimizer convergence or fit acceptance blocked; no test scoring is permitted")


def freeze_fit(run: Run, data: Path, models: list[str], ready: bool) -> None:
    def record(path: Path) -> dict:
        return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path), "bytes": path.stat().st_size}
    data_manifest = load_json(data / "features.json")
    resolution = checked_run_id(data_manifest["resolution_run"])
    freeze = {"schema_version": "1.0", "run_id": run.run_id, "created_at": datetime.now(timezone.utc).isoformat(), "test_scores_opened": False, "test_prediction_count": 0, "ready_for_independent_review": ready, "review_status": "pending; test scoring not implemented by this workflow", "data": [record(ROOT / "fixtures/manifests/duolingo.json"), record(ROOT / "data/raw/duolingo/learning_traces.13m.csv.gz")], "reference_code": [record(ROOT / "fixtures/manifests/hlr_reference.json"), *[record(p) for p in sorted((ROOT / "vendor/hlr_reference").iterdir()) if p.is_file()]], "features": [record(data / "features.json"), record(data / "vocabulary.json"), record(ROOT / "configs/duolingo-tags-v2.json"), *[record(data / name / "features.npz") for name in ("train", "validation", "test")], *[record(data / name / "rows.parquet") for name in ("train", "validation", "test")]], "split": [record(data / "users.parquet")], "environment": [record(run.path / "environment.json"), record(ROOT / "uv.lock")], "fitted_models": {model: [record(run.path / "models" / model / name) for name in ("model.json", "coefficients.npy", "feature_indices.npy")] for model in models}, "protocol": [record(run.path / "preregistration.json")], "configuration": [record(run.path / "config.resolved.yaml")], "code": [record(run.path / "source_inventory.json")], "acceptance_controls": [record(run.path / "fit_acceptance.json"), record(run.path / "start_plans.json")], "reporting": [record(run.path / "feature_diagnostics.json"), record(run.path / "validation_diagnostics.json")], "sensitivity_mask": [record(resolution / "inconsistent_pairs.parquet"), record(resolution / "sensitivity_rows.parquet")]}
    save_json(run.path / "freeze.json", freeze)
    run.log(f"Pre-test freeze SHA-256: {sha256(run.path / 'freeze.json')}; test scores unopened")
