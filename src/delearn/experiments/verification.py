"""Saved-fit verification: raw prefix checks and independently averaged losses."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse

from delearn.data.resolution import documented_tag_map
from delearn.experiments.checks import causality_checks, numerical_checks
from delearn.experiments.features import checked_run_id, load_feature_split, verify_original_outputs
from delearn.experiments.fit_audit import audit_training_fit
from delearn.knowledge.artifacts import ModelArtifact
from delearn.knowledge.fitting import acceptance_controls, make_start_plan
from delearn.knowledge.history import family_indices, fit_vocabulary
from delearn.repro import ROOT, digest, load_json, sha256, verify_run


def verify_freeze(path: Path, protocol: dict, *, allow_blocked: bool = False) -> dict:
    freeze = load_json(path / "freeze.json")
    required = set(protocol["freeze_contract"]["required_before_first_test_score"])
    if not required <= set(freeze) or freeze["test_scores_opened"] or freeze["test_prediction_count"] != 0:
        raise ValueError("Required pre-test freeze is missing or test scores were opened")
    if not freeze["ready_for_independent_review"] and not allow_blocked:
        raise ValueError("Fit is blocked, not ready for review")
    expected_models = set(protocol["models"] + protocol["sensitivity_models"])
    if set(freeze["fitted_models"]) != expected_models:
        raise ValueError("Pre-test model inventory is incomplete")
    records = []
    for kind in required - {"fitted_models"}:
        if not isinstance(freeze[kind], list) or not freeze[kind]:
            raise ValueError("Empty required frozen artifact family")
        records.extend(freeze[kind])
    for model, files in freeze["fitted_models"].items():
        if {Path(item["path"]).name for item in files} != {"model.json", "coefficients.npy", "feature_indices.npy"}:
            raise ValueError("Frozen model file inventory is incomplete")
        records.extend(files)
    records.extend(freeze["code"])
    records.extend(freeze["sensitivity_mask"])
    records.extend(freeze.get("acceptance_controls", []))
    records.extend(freeze.get("reporting", []))
    for item in records:
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Nonportable frozen artifact path")
        target = ROOT / relative
        if target.stat().st_size != item["bytes"] or sha256(target) != item["sha256"]:
            raise ValueError("Frozen artifact bytes changed")
    return {"sha256": sha256(path / "freeze.json"), "artifact_records": len(records), "model_ids": sorted(expected_models), "ready_for_independent_review": freeze["ready_for_independent_review"], "test_scores_opened": False}


def independent_validation(path: Path, expected_users: set[str], expected_ids: list[int]) -> dict:
    table = pl.read_parquet(path)
    if table["split"].unique().to_list() != ["validation"] or set(table["user_id"].to_list()) != expected_users or table["trace_id"].to_list() != expected_ids:
        raise ValueError("Validation prediction identities differ from the fixed user split")
    # Separate per-user sums and two-stage means; do not reuse production weights,
    # dot-product reduction or the production log-loss function.
    sums, counts, squared_sums, mae_sums = {}, {}, {}, {}
    for row in table.select("user_id", "y", "p", "session_correct", "session_seen", "weight").iter_rows(named=True):
        user, y, p = row["user_id"], row["y"], row["p"]
        if y != row["session_correct"] / row["session_seen"] or not math.isfinite(p) or not 1e-6 <= p <= 1 - 1e-6:
            raise ValueError("Invalid modern prediction or soft target")
        sums[user] = sums.get(user, 0.) - y * math.log(p) - (1 - y) * math.log1p(-p)
        squared_sums[user] = squared_sums.get(user, 0.) + (y - p) ** 2
        mae_sums[user] = mae_sums.get(user, 0.) + abs(y - p)
        counts[user] = counts.get(user, 0) + 1
    result = {"validation_log_loss": math.fsum(sums[u] / counts[u] for u in sorted(counts)) / len(counts), "validation_squared_loss": math.fsum(squared_sums[u] / counts[u] for u in sorted(counts)) / len(counts), "validation_mae": math.fsum(mae_sums[u] / counts[u] for u in sorted(counts)) / len(counts)}
    actual_weights = table["weight"].to_numpy()
    expected_weights = np.array([1 / (len(counts) * counts[u]) for u in table["user_id"]])
    if not np.array_equal(actual_weights, expected_weights):
        raise ValueError("Validation weights do not equal inverse user support")
    return result


def verify_fit(path: Path) -> dict:
    manifest = verify_run(path, allow_failed=True)
    if manifest.experiment != "e1-fit":
        raise ValueError("Not a German fit run")
    protocol = load_json(path / "preregistration.json")
    frozen = verify_freeze(path, protocol, allow_blocked=True)
    summary = load_json(path / "selection.json")
    blocked = bool(summary["optimizer_failures"])
    if summary["test_scores"] != "not_run" or summary["test_predictions"] != "not_run" or summary["decision_classification"] != "not_run":
        raise ValueError("Fit opened test results")
    if blocked != (manifest.status == "failed") or summary["ready_for_independent_review"] != (not blocked) or load_json(path / "freeze.json")["ready_for_independent_review"] != (not blocked):
        raise ValueError("Convergence block is inconsistent with the immutable run status")
    if blocked and (path / "stderr.log").read_text(encoding="utf-8") != "RuntimeError":
        raise ValueError("Fit failed for an unrecognized reason, not its recorded convergence block")
    data = checked_run_id(summary["data_run"])
    verify_run(data)
    feature_manifest = load_json(data / "features.json")
    if sha256(data / "features.json") != summary["feature_manifest_sha256"]:
        raise ValueError("Frozen feature manifest differs")
    for name, expected in feature_manifest["files"].items():
        if sha256(data / name) != expected:
            raise ValueError("Prepared feature bytes differ")
    if manifest.split_hashes != [sha256(data / "users.parquet")]:
        raise ValueError("Run manifest does not bind the frozen split")
    assignments = pl.read_parquet(data / "users.parquet")
    users = {name: set(assignments.filter(pl.col("split") == name)["user_id"]) for name in ("train", "validation", "test")}
    if any(users[a] & users[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("Users overlap between partitions")
    # Independent split implementation rather than calling the producer function.
    ordered = sorted(assignments["user_id"].to_list(), key=lambda u: hashlib.sha256(("e1-user-split-v1|1729|" + u).encode()).hexdigest())
    if users["train"] != set(ordered[:11506]) or users["validation"] != set(ordered[11506:12944]) or users["test"] != set(ordered[12944:]) or len(users["test"]) != 1439:
        raise ValueError("User assignment does not follow the registered hash rule")
    vocabulary = load_json(data / "vocabulary.json")
    train_x, train = load_feature_split(data, "train")
    validation_x, validation = load_feature_split(data, "validation")
    audit = checked_run_id(feature_manifest["audit_run"])
    verify_original_outputs(audit)
    audited_raw = pl.read_parquet(audit / "german.parquet")
    original_training = None
    for role, rows in (("train", train), ("validation", validation)):
        original = audited_raw.filter(pl.col("user_id").is_in(sorted(users[role]))).sort("user_id", "timestamp", "source_row_id")
        if not original.equals(rows.select(original.columns)):
            raise ValueError("Prepared source fields differ from the independently audited raw rows")
        if role == "train":
            original_training = original
    if fit_vocabulary(original_training, documented_tag_map()) != vocabulary:
        raise ValueError("Vocabulary was not fitted from training only")
    selected_users = sorted(users["train"])[:4] + sorted(users["validation"])[:4]
    raw = audited_raw.filter(pl.col("user_id").is_in(selected_users))
    full_rows = pl.concat([train, validation], how="vertical")
    selected_positions = np.flatnonzero(full_rows["user_id"].is_in(selected_users).to_numpy())
    stored = sparse.vstack([train_x, validation_x], format="csr")[selected_positions]
    metadata = full_rows.filter(pl.col("user_id").is_in(selected_users))
    causal = causality_checks(raw, vocabulary, stored, metadata)
    numerical = numerical_checks()
    expected_ids = validation["source_row_id"].to_list()
    from delearn.experiments.controls import arithmetic_controls
    development = load_json(path / "development_checks.json")
    if development["status"] != "passed" or development["test_rows_used"] != 0 or development["arithmetic"] != arithmetic_controls():
        raise ValueError("Development sanity checks differ or used held-out test rows")
    from delearn.experiments.feature_diagnostics import feature_diagnostics
    representation = load_json(path / "feature_diagnostics.json")
    if sha256(path / "feature_diagnostics.json") != summary["feature_diagnostics_sha256"] or representation != feature_diagnostics(train_x, train, vocabulary, protocol["models"] + protocol["sensitivity_models"]):
        raise ValueError("Training representation correlation/condition diagnostics differ")
    from delearn.repro import config
    settings = config()["fit"]
    controls = load_json(path / "fit_acceptance.json")
    if not controls["passed"] or controls != acceptance_controls(settings):
        raise ValueError("Plateau/identifiable recovery controls failed or are not reproducible")
    start_plans = load_json(path / "start_plans.json")
    for loss in ("log_loss", "squared"):
        independent_plan = make_start_plan(train["delta_days"].to_numpy(), train["y"].to_numpy(), train["weight"].to_numpy(), loss, settings)
        if independent_plan != start_plans[loss]:
            raise ValueError("Training-only initialization search is not reproducible")
    training_counts = dict(train.group_by("user_id").len().iter_rows())
    independent_weights = np.array([1 / (len(training_counts) * training_counts[u]) for u in train["user_id"]])
    if not np.array_equal(independent_weights, train["weight"].to_numpy()):
        raise ValueError("Training weights do not implement the equal-user objective")
    training_audits = []
    if protocol["fit"]["max_iterations"] != 5000 or settings["max_iterations"] != 5000:
        raise ValueError("Uniform computational amendment is not active")
    if summary["registered_lambda_grid"] != [1e-6, 1e-4, .01, 1.] or summary["smallest_registered_lambda"] != 1e-6 or summary["grid_extended"]:
        raise ValueError("Registered grid was changed or boundary reporting is inconsistent")
    from delearn.experiments.validation_diagnostics import validation_loss_report
    validation_diagnostic = load_json(path / "validation_diagnostics.json")
    if sha256(path / "validation_diagnostics.json") != summary["validation_diagnostics_sha256"] or validation_diagnostic != validation_loss_report(path, protocol["models"] + protocol["sensitivity_models"]):
        raise ValueError("Validation-only probability/loss attribution differs")
    results, maximum_loss_error, actual_failures = {}, 0., []
    for model in protocol["models"] + protocol["sensitivity_models"]:
        out = path / "models" / model
        artifact = ModelArtifact.model_validate_json((out / "model.json").read_text(encoding="utf-8")).model_dump(mode="json")
        coefficients = np.load(out / "coefficients.npy", allow_pickle=False)
        indices = np.load(out / "feature_indices.npy", allow_pickle=False)
        if coefficients.dtype != np.float64 or not np.isfinite(coefficients).all() or artifact["model_id"] != model or sha256(out / "coefficients.npy") != artifact["coefficients_sha256"] or sha256(out / "feature_indices.npy") != artifact["feature_indices_sha256"]:
            raise ValueError("Model coefficients or optimizer status differ")
        if artifact["training_rows_sha256"] != sha256(data / "train/rows.parquet") or artifact["feature_vocab_sha256"] != sha256(data / "vocabulary.json") or artifact["split_sha256"] != sha256(data / "users.parquet") or artifact["training_config_sha256"] != manifest.config_hash:
            raise ValueError("Fitted model provenance differs from the frozen training inputs")
        metrics = independent_validation(out / "validation.parquet", users["validation"], expected_ids)
        for key, value in metrics.items():
            error = abs(value - summary["models"][model][key])
            maximum_loss_error = max(maximum_loss_error, error)
            if error > 1e-12:
                raise ValueError("Independently recomputed validation loss differs")
        if model not in {"constant", "leitner"}:
            expected_columns = family_indices(vocabulary, model)
            if artifact["feature_names"] != [vocabulary["names"][int(i)] for i in expected_columns]:
                raise ValueError("Saved feature names do not match the training vocabulary")
            if not np.array_equal(indices, expected_columns) or coefficients.shape != (len(indices),) or np.any(np.abs(coefficients) > 20):
                raise ValueError("Model feature schema, coefficient shape or bound differs")
            tx = train_x[:, expected_columns].tocsr()
            fitting_loss = artifact["fitting_loss"]
            training_audits.append(audit_training_fit(artifact["optimizer"], tx, train, artifact["regularization"], fitting_loss, settings, start_plans[fitting_loss], controls))
            selected_record = next(r for r in artifact["optimizer"]["starts"] if r["initialization"] == artifact["optimizer"]["selected_start"])
            if not np.array_equal(coefficients, np.asarray(selected_record["coefficients"], dtype=np.float64)):
                raise ValueError("Fitted coefficients differ from the training-selected start")
            candidates = summary["models"][model]["candidates"]
            if len(candidates) != 4 or sorted(c["regularization"] for c in candidates) != [1e-6, 1e-4, .01, 1.]:
                raise ValueError("Unequal or unregistered grid budget")
            recomputed = []
            selection_key = "validation_squared_loss" if model.endswith("_squared") else "validation_log_loss"
            for candidate in candidates:
                if candidate["optimizer"]["options"]["maxiter"] != 5000:
                    raise ValueError("Candidate budget changed")
                if not candidate["optimizer"]["accepted"]:
                    actual_failures.append({"model": model, "regularization": candidate["regularization"], "optimizer": candidate["optimizer"]})
                candidate_path = path / candidate["artifact"]
                candidate_model = ModelArtifact.model_validate_json((candidate_path / "model.json").read_text(encoding="utf-8")).model_dump(mode="json")
                if candidate_model["optimizer"] != candidate["optimizer"]:
                    raise ValueError("Candidate convergence record differs")
                training_audits.append(audit_training_fit(candidate_model["optimizer"], tx, train, candidate["regularization"], fitting_loss, settings, start_plans[fitting_loss], controls))
                c_metrics = independent_validation(candidate_path / "validation.parquet", users["validation"], expected_ids)
                if abs(c_metrics[selection_key] - candidate["selection_loss"]) > 1e-12:
                    raise ValueError("Candidate validation selection loss differs")
                recomputed.append((candidate["regularization"], c_metrics[selection_key]))
            minimum = min(value for _, value in recomputed)
            chosen = max(reg for reg, value in recomputed if value <= minimum + 1e-6)
            if chosen != summary["models"][model]["regularization"] or chosen != artifact["regularization"]:
                raise ValueError("Stronger-regularization tie selection differs")
            edge = "lower" if chosen == 1e-6 else "upper" if chosen == 1. else "interior"
            expected_boundary = {"is_boundary_selection": edge != "interior", "edge": edge, "selected_lambda": chosen, "smallest_registered_lambda": 1e-6, "largest_registered_lambda": 1., "registered_grid": [1e-6, 1e-4, .01, 1.], "grid_extended": False}
            if summary["models"][model]["boundary_selection"] != expected_boundary:
                raise ValueError("Grid-boundary selection was not reported accurately")
            if artifact["optimizer"] != summary["models"][model]["optimizer"]:
                raise ValueError("Selected convergence record differs")
            if not artifact["optimizer"]["accepted"]:
                actual_failures.append({"model": model, "refit": True, "optimizer": artifact["optimizer"]})
            selected_candidate = next(c for c in candidates if c["regularization"] == chosen)
            if not np.array_equal(coefficients, np.load(path / selected_candidate["artifact"] / "coefficients.npy", allow_pickle=False)):
                raise ValueError("Training-only refit differs from selected candidate")
            sampled = pl.read_parquet(out / "validation.parquet").gather_every(max(1, validation.height // 512))
            positions = {row_id: i for i, row_id in enumerate(expected_ids)}
            for row in sampled.iter_rows(named=True):
                z = float(np.asarray(validation_x[positions[row["trace_id"]], indices] @ coefficients).item())
                h = 2. ** min(max(z, math.log2(15 / 1440)), math.log2(274.))
                p = min(max(math.exp(-math.log(2) * row["delta_days"] / h), 1e-6), 1 - 1e-6)
                if abs(p - row["p"]) > 1e-12:
                    raise ValueError("Validation probabilities disagree with saved coefficients")
        else:
            if model == "constant":
                constant = math.fsum(float(r["y"]) * float(r["weight"]) for r in train.select("y", "weight").iter_rows(named=True))
                if abs(coefficients[0] - constant) > 1e-12:
                    raise ValueError("Constant is not the weighted training mean")
            baseline_table = pl.read_parquet(out / "validation.parquet")
            for i in range(0, validation.height, max(1, validation.height // 512)):
                source = validation.row(i, named=True)
                if model == "constant":
                    expected_p = min(max(float(coefficients[0]), 1e-6), 1 - 1e-6)
                else:
                    exponent = 2 * source["history_correct"] - source["history_seen"]
                    h = 2. ** min(max(exponent, math.log2(15 / 1440)), math.log2(274.))
                    expected_p = min(max(math.exp(-math.log(2) * source["delta_days"] / h), 1e-6), 1 - 1e-6)
                if abs(expected_p - baseline_table["p"][i]) > 1e-12:
                    raise ValueError("Analytic baseline probabilities differ")
            if summary["models"][model]["boundary_selection"] is not None:
                raise ValueError("Analytic/fixed baseline was labeled as a grid selection")
            if summary["models"][model]["grid_evaluations"] != 0:
                raise ValueError("Fixed baseline was tuned")
        if abs(validation_diagnostic["models"][model]["primary_validation_log_loss"] - metrics["validation_log_loss"]) > 1e-12:
            raise ValueError("Loss-attribution report does not match independent primary loss")
        results[model] = {**metrics, "regularization": summary["models"][model]["regularization"], "boundary_selection": summary["models"][model]["boundary_selection"]}
    if actual_failures != summary["optimizer_failures"]:
        raise ValueError("Recorded optimizer failures differ from actual candidate/refit statuses")
    for p in path.rglob("*test*predictions*"):
        if p.is_file():
            raise ValueError("Unexpected test prediction artifact")
    test_schema = pl.scan_parquet(data / "test/rows.parquet").collect_schema().names()
    if "p" in test_schema or "prediction" in test_schema:
        raise ValueError("Held-out feature metadata contains predictions")
    return {"status": "blocked_fit_acceptance" if blocked else "passed", "optimizer_failures": [{"model": f["model"], "regularization": f.get("regularization"), "refit": f.get("refit", False), "solver_success": f["optimizer"]["success"], "accepted": f["optimizer"]["accepted"], "reasons": f["optimizer"]["acceptance_reasons"]} for f in actual_failures], "training_audits": {"fits": len(training_audits), "starts": sum(a["starts"] for a in training_audits), "maximum_objective_error": max(a["maximum_objective_error"] for a in training_audits), "maximum_saturation_mass_error": max(a["maximum_saturation_mass_error"] for a in training_audits), "maximum_gradient_norm_error": max(a["maximum_gradient_norm_error"] for a in training_audits)}, "acceptance_controls": controls, "feature_diagnostics": {"sha256": summary["feature_diagnostics_sha256"], "design_transformed": False, "interpretation": representation["interpretation"]}, "validation_diagnostics_sha256": summary["validation_diagnostics_sha256"], "ready_for_test_scoring": False, "freeze": frozen, "models": results, "independent_loss_max_absolute_error": maximum_loss_error, "causality": causal, "numerical_checks": numerical, "split_users": {k: len(v) for k, v in users.items()}, "test_scores": "not_run", "decision_classification": "not_run"}
