"""One-shot, read-only test scoring under the frozen E1 decision rule."""
from __future__ import annotations

import hashlib
from itertools import combinations
from pathlib import Path
import subprocess

import numpy as np
import polars as pl

from delearn.data.resolution import documented_tag_map
from delearn.experiments.checks import causality_checks, numerical_checks
from delearn.experiments.evaluation_metrics import contrasts, development_stress, score_models
from delearn.experiments.evaluation_provenance import authenticate_freeze, historical_run, portable, run_path
from delearn.experiments.features import load_feature_split
from delearn.experiments.independent_evaluation import recompute
from delearn.experiments.metrics import paired_user_resamples
from delearn.knowledge.artifacts import ModelArtifact
from delearn.knowledge.history import build_history, family_indices
from delearn.knowledge.hlr import EPS, H_MAX, H_MIN, predict_z, retention
from delearn.repro import ROOT, Run, digest, load_json, save_json, sha256, source_inventory


def classify(checks: dict[str, bool], comparisons: dict) -> dict:
    """Strict endpoints; invalidity always precedes either guardrail contrast."""
    required = {"causality", "user_isolation", "row_counts", "ci_reproducibility", "independent_metrics", "numerical"}
    failed = sorted(k for k in required | set(checks) if checks.get(k) is not True)
    if failed:
        return {"classification": "A", "reason": "Invalid checks: " + ", ".join(failed), "failed_checks": failed}
    if not all(comparisons["hlr_lex - " + baseline]["ci95"][1] < 0 for baseline in ("constant", "leitner")):
        return {"classification": "D", "reason": "Guardrail fails; retain results and stop. Another variant cannot replace hlr_lex."}
    primary = comparisons["hlr_history - hlr_lex"]
    common = {"practical_reference": .002, "effect": primary["estimate"], "ci95": primary["ci95"], "default_model": "hlr_lex"}
    if primary["ci95"][1] < 0:
        return {**common, "classification": "B", "reason": "Improvement established; statistical improvement alone is not a deployment mandate."}
    return {**common, "classification": "C", "reason": "the extension is worse" if primary["ci95"][0] > 0 else "No improvement established; not equivalence or proof of no effect."}


def test_predictions(model, coefficients, indices, x, rows):
    if rows["split"].unique().to_list() != ["test"]:
        raise ValueError("Final evaluator requires the frozen test partition")
    if model == "constant":
        return np.full(rows.height, np.clip(coefficients[0], EPS, 1 - EPS))
    if model == "leitner":
        z = (2 * rows["history_correct"] - rows["history_seen"]).to_numpy()
        h = np.exp2(np.clip(z, np.log2(H_MIN), np.log2(H_MAX)))
        return np.clip(retention(rows["delta_days"].to_numpy(), h), EPS, 1 - EPS)
    return predict_z(np.asarray(x[:, indices] @ coefficients), rows["delta_days"].to_numpy())[0]


def load_frozen_model(directory: Path):
    # Strict datetime fields accept serialized timestamps in JSON mode only.
    artifact = ModelArtifact.model_validate_json((directory / "model.json").read_text(encoding="utf-8"))
    coefficients = np.load(directory / "coefficients.npy", allow_pickle=False)
    indices = np.load(directory / "feature_indices.npy", allow_pickle=False)
    return artifact, coefficients, indices


def evaluator_source() -> dict:
    commit = subprocess.check_output(["git", "-c", "core.autocrlf=false", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(["git", "-c", "core.autocrlf=false", "status", "--porcelain", "--untracked-files=normal"], cwd=ROOT, text=True)
    if status.strip():
        raise ValueError("Commit the evaluator before opening test scores")
    return {"evaluator_commit": commit, "evaluator_source_inventory_hash": digest(source_inventory())}


def evaluate(run: Run, *, runs_root: Path, fit_run: str, raw_file: Path, fit_source: str, fit_check_run: str, reference_run: str) -> None:
    fit = run_path(runs_root, fit_run)
    provenance = {**evaluator_source(), **authenticate_freeze(fit, runs_root, raw_file, fit_source)}
    protocol = load_json(fit / "preregistration.json")
    if protocol != load_json(run.path / "preregistration.json"):
        raise ValueError("Evaluator and frozen protocol differ")
    if protocol["bootstrap"] != {"unit": "held-out user", "resamples": 5000, "seed": 860281, "generator": "NumPy PCG64", "interval": "percentile 2.5 and 97.5, numpy quantile method linear", "pairing": "Same user resamples for every model; primary bootstrap uses per-user mean loss differences. Recompute nonadditive metrics using user sufficient statistics or resampled rows."}:
        raise ValueError("Unregistered bootstrap settings")
    # Reuse authenticated independent pre-test fit review, never optimize/refit.
    review_path = run_path(runs_root, fit_check_run)
    review_manifest = historical_run(review_path)
    review = load_json(review_path / "verification.json")
    if review_manifest.experiment != "verification" or review_manifest.source_inventory_hash != provenance["fit_source_inventory_hash"] or review["freeze"]["sha256"] != provenance["freeze_sha256"]:
        raise ValueError("Pre-test verification does not authenticate this fit/source")
    provenance["fit_check_run"] = fit_check_run
    provenance["fit_check_manifest_sha256"] = sha256(review_path / "manifest.json")
    summary = load_json(fit / "selection.json")
    if summary["optimizer_failures"] or any(summary[k] != "not_run" for k in ("test_scores", "test_predictions", "decision_classification")):
        raise ValueError("Fit acceptance or unopened-test policy failed")
    data = run_path(runs_root, summary["data_run"])
    historical_run(data)
    features = load_json(data / "features.json")
    if sha256(data / "features.json") != summary["feature_manifest_sha256"]:
        raise ValueError("Wrong frozen feature run")
    for name, expected in features["files"].items():
        if sha256(data / portable(name)) != expected:
            raise ValueError("Frozen feature hash mismatch")
    run.split_hashes = [sha256(data / "users.parquet")]
    save_json(run.path / "provenance.json", provenance)
    checks = {key: True for key in ("causality", "user_isolation", "row_counts", "ci_reproducibility", "independent_metrics", "numerical")}
    details, investigations = {}, []

    def check(key, operation):
        try:
            details[key] = operation()
        except (ValueError, AssertionError) as error:
            checks[key] = False
            # Do not persist exception strings, which could contain local paths.
            details[key] = {"status": "failed", "error_type": type(error).__name__}

    check("numerical", numerical_checks)
    if review["status"] != "passed" or review["causality"]["status"] != "passed" or not review["acceptance_controls"]["passed"]:
        checks["causality"] = False
    assignments = pl.read_parquet(data / "users.parquet")
    vocabulary = load_json(data / "vocabulary.json")
    parts = {name: pl.read_parquet(data / name / "rows.parquet") for name in ("train", "validation", "test")}
    x, rows = load_feature_split(data, "test", allow_test_features=True)

    def isolation():
        ordered = sorted(assignments["user_id"].to_list(), key=lambda u: hashlib.sha256(("e1-user-split-v1|1729|" + u).encode()).hexdigest())
        if len(set(ordered)) != len(ordered):
            raise ValueError("Duplicate split users")
        expected = {"train": set(ordered[:11506]), "validation": set(ordered[11506:12944]), "test": set(ordered[12944:])}
        for role, table in parts.items():
            if set(table["user_id"]) != expected[role] or set(assignments.filter(pl.col("split") == role)["user_id"]) != expected[role]:
                raise ValueError("User split differs from registered assignment")
        return {"status": "passed", "split_users": {k: len(v) for k, v in expected.items()}}
    check("user_isolation", isolation)

    def row_counts():
        full = pl.concat(list(parts.values()), how="vertical")
        expected = run.cfg["data"]["expected"]
        actual = {"german_rows": full.height, "german_lexemes": full["lexeme_id"].n_unique(), "german_users": full["user_id"].n_unique()}
        if actual != {k: expected[k] for k in actual}:
            investigations.append("German counts differ from expected; investigate, never tune.")
            raise ValueError("German counts differ")
        if full["source_row_id"].n_unique() != full.height:
            raise ValueError("Duplicate trace identities")
        audit = run_path(runs_root, features["audit_run"])
        historical_run(audit)
        original = pl.read_parquet(audit / "german.parquet").sort("user_id", "timestamp", "source_row_id")
        if not original.equals(full.select(original.columns).sort("user_id", "timestamp", "source_row_id")):
            raise ValueError("Frozen rows differ from audited source")
        if x.shape != (rows.height, len(vocabulary["names"])) or rows.height != features["features"]["test"]["rows"] or rows["user_id"].n_unique() != 1439:
            raise ValueError("Test denominator differs")
        for role, table in parts.items():
            if table.height != features["features"][role]["rows"] or table["user_id"].n_unique() != features["features"][role]["users"]:
                raise ValueError("Partition denominator differs")
            if not np.array_equal(table["y"].to_numpy(), (table["session_correct"] / table["session_seen"]).to_numpy()):
                raise ValueError("Soft targets differ")
            if not np.allclose(table["delta_days"].to_numpy(), table["delta"].to_numpy() / 86400, atol=1e-12, rtol=0):
                raise ValueError("Lag conversion differs")
        return {"status": "passed", **actual, "test_rows": rows.height, "test_users": rows["user_id"].n_unique(), "test_session_seen": int(rows["session_seen"].sum()), "test_session_correct": int(rows["session_correct"].sum())}
    check("row_counts", row_counts)

    def causal():
        rebuilt, metadata = build_history(rows, vocabulary, documented_tag_map())
        if (rebuilt != x).nnz or metadata["source_row_id"].to_list() != rows["source_row_id"].to_list():
            raise ValueError("Frozen test features fail causal reconstruction")
        chosen = sorted(rows["user_id"].unique().to_list())[:8]
        mask = rows["user_id"].is_in(chosen).to_numpy()
        return causality_checks(rows.filter(pl.col("user_id").is_in(chosen)), vocabulary, x[np.flatnonzero(mask)], rows.filter(pl.col("user_id").is_in(chosen)))
    check("causality", causal)
    # Reference MAE is an investigation flag, not a model-tuning or success gate.
    reference = run_path(runs_root, reference_run)
    historical_run(reference)
    ref = load_json(reference / "metrics.json")
    parity_path = run_path(runs_root, ref["parity_run"])
    historical_run(parity_path)
    parity = load_json(parity_path / "parity.json")
    if sha256(parity_path / "parity.json") != ref["parity_report_sha256"]:
        raise ValueError("Reference parity evidence changed")
    if ref["raw_rows"] != run.cfg["data"]["expected"]["rows"] or any([r["train_rows"], r["test_rows"]] != protocol["reference"]["expected_rows"] for r in ref["results"].values()):
        checks["row_counts"] = False
        investigations.append("Reference counts differ from expected; investigate, never tune.")
    maes = {seed: r["mae"] for seed, r in ref["results"].items()}
    if any(not .12 <= value <= .14 for value in maes.values()):
        investigations.append("Reference MAE outside investigation range; investigate, never tune.")
    if parity["packed_per_update_max_absolute_error"] > 1e-10:
        checks["numerical"] = False
    if parity["original_cross_runtime_parity"] != "not_run":
        if parity.get("per_update_max_absolute_error", float("inf")) > 1e-10:
            checks["numerical"] = False
    details["reference"] = {"run": reference_run, "manifest_sha256": sha256(reference / "manifest.json"), "mae": maes, "runtime": parity["runtime"], "parity": parity}
    # A failures before predictions stay A; no need to open scores to prove it.
    if not all(checks.values()):
        save_json(run.path / "result.json", {"provenance": provenance, "checks": checks, "check_details": details, "investigations": investigations, "decision": classify(checks, {}), "test_scores": "not_run"})
        run.log("Frozen E1 decision rule: A; pre-score checks failed")
        return
    # Freeze the synthetic stress evidence before opening any model's test score.
    save_json(run.path / "development_stress.json", development_stress())
    models = protocol["models"] + protocol["sensitivity_models"]
    probabilities = {}
    for model in models:
        directory = fit / "models" / model
        artifact, coefficients, indices = load_frozen_model(directory)
        if coefficients.dtype != np.float64 or not np.isfinite(coefficients).all() or artifact.model_id != model:
            raise ValueError("Invalid frozen coefficients")
        if model not in {"constant", "leitner"} and not np.array_equal(indices, family_indices(vocabulary, model)):
            raise ValueError("Frozen feature schema differs")
        probabilities[model] = test_predictions(model, coefficients, indices, x, rows)
    table = rows.with_columns([pl.Series(name, p) for name, p in probabilities.items()])
    table.write_parquet(run.path / "predictions.parquet")
    seed, resamples = protocol["bootstrap"]["seed"], protocol["bootstrap"]["resamples"]
    metrics, losses, users = score_models(rows, probabilities, seed, resamples, protocol["metrics"]["calibration_bins"])
    pairs = [(b, a) for a, b in combinations(protocol["models"], 2)] + [("hlr_history_squared", "hlr_lex_squared")]
    comparison, differences, draws = contrasts(losses, pairs, seed, resamples)
    pl.DataFrame({"user_id": users, **{name: value for name, value in losses.items()}, **{a + " - " + b: differences[:, j] for j, (a, b) in enumerate(pairs)}}).write_parquet(run.path / "per_user_losses.parquet")
    np.savez_compressed(run.path / "bootstrap.npz", contrasts=draws, differences=differences, pairs=np.array([a + " - " + b for a, b in pairs]), users=users.astype(str))

    def independent():
        other = recompute(pl.read_parquet(run.path / "predictions.parquet"), models, pairs, seed, resamples)
        production_losses = np.column_stack([losses[m] for m in models])
        errors = {"per_user_loss": float(np.max(np.abs(production_losses - other["per_user_losses"]))), "per_user_difference": float(np.max(np.abs(differences - other["differences"]))), "bootstrap_draw": float(np.max(np.abs(draws - other["bootstrap"]))), "contrast_ci": float(np.max(np.abs(np.array([comparison[a + " - " + b]["ci95"] for a, b in pairs]) - other["ci95"])))}
        maximum = max(errors.values())
        report = {"status": "passed" if maximum <= 1e-12 else "failed", "maximum_absolute_discrepancy": maximum, "errors": errors, "tolerance": 1e-12, "implementation": "independent_evaluation.recompute"}
        report["user_order_matches"] = users.tolist() == other["users"]
        if not report["user_order_matches"] or maximum > 1e-12:
            checks["independent_metrics"] = False
            report["status"] = "failed"
        save_json(run.path / "independent_check.json", report)
        return report
    check("independent_metrics", independent)

    def reproducible():
        repeated = paired_user_resamples(differences, seed, resamples)
        if not np.array_equal(draws, repeated):
            raise ValueError("Contrast bootstrap is not reproducible")
        zero = paired_user_resamples(np.zeros((len(users), 1)), seed, resamples)
        if np.any(zero):
            raise ValueError("Identical-prediction CI control failed")
        return {"status": "passed", "seed": seed, "resamples": resamples, "shared_draws": True, "maximum_absolute_discrepancy": 0., "identical_prediction_ci": [0., 0.]}
    check("ci_reproducibility", reproducible)
    primary = comparison["hlr_history - hlr_lex"]
    primary["relative_change"] = primary["estimate"] / metrics["hlr_lex"]["user_macro_log_loss"]["estimate"]
    primary["practical_reference"] = .002
    # Frozen pair-filtered sensitivity: predictions only; do not rebuild histories.
    resolution = run_path(runs_root, features["resolution_run"])
    removed = pl.read_parquet(resolution / "sensitivity_rows.parquet")
    retained = table.join(removed.select("source_row_id"), on="source_row_id", how="anti")
    if retained.height:
        sensitivity_metrics, sensitivity_losses, sensitivity_users = score_models(retained, {m: retained[m].to_numpy() for m in ("hlr_lex", "hlr_history")}, seed, resamples, protocol["metrics"]["calibration_bins"])
        sensitivity_contrasts, _, _ = contrasts(sensitivity_losses, [("hlr_history", "hlr_lex")], seed, resamples)
        sensitivity = {"models": sensitivity_metrics, "contrasts": sensitivity_contrasts, "retained_rows": retained.height, "retained_users": len(sensitivity_users), "removed_rows": table.height - retained.height, "removed_users": len(users) - len(sensitivity_users), "removed_pairs": table.join(removed, on=["source_row_id", "user_id", "lexeme_id"], how="inner").select("user_id", "lexeme_id").unique().height, "refitted": False, "changes_decision": False}
    else:
        sensitivity = {"status": "undefined", "reason": "No retained rows", "changes_decision": False}
    save_json(run.path / "sensitivity.json", sensitivity)
    strata = {}
    masks = {"oov": rows["oov"].to_numpy(), "in_vocabulary": ~rows["oov"].to_numpy(), "cold_lemma_history": (x[:, 3].toarray().ravel() == 1) & (x[:, 4].toarray().ravel() == 1), "observed_lemma_history": (x[:, 3].toarray().ravel() > 1) | (x[:, 4].toarray().ravel() > 1), "window_start": rows["history_age_days"].to_numpy() == 0, "window_after_start": rows["history_age_days"].to_numpy() > 0}
    morph_columns = [i for i, name in enumerate(vocabulary["names"]) if name.startswith("morph_history_")]
    observed = (rows["lemma_prior_success"] + rows["lemma_prior_failure"]).to_numpy() > 0
    if morph_columns:
        observed |= x[:, morph_columns].max(axis=1).toarray().ravel() > 1
    masks.update({"cold_aggregate_history": ~observed, "observed_aggregate_history": observed})
    for name, mask in masks.items():
        subset = rows.filter(pl.Series(mask))
        if subset.height:
            sm, sl, su = score_models(subset, {m: p[mask] for m, p in probabilities.items() if m in protocol["models"]}, seed, resamples, protocol["metrics"]["calibration_bins"], include_auc=False)
            sc, _, _ = contrasts(sl, [("hlr_history", "hlr_lex")], seed, resamples)
            strata[name] = {"models": sm, "primary_contrast": sc, "users": len(su), "rows": subset.height, "exploratory": True}
        else:
            strata[name] = {"rows": 0, "reason": "Empty stratum"}
    save_json(run.path / "strata.json", strata)
    save_json(run.path / "metrics.json", metrics)
    from delearn.experiments.evaluation_metrics import save_reliability_plot
    save_reliability_plot(run.path / "reliability.png", metrics)
    decision = classify(checks, comparison)
    result = {"protocol": "frozen E1 decision rule", "provenance": provenance, "decision": decision, "checks": checks, "check_details": details, "investigations": investigations, "models": metrics, "contrasts": comparison, "bootstrap": protocol["bootstrap"], "limitations": ["Percentile intervals are approximate, conditional on the frozen fit, panel, user clustering and empirical support; rare-tail coverage is not guaranteed.", "Only the primary contrast is confirmatory; other model pairs and strata are exploratory, without significance stars.", "ECE is descriptive only, with no population-calibration confidence interval.", "History coordinates combine static and history-conditioned representation; this is predictive association, not causal grammar transfer.", "Personal histories start at zero in the observed window; pre-window history cannot be reconstructed."]}
    save_json(run.path / "result.json", result)
    for key in ("hlr_lex - constant", "hlr_lex - leitner", "hlr_history - hlr_lex"):
        run.log(f"{key}: {comparison[key]['estimate']:.12f}, 95% CI {comparison[key]['ci95']}")
    run.log(f"Frozen E1 decision rule: {decision['classification']}; {decision['reason']}")
