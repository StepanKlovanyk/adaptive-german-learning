"""Sign-bounded variant of the registered hlr_history fit for the application: validation-only selection and calibration."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from delearn.experiments.calibration import checked_protocol, fit_map
from delearn.experiments.fit import model_artifact, predictions, select_regularization
from delearn.experiments.features import load_feature_split
from delearn.experiments.optimization import optimize
from delearn.knowledge.fitting import acceptance_controls, make_start_plan
from delearn.knowledge.history import family_indices, sign_bounds
from delearn.knowledge.hlr import log_losses
from delearn.repro import config, load_json, save_json, sha256

MODEL_ID = "hlr_history_monotone"
GRID = (1e-6, 1e-4, .01, 1.)


def fit_app_model(data_dir: Path, output: Path) -> dict:
    """Fit on the E1 training users, select the regularization and one temperature on the validation users; test rows stay closed."""
    if output.exists():
        raise ValueError("Refusing to overwrite a model directory")
    manifest = load_json(data_dir / "features.json")
    for name, expected in manifest["files"].items():
        if not name.startswith("test/") and sha256(data_dir / name) != expected:
            raise ValueError("Frozen features changed")
    vocabulary = load_json(data_dir / "vocabulary.json")
    settings = config()["fit"]
    gate = acceptance_controls(settings)
    if not gate["passed"]:
        raise RuntimeError("Plateau or identifiable-data recovery acceptance control failed")
    train_x, training = load_feature_split(data_dir, "train")
    validation_x, validation = load_feature_split(data_dir, "validation")
    if set(training["user_id"]) & set(validation["user_id"]):
        raise ValueError("Training/validation users overlap")
    indices = family_indices(vocabulary, "hlr_history")
    names = [vocabulary["names"][int(i)] for i in indices]
    bounds = sign_bounds(names)
    tx, vx = train_x[:, indices].tocsr(), validation_x[:, indices].tocsr()
    plan = make_start_plan(training["delta_days"].to_numpy(), training["y"].to_numpy(), training["weight"].to_numpy(), "log_loss", settings)
    weights, y = validation["weight"].to_numpy(), validation["y"].to_numpy()
    candidates, fits = [], {}
    for regularization in GRID:
        coefficients, status = optimize(tx, training, regularization, "log_loss", settings, start_plan=plan, bounds=bounds)
        p = predictions(MODEL_ID, coefficients, vx, validation)[0]
        loss = float(np.dot(weights, log_losses(y, p)))
        candidates.append({"regularization": regularization, "selection_loss": loss, "optimizer": status})
        fits[regularization] = coefficients
        print(f"{MODEL_ID} lambda={regularization:g} validation={loss:.9f} accepted={status['accepted']}", flush=True)
    if any(not c["optimizer"]["accepted"] for c in candidates):
        raise RuntimeError("A registered regularization candidate was not accepted")
    selected = select_regularization(candidates)
    coefficients = fits[selected["regularization"]]
    run = SimpleNamespace(path=output.parent, run_id=output.name, cfg=config())
    artifact = model_artifact(run, output, MODEL_ID, coefficients, indices, vocabulary, data_dir, selected["regularization"], "log_loss", selected["optimizer"], True)
    p = predictions(MODEL_ID, coefficients, vx, validation)[0]
    temperature = fit_map(p, y, validation["user_id"].to_numpy(), "temperature", checked_protocol())
    model_hash = sha256(output / "model.json")
    save_json(output / "temperature.json", {"fits": [{**temperature, "model": MODEL_ID, "model_sha256": model_hash}]})
    summary = {"model_id": MODEL_ID, "model_sha256": model_hash, "regularization": selected["regularization"],
               "validation_log_loss": selected["selection_loss"], "temperature": temperature["temperature"],
               "candidates": [{"regularization": c["regularization"], "validation_log_loss": c["selection_loss"]} for c in candidates],
               "features": len(names), "sign_rule": "success history coefficients in [0, 20], failure history coefficients in [-20, 0]",
               "feature_manifest_sha256": sha256(data_dir / "features.json"), "test_rows_opened": False}
    save_json(output / "fit.json", summary)
    summary["head"] = {n: round(float(c), 4) for n, c in zip(artifact["feature_names"], coefficients) if "|" not in n}
    return summary
