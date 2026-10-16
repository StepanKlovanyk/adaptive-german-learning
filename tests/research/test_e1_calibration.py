"""Fast synthetic contracts for the exploratory post hoc calibration analysis."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy.special import expit, logit

from delearn.cli import parser
from delearn.experiments import calibration as calibration_module
from delearn.experiments import calibration_run
from delearn.experiments.calibration import apply_map, assign_folds, checked_protocol, cross_validated, fit_map, score, score_schema
from delearn.experiments.calibration_export import export_package
from delearn.experiments.independent_calibration import recompute


def synthetic():
    protocol = deepcopy(checked_protocol())
    protocol["bootstrap"]["resamples"] = 41
    users = np.array([f"synthetic-user-{i:02d}" for i in range(20) for _ in range(1 + i % 3)])
    n = len(users)
    target = np.linspace(.1, .95, n)
    table = pl.DataFrame({"trace_row_id": np.arange(n, dtype=np.uint64), "user_id": users, "split": ["validation"] * n, "target": target, "delta_days": np.ones(n), "session_seen": np.ones(n, dtype=np.int64)})
    for i, model in enumerate(protocol["models"]):
        p = np.full(n, .7) if model == "constant" else np.clip(target * .7 + .2 + i * .002, .01, .99)
        table = table.with_columns(pl.Series("raw__" + model, p))
    return protocol, table


@pytest.mark.parametrize("method,parameter", [("temperature", .4), ("temperature", 1.7), ("half_life_power", 2.3)])
def test_fits_recover_known_temperature_and_power(method, parameter):
    protocol = checked_protocol()
    p = np.linspace(.03, .97, 101)
    y = expit(parameter * logit(p)) if method == "temperature" else p ** parameter
    users = np.array([f"user-{i % 11}" for i in range(len(p))])
    fit = fit_map(p, y, users, method, protocol)
    assert fit["parameter"] == pytest.approx(parameter, abs=2e-7)
    assert fit["optimizer_success"] and not fit["at_boundary"]


def test_equal_user_fitting_not_row_or_trial_weighted():
    protocol = checked_protocol()
    p, y = np.array([.8] * 11), np.array([.2] * 10 + [.9])
    users = np.array(["long"] * 10 + ["short"])
    fit = fit_map(p, y, users, "temperature", protocol)
    # One user has ten low-target rows, but each user gets half the total weight.
    assert apply_map(np.array([.8]), "temperature", fit["parameter"])[0] == pytest.approx(.55, abs=1e-7)


def test_folds_are_user_disjoint_balanced_and_order_invariant():
    protocol, table = synthetic()
    users = table["user_id"].to_numpy()
    folds = assign_folds(users, protocol)
    assignment = {u: set(folds[users == u]) for u in set(users)}
    assert all(len(v) == 1 for v in assignment.values())
    assert np.bincount([next(iter(v)) for v in assignment.values()]).tolist() == [2] * 10
    for fold in range(10):
        assert not set(users[folds == fold]) & set(users[folds != fold])
    np.testing.assert_array_equal(assign_folds(users[::-1], protocol)[::-1], folds)


def test_cross_validation_passes_only_training_users_to_fit(monkeypatch):
    protocol, table = synthetic()
    users = table["user_id"].to_numpy()
    folds = assign_folds(users, protocol)
    calls = []

    def authored_fit(p, y, training_users, method, settings):
        calls.append(set(training_users))
        return {"parameter": 1.}

    monkeypatch.setattr(calibration_module, "fit_map", authored_fit)
    output, fits = cross_validated(table, protocol)
    assert len(fits) == 2 * 8 * 10
    for index, training in enumerate(calls):
        fold = index % 10
        assert training == set(users[folds != fold])
        assert not training & set(users[folds == fold])
    for method in protocol["calibrators"]["candidates"]:
        for model in protocol["models"]:
            np.testing.assert_allclose(output[method + "__" + model], table["raw__" + model], atol=1e-15, rtol=0)


def test_registered_protocol_hash_checked_before_any_input_or_fit(tmp_path, monkeypatch):
    assert checked_protocol()["amendments"] == []
    changed = tmp_path / "changed.json"
    changed.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="protocol hash mismatch"):
        checked_protocol(changed)
    monkeypatch.setattr(calibration_run, "checked_protocol", lambda: checked_protocol(changed))
    monkeypatch.setattr(calibration_run, "load_inputs", lambda *args: pytest.fail("Inputs opened before protocol check"))
    with pytest.raises(ValueError, match="protocol hash mismatch"):
        calibration_run.execute(run_id="synthetic", fit=tmp_path, test_run=tmp_path, package=tmp_path / "new", salt_file=tmp_path / "absent")
    assert not (tmp_path / "new").exists()


def test_refuse_overwrite_runs_and_packages_without_mutating(tmp_path, monkeypatch):
    monkeypatch.setattr(calibration_run, "ROOT", tmp_path / "repo")
    existing = tmp_path / "repo/runs/existing"
    existing.mkdir(parents=True)
    marker = existing / "keep.txt"
    marker.write_text("immutable", encoding="utf-8")
    with pytest.raises(FileExistsError, match="existing run"):
        calibration_run.preflight("existing", tmp_path / "package")
    package = tmp_path / "package"
    package.mkdir()
    with pytest.raises(FileExistsError, match="existing package"):
        calibration_run.preflight("new", package)
    with pytest.raises(ValueError, match="outside"):
        calibration_run.preflight("new", tmp_path / "repo/package")
    assert marker.read_text(encoding="utf-8") == "immutable"


def test_losses_mae_bootstrap_and_independent_percentiles_agree(tmp_path):
    protocol, table = synthetic()
    cv, _ = cross_validated(table, protocol)
    report, arrays = score(cv, protocol)
    path = tmp_path / "predictions.parquet"
    cv.write_parquet(path)
    names, pairs = score_schema(protocol)
    independent = recompute(path, names, pairs, protocol["bootstrap"]["seed"], protocol["bootstrap"]["resamples"])
    for name in ("levels", "differences", "bootstrap", "points", "ci95"):
        np.testing.assert_allclose(arrays[name], independent[name], atol=1e-12, rtol=0)
    for name in names:
        assert report["models"][name]["ece_descriptive"]["ci95"] is None
    assert report["exploratory"] and "classification D" in report["decision_language"]
    assert all(b.startswith("raw__") for a, b in pairs if not b.endswith("__hlr_lex") or a.endswith("__hlr_lex"))
    altered = cv.with_columns((pl.col("temperature__hlr_history") * .8).alias("temperature__hlr_history"))
    altered.write_parquet(path)
    changed = recompute(path, names, pairs, protocol["bootstrap"]["seed"], protocol["bootstrap"]["resamples"])
    assert np.max(np.abs(changed["ci95"] - arrays["ci95"])) > 1e-12


def test_anonymous_export_contains_only_uncalibrated_predictions(tmp_path):
    protocol, table = synthetic()
    table = table.with_columns(pl.Series("validation_fold", assign_folds(table["user_id"].to_numpy(), protocol)))
    test = table.drop("validation_fold").with_columns(pl.lit("test").alias("split"), (pl.col("trace_row_id") + 1000).alias("trace_row_id"))
    package = tmp_path / "package"
    result = export_package(package, table, test, protocol, "synthetic-secret-salt-not-for-real-data")
    path = package / result["filename"]
    saved = pl.read_parquet(path) if path.suffix == ".parquet" else pl.read_csv(path)
    assert saved.columns == protocol["export"]["columns"]
    assert not any("temperature__" in c or "half_life_power__" in c or c == "user_id" for c in saved.columns)
    assert saved["user_hash"].str.contains("^[a-f0-9]{64}$").all()
    assert saved.filter(pl.col("split") == "test")["validation_fold"].unique().to_list() == [-1]
    text = (package / "README.md").read_text(encoding="utf-8")
    assert "synthetic-user-" not in text and "synthetic-secret" not in text
    assert result["size_bytes"] < 100_000_000
    with pytest.raises(FileExistsError):
        export_package(package, table, test, protocol, "synthetic-secret-salt-not-for-real-data")
    with pytest.raises(ValueError, match="32 bytes"):
        export_package(tmp_path / "short", table, test, protocol, "short")


def test_maps_are_monotone_and_probability_clipped():
    for method in checked_protocol()["calibrators"]["candidates"]:
        for parameter in (.01, 1., 100.):
            output = apply_map(np.linspace(0, 1, 100), method, parameter)
            assert (np.diff(output) >= 0).all()
            assert (output >= 1e-6).all() and (output <= 1 - 1e-6).all()
    with pytest.raises(ValueError, match="Unregistered"):
        apply_map(np.array([.5]), "unknown", 1.)


def test_cli_requires_explicit_inputs_and_external_export():
    args = parser().parse_args(["e1", "calibrate", "--fit-dir", "fit", "--test-dir", "test", "--package-dir", "export", "--salt-file", "salt", "--run", "synthetic"])
    assert args.operation == "calibrate" and args.fit_dir == Path("fit")
