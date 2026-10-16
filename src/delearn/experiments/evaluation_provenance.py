"""Read-only authentication of historical E1 inputs, separate from current-source runs.

This does not change verify_run: fitting and verification still require an exact
current source inventory. Historical inventories are authenticated against Git
blobs, including the recorded checkout newline representation, never ignored.
"""
from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath
import re
import subprocess

import yaml

from delearn.repro import ROOT, RunManifest, digest, load_json, sha256


def portable(name: str) -> Path:
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name:
        raise ValueError("Nonportable artifact path")
    return Path(*p.parts)


def run_path(runs: Path, name: str) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", name):
        raise ValueError("Invalid input run ID")
    return runs / name


def git_bytes(commit: str, name: str, expected: str) -> bytes:
    portable(name)
    blob = subprocess.check_output(["git", "-c", "core.autocrlf=false", "show", f"{commit}:{name}"], cwd=ROOT)
    # Old runs can record CRLF checkout bytes. Only exact recorded hashes count.
    for candidate in (blob, blob.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")):
        if hashlib.sha256(candidate).hexdigest() == expected:
            return candidate
    raise ValueError("Historical source bytes do not match the requested Git snapshot")


def historical_run(path: Path) -> RunManifest:
    """Authenticate all saved bytes, without pretending its source is today's tree."""
    m = RunManifest.model_validate(load_json(path / "manifest.json"))
    if m.status != "completed" or m.exit_code != 0:
        raise ValueError("Historical input did not complete")
    index = load_json(path / "artifact_index.json")["files"]
    actual = {p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()} - {"artifact_index.json"}
    if actual != set(index):
        raise ValueError("Historical run inventory changed")
    for name, item in index.items():
        target = path / portable(name)
        if target.stat().st_size != item["bytes"] or sha256(target) != item["sha256"]:
            raise ValueError("Historical run hash mismatch")
    for name, expected in m.output_hashes.items():
        if sha256(path / portable(name)) != expected:
            raise ValueError("Historical manifest hash mismatch")
    cfg = yaml.safe_load((path / "config.resolved.yaml").read_text(encoding="utf-8"))
    if digest(cfg) != m.config_hash or cfg["seeds"] != m.seeds:
        raise ValueError("Historical configuration changed")
    if sha256(path / "preregistration.json") != m.preregistration_hash:
        raise ValueError("Historical protocol changed")
    if digest(load_json(path / "environment.json")) != m.environment_hash:
        raise ValueError("Historical environment changed")
    if digest(load_json(path / "source_inventory.json")) != m.source_inventory_hash:
        raise ValueError("Historical source inventory changed")
    return m


def authenticate_freeze(fit: Path, runs: Path, raw_file: Path, source_commit: str) -> dict:
    """Hash every freeze record before deserializing any feature or model."""
    commit = subprocess.check_output(["git", "-c", "core.autocrlf=false", "rev-parse", "--verify", source_commit + "^{commit}"], cwd=ROOT, text=True).strip()
    freeze = load_json(fit / "freeze.json")
    if freeze["run_id"] != fit.name or freeze["test_scores_opened"] or freeze["test_prediction_count"] != 0 or not freeze["ready_for_independent_review"]:
        raise ValueError("Fit is not an unopened accepted freeze")
    required = {"data", "reference_code", "features", "split", "environment", "protocol", "configuration", "code", "acceptance_controls", "reporting", "sensitivity_mask"}
    records = []
    for kind in sorted(required):
        if not freeze.get(kind):
            raise ValueError("Missing frozen artifact family")
        records.extend(freeze[kind])
    for model, files in freeze["fitted_models"].items():
        if {Path(r["path"]).name for r in files} != {"model.json", "coefficients.npy", "feature_indices.npy"}:
            raise ValueError("Incomplete frozen model")
        if any(portable(r["path"]).parent != Path("runs") / fit.name / "models" / model for r in files):
            raise ValueError("Frozen model is outside its registered directory")
        records.extend(files)
    for item in records:
        p = portable(item["path"])
        if p.parts[0] == "runs":
            target = runs / Path(*p.parts[1:])
            if target.stat().st_size != item["bytes"] or sha256(target) != item["sha256"]:
                raise ValueError("Frozen artifact hash mismatch")
        elif p.as_posix() == "data/raw/duolingo/learning_traces.13m.csv.gz":
            if raw_file.stat().st_size != item["bytes"] or sha256(raw_file) != item["sha256"]:
                raise ValueError("Frozen raw data hash mismatch")
        else:
            blob = git_bytes(commit, p.as_posix(), item["sha256"])
            if len(blob) != item["bytes"]:
                raise ValueError("Frozen source size mismatch")
    manifest = historical_run(fit)
    if manifest.experiment != "e1-fit":
        raise ValueError("Not a frozen E1 fit")
    inventory = load_json(fit / "source_inventory.json")
    for name, expected in inventory.items():
        git_bytes(commit, name, expected)
    protocol = load_json(fit / "preregistration.json")
    if set(freeze["fitted_models"]) != set(protocol["models"] + protocol["sensitivity_models"]):
        raise ValueError("Frozen model inventory differs from protocol")
    return {"fit_run": fit.name, "freeze_sha256": sha256(fit / "freeze.json"), "fit_manifest_sha256": sha256(fit / "manifest.json"), "fit_source_commit": manifest.code_commit, "fit_source_inventory_hash": manifest.source_inventory_hash, "authenticated_snapshot_commit": commit, "snapshot_policy": "Exact Git blob or recorded CRLF checkout hash; fit commit and actual source inventory reported separately.", "artifact_records": len(records), "raw_sha256": sha256(raw_file)}
