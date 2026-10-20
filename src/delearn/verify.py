"""Offline verification recomputes provenance and raw-data selectors."""
from __future__ import annotations

import csv
import gzip
import re
import subprocess
from pathlib import Path

import numpy as np
import polars as pl

from delearn.data.duolingo import COLUMNS, parse_lexeme, source_tag_map
from delearn.data.fetch import REFERENCE_FILES
from delearn.repro import ROOT, ResourceManifest, Run, config, digest, load_json, save_json, sha256, source_inventory, verify_run


# Web font binaries shipped with the learner UI. They are compressed, so path and sequence patterns match by chance;
# only key and credential patterns are checked in them, as raw bytes.
BINARY_ASSET_SUFFIXES = {".woff2"}
BINARY_PATTERN_LABELS = {"private key material", "credential assignment"}


def public_scan() -> dict:
    inventory = source_inventory()
    findings = []
    for name in inventory:
        path = ROOT / name
        if path.suffix in {".gz", ".zip", ".parquet", ".db", ".sqlite", ".npz"} or name.startswith(("data/", "runs/", "private/", ".env")) and name != ".env.example":
            findings.append({"file": name, "reason": "private or generated resource candidate"})
            continue
        is_binary = path.suffix in BINARY_ASSET_SUFFIXES
        text = path.read_bytes().decode("latin-1") if is_binary else path.read_text(encoding="utf-8")
        patterns = {
            "absolute machine path": r"(?i)\b[A-Z]:[\\/]",
            "private key material": r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----",
            "credential assignment": r"(?i)(?:api_key|access_token|password)\s*[:=]\s*[\"'][A-Za-z0-9_\-]{24,}",
            "nonpublic sequence label": r"\bP(?:0\d|1[0-5])\b",
        }
        if is_binary:
            patterns = {label: pattern for label, pattern in patterns.items() if label in BINARY_PATTERN_LABELS}
        for label, pattern in patterns.items():
            if re.search(pattern, text):
                findings.append({"file": name, "reason": label})
    if findings:
        raise ValueError(f"Public file scan failed: {findings}")
    return {"candidate_files": len(inventory), "findings": [], "inventory_sha256": digest(inventory), "scope": "tracked plus nonignored untracked files; no staging required"}


def verify_resources() -> dict:
    cfg = config()
    data = load_json(ROOT / cfg["data"]["manifest"])
    raw = ROOT / data["path"]
    if raw.stat().st_size != data["bytes"] or sha256(raw) != data["sha256"]:
        raise ValueError("Frozen dataset changed")
    reference = load_json(ROOT / cfg["reference"]["manifest"])
    for name in REFERENCE_FILES:
        p = ROOT / "vendor/hlr_reference" / name
        if sha256(p) != reference["files"][name]["sha256"] or p.stat().st_size != reference["files"][name]["bytes"]:
            raise ValueError("Frozen reference source changed")
    return {"data_sha256": data["sha256"], "reference_commit": reference["commit"], "reference_license": reference["license"]}


def bootstrap(run: Run) -> None:
    from delearn.time import seconds_to_days
    cfg = config()
    import yaml
    if digest(yaml.safe_load(yaml.safe_dump(cfg))) != digest(cfg):
        raise ValueError("Config hash unstable through serialization")
    changed = {**cfg, "network_enabled": not cfg["network_enabled"]}
    if digest(changed) == digest(cfg):
        raise ValueError("Changed config has same hash")
    if seconds_to_days(86400) != 1:
        raise ValueError("Seconds/day conversion failed")
    protocol = load_json(ROOT / "experiments/e1/protocol.json")
    expected_models = {"constant", "leitner", "hlr_counts", "hlr_lex", "hlr_lemma_history", "hlr_morph_history", "hlr_history", "hlr_global_indicators"}
    if set(protocol["models"]) != expected_models or protocol["bootstrap"]["resamples"] != 5000 or protocol["primary_contrast"]["difference"] != "hlr_history - hlr_lex":
        raise ValueError("Preregistered experiment contract incomplete")
    result = {"contract": "current_checkout", "time_conversion": "86400 seconds = 1 day", "config_hash": digest(cfg), "changed_config_hash": digest(changed), "serialization": "stable", "public_scan": public_scan(), "preregistration_sha256": sha256(ROOT / "experiments/e1/protocol.json"), "resource_environment": environment_hashes(cfg, protocol), "historical_environment": "not_checked", "model_execution": "not_run"}
    save_json(run.path / "checks.json", result)
    run.log(f"Bootstrap checks passed: {result}")


def environment_hashes(cfg: dict, protocol: dict) -> dict:
    paths = {
        "dataset_recipe_sha256": cfg["data"]["manifest"],
        "reference_recipe_sha256": cfg["reference"]["manifest"],
        "uv_lock_sha256": "uv.lock",
    }
    return {
        name: {"current": sha256(ROOT / path), "historical": protocol["frozen_resources"][name]}
        for name, path in paths.items()
    }


def verify_e1_environment(run: Run, source: str) -> dict:
    """Check registered bytes against both this checkout and an explicit Git source.

    This is a resource/environment gate, not authentication of a complete fit run
    or a claim that installed packages were synchronized to the lock.
    """
    from delearn.experiments.evaluation_provenance import git_bytes

    cfg = config()
    protocol = load_json(ROOT / "experiments/e1/protocol.json")
    hashes = environment_hashes(cfg, protocol)
    result = {"contract": "frozen_e1_environment", "resource_environment": hashes, "model_execution": "not_run", "status": "checking"}
    # Save and log both sides even when authentication or comparison fails.
    save_json(run.path / "checks.json", result)
    run.log(f"Frozen E1 resource/environment hashes: {hashes}")
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--verify", "--end-of-options", source + "^{commit}"],
            cwd=ROOT, text=True,
        ).strip()
        git_bytes(commit, "experiments/e1/protocol.json", sha256(ROOT / "experiments/e1/protocol.json"))
        git_bytes(commit, "configs/e1.yaml", sha256(ROOT / "configs/e1.yaml"))
        for name, path in {
            "dataset_recipe_sha256": cfg["data"]["manifest"],
            "reference_recipe_sha256": cfg["reference"]["manifest"],
            "uv_lock_sha256": "uv.lock",
        }.items():
            git_bytes(commit, path, hashes[name]["historical"])
        result["authenticated_snapshot_commit"] = commit
        if any(pair["current"] != pair["historical"] for pair in hashes.values()):
            raise ValueError(f"Registered resource/environment hashes differ: {hashes}")
    except (ValueError, subprocess.CalledProcessError):
        result["status"] = "failed"
        save_json(run.path / "checks.json", result)
        raise
    result["status"] = "passed"
    save_json(run.path / "checks.json", result)
    return result


def verify_audit(path: Path) -> dict:
    """Independent recount uses csv, not the columnar audit implementation."""
    manifest = verify_run(path)
    if manifest.experiment != "e1-audit":
        raise ValueError("Not an audit run")
    report = load_json(path / "audit.json")
    resources = verify_resources()
    cfg = config()
    raw = ROOT / cfg["data"]["raw"]
    rows = german_rows = 0
    history_rows = []
    first_lexeme_rows = {}
    users, lexeme_ids, strings = set(), set(), set()
    full_users, full_ids, full_strings = set(), set(), set()
    sample = {r["source_row_id"]: r for r in load_json(path / "sample_rows.json")}
    if len(sample) != 20:
        raise ValueError("Expected 20 distinct deterministic raw sample rows")
    with gzip.open(raw, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if tuple(next(reader)) != COLUMNS:
            raise ValueError("Raw schema changed")
        for row_id, fields in enumerate(reader):
            if len(fields) != 12:
                raise ValueError("Unexpected raw column count")
            rows += 1
            full_users.add(fields[3]); full_ids.add(fields[6]); full_strings.add(fields[7])
            if fields[4] == "de":
                german_rows += 1
                history_rows.append((fields[3], fields[6], int(fields[1]), row_id, int(fields[8]), int(fields[9]), int(fields[10]), int(fields[11])))
                first_lexeme_rows.setdefault(fields[7], row_id)
                users.add(fields[3]); lexeme_ids.add(fields[6]); strings.add(fields[7])
            if row_id in sample and dict(zip(COLUMNS, fields)) != sample[row_id]["raw_fields"]:
                raise ValueError("Saved sample differs from raw input")
    actual = {"rows": rows, "german_rows": german_rows, "german_users": len(users), "german_lexemes": len(lexeme_ids)}
    if actual != cfg["data"]["expected"]:
        raise ValueError(f"Independent recount differs: {actual}")
    if rows != report["full"]["rows"] or german_rows != report["german"]["rows"] or len(users) != report["german"]["users"] or len(lexeme_ids) != report["german"]["lexeme_ids"] or len(strings) != report["german"]["lexeme_strings"]:
        raise ValueError("Independent counts disagree with audit")
    if (len(full_users), len(full_ids), len(full_strings)) != (report["full"]["users"], report["full"]["lexeme_ids"], report["full"]["lexeme_strings"]):
        raise ValueError("Full identity counts disagree")
    tags = source_tag_map(ROOT / "vendor/hlr_reference/lexeme_reference.txt")
    parsed = [parse_lexeme(s["raw_fields"]["lexeme_string"], tags) for s in sample.values()]
    for saved in sample.values():
        if digest(parse_lexeme(saved["raw_fields"]["lexeme_string"], tags).record()) != digest(saved["parsed_lexeme"]):
            raise ValueError("Saved parsed sample changed")
    first_parsed = [(row_id, parse_lexeme(text, tags)) for text, row_id in first_lexeme_rows.items()]
    wildcard_ids = [row_id for row_id, p in first_parsed if p.wildcard_tags]
    missing_ids = [row_id for row_id, p in first_parsed if p.surface is None and p.status == "parsed"]
    expected_sample = set()
    if wildcard_ids:
        expected_sample.add(min(wildcard_ids))
    if missing_ids:
        expected_sample.add(min(missing_ids))
    rng = np.random.Generator(np.random.PCG64(31415))
    while len(expected_sample) < 20:
        expected_sample.add(history_rows[int(rng.integers(0, german_rows))][3])
    if set(sample) != expected_sample:
        raise ValueError("Deterministic sample selectors differ")
    if report["parser"]["german"]["wildcard_rows"] and not any(p.wildcard_tags for p in parsed):
        raise ValueError("Sample missed wildcard cases")
    if report["parser"]["german"]["no_surface_rows"] and not any(p.surface is None for p in parsed):
        raise ValueError("Sample missed no-surface cases")
    exclusions = pl.read_parquet(path / "exclusions.parquet")
    if exclusions.height != report["exclusions"]["rows"] or german_rows - exclusions.height != report["german"]["retained_rows"]:
        raise ValueError("Retained/excluded denominators disagree")
    processed = ROOT / "data/processed/e1"
    processed_manifest = load_json(path / "processed_manifest.json")
    if processed_manifest["run_id"] != manifest.run_id:
        raise ValueError("Processed artifacts refer to another run")
    for name, expected in processed_manifest["files"].items():
        if sha256(path / name) != expected:
            raise ValueError("Frozen processed artifact changed")
    current = load_json(processed / "manifest.json")
    if current["run_id"] == manifest.run_id:
        for name, expected in processed_manifest["files"].items():
            if sha256(processed / name) != expected:
                raise ValueError("Current processed artifact changed")
    if pl.scan_parquet(path / "german.parquet").select(pl.len()).collect().item() != report["german"]["retained_rows"]:
        raise ValueError("Processed row count differs")
    if not all(report["expected_checks"].values()):
        raise ValueError("Unresolved expected counts")
    if report["bounds"]["impossible_rows"] or report["targets"]["above_serialization_tolerance"]:
        raise ValueError("Unresolved impossible or target-disagreement rows")
    history_rows.sort()
    prior = None
    h = {"strict_transitions": 0, "tied_transitions": 0, "insufficient_increment_rows": 0, "decreasing_seen_rows": 0, "decreasing_correct_rows": 0, "unobserved_activity_rows": 0}
    for row in history_rows:
        if prior is not None and row[:2] == prior[:2]:
            if row[2] == prior[2]:
                h["tied_transitions"] += 1
            else:
                h["strict_transitions"] += 1
                seen_gap = row[4] - prior[4] - prior[6]
                correct_gap = row[5] - prior[5] - prior[7]
                h["insufficient_increment_rows"] += seen_gap < 0 or correct_gap < 0
                h["decreasing_seen_rows"] += row[4] < prior[4]
                h["decreasing_correct_rows"] += row[5] < prior[5]
                h["unobserved_activity_rows"] += seen_gap > 0 or correct_gap > 0
        prior = row
    if any(report["history"][key] != value for key, value in h.items()):
        raise ValueError("Independent cumulative-history diagnostics disagree")
    findings = load_json(path / "findings.json")
    if h["insufficient_increment_rows"]:
        if findings["model_claims_status"] != "blocked_pending_owner_review" or report["model_claims_status"] != "blocked_pending_owner_review":
            raise ValueError("Unresolved history inconsistencies must block model claims")
    resource = ResourceManifest.model_validate(load_json(path / "duolingo.audited.resource.json"))
    if resource.row_counts != {"full": rows, "german_raw": german_rows, "german_retained": report["german"]["retained_rows"], "german_users": len(users), "german_lexemes": len(lexeme_ids)}:
        raise ValueError("Audited resource counts disagree")
    if resource.parent_manifest_hash != sha256(path / "duolingo.parent.resource.json"):
        raise ValueError("Parent resource snapshot changed")
    if resource.sha256s != [resources["data_sha256"]] or resource.provenance["audit_sha256"] != sha256(path / "audit.json"): 
        raise ValueError("Audited resource provenance differs")
    recorded_processed = load_json(path / "processed_manifest.json")
    if recorded_processed != processed_manifest:
        raise ValueError("Processed manifest differs from frozen run evidence")
    return {"independent_csv_recount": actual, "independent_history_checks": h, "model_claims_status": findings["model_claims_status"], "full_users": len(full_users), "full_lexeme_ids": len(full_ids), "full_lexeme_strings": len(full_strings), "sample_rows_verified": len(sample), **resources}
