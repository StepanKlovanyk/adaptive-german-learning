"""Audited German rows to frozen sparse features, with no predictions or scores."""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import polars as pl
from scipy import sparse

from delearn.data.resolution import documented_tag_map
from delearn.data.splits import user_split
from delearn.knowledge.history import build_history, fit_vocabulary
from delearn.reference.runner import Measurement
from delearn.repro import ROOT, Run, load_json, save_json, sha256
from delearn.verify import verify_resources


def checked_run_id(run_id: str) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", run_id):
        raise ValueError("Invalid source run ID")
    return ROOT / "runs" / run_id


def verify_original_outputs(path: Path) -> None:
    manifest = load_json(path / "manifest.json")
    if manifest["exit_code"] != 0 or manifest["status"] != "completed":
        raise ValueError("Source run did not complete")
    for name, artifact in load_json(path / "artifact_index.json")["files"].items():
        if sha256(path / name) != artifact["sha256"]:
            raise ValueError("Original source-run evidence changed")


def prepare(run: Run, seed: int, audit_run: str, resolution_run: str) -> None:
    resources = verify_resources()
    source, resolution = checked_run_id(audit_run), checked_run_id(resolution_run)
    verify_original_outputs(source)
    verify_original_outputs(resolution)
    decisions = load_json(resolution / "resolution.json")
    if decisions["audit_run"] != audit_run or decisions["original_audit_sha256"] != sha256(source / "audit.json"):
        raise ValueError("Audit resolution refers to different audited input")
    if decisions["model_claims_status"] != "unblocked" or decisions["tag_map_sha256"] != sha256(ROOT / "configs/duolingo-tags-v2.json"):
        raise ValueError("Audit decisions or sourced tag revision differ")
    if decisions["decisions_sha256"] != sha256(ROOT / "experiments/e1/findings.json"):
        raise ValueError("Maintainer decisions changed")
    with Measurement() as measurement:
        raw = pl.read_parquet(source / "german.parquet")
        if raw.height != run.cfg["data"]["expected"]["german_rows"]:
            raise ValueError("German source denominator changed")
        split = user_split(raw["user_id"].unique().to_list(), seed)
        expected = {"train": 11506, "validation": 1438, "test": 1439}
        counts = {r["split"]: r["len"] for r in split.group_by("split").len().iter_rows(named=True)}
        if counts != expected:
            raise ValueError("Registered user split differs")
        split.write_parquet(run.path / "users.parquet")
        run.split_hashes = [sha256(run.path / "users.parquet")]
        raw = raw.join(split.select("user_id", "split"), on="user_id", how="left", validate="m:1")
        tags = documented_tag_map()
        vocabulary = fit_vocabulary(raw.filter(pl.col("split") == "train"), tags)
        save_json(run.path / "vocabulary.json", vocabulary)
        summaries = {}
        for name in ("train", "validation", "test"):
            x, metadata = build_history(raw.filter(pl.col("split") == name), vocabulary, tags)
            n_users = metadata["user_id"].n_unique()
            metadata = metadata.with_columns((1 / (pl.lit(n_users, dtype=pl.Int64) * pl.len().over("user_id").cast(pl.Int64))).alias("weight"))
            if not np.isclose(metadata["weight"].sum(), 1, atol=1e-12, rtol=0):
                raise ValueError("Equal-user weights do not normalize")
            destination = run.path / name
            destination.mkdir()
            sparse.save_npz(destination / "features.npz", x, compressed=True)
            metadata.write_parquet(destination / "rows.parquet")
            summaries[name] = {"users": n_users, "rows": metadata.height, "features": x.shape[1], "nonzero_values": x.nnz, "unknown_lemma_rows": metadata["unknown_lemma"].sum(), "missing_pos_rows": metadata["missing_pos"].sum(), "unsupported_grammar_rows": metadata.filter(pl.col("unknown_lemma") & ~pl.col("missing_pos")).height, "missing_surface_rows": metadata["missing_surface"].sum(), "oov_rows": metadata["oov"].sum(), "scoring": "not_run"}
            run.log(f"Prepared {name} features without scoring: {summaries[name]}")
        sample = raw.filter(pl.col("split").is_in(["train", "validation"]))
        sample_users = sorted(sample["user_id"].unique().to_list())[:2]
        sample.filter(pl.col("user_id").is_in(sample_users)).write_parquet(run.path / "causality_sample.parquet")
        manifest = {"version": "personal-history-v1", "source": resources, "audit_run": audit_run, "audit_sha256": sha256(source / "audit.json"), "resolution_run": resolution_run, "resolution_sha256": sha256(resolution / "resolution.json"), "sensitivity_pairs_sha256": decisions["sensitivity"]["pairs_sha256"], "tag_map_sha256": sha256(ROOT / "configs/duolingo-tags-v2.json"), "users_sha256": sha256(run.path / "users.parquet"), "vocabulary_sha256": sha256(run.path / "vocabulary.json"), "features": summaries, "feature_builder_sha256": sha256(ROOT / "src/delearn/knowledge/history.py"), "test_predictions": "not_run", "test_metrics": "not_run", "files": {p.relative_to(run.path).as_posix(): sha256(p) for p in sorted(run.path.rglob("*")) if p.is_file() and p.suffix in {".npz", ".parquet"}}}
    manifest["resources"] = measurement.report()
    save_json(run.path / "features.json", manifest)
    run.log(f"Frozen feature manifest SHA-256: {sha256(run.path / 'features.json')}")


def load_feature_split(directory: Path, split: str, allow_test_features: bool = False) -> tuple[sparse.csr_matrix, pl.DataFrame]:
    if split not in {"train", "validation", "test"} or (split == "test" and not allow_test_features):
        raise PermissionError("Test data cannot be loaded by fitting or validation selection")
    x = sparse.load_npz(directory / split / "features.npz").tocsr()
    rows = pl.read_parquet(directory / split / "rows.parquet")
    if x.shape[0] != rows.height or rows["split"].unique().to_list() != [split]:
        raise ValueError("Feature split inventory differs")
    return x, rows
