"""Canonical hashing and immutable, portable run records."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any

import psutil
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[2]


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def config() -> dict:
    return yaml.safe_load((ROOT / "configs/e1.yaml").read_text(encoding="utf-8"))


def derive_seed(namespace: int, identifier: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{namespace}|{identifier}".encode()).digest()[:8], "big")


def source_inventory() -> dict[str, str]:
    paths = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT).decode().split("\0")
    return {p: sha256(ROOT / p) for p in sorted(set(paths)) if p and (ROOT / p).is_file()}


def environment() -> dict:
    return {
        "python": platform.python_version(), "implementation": platform.python_implementation(),
        "os": platform.system(), "os_release": platform.release(), "architecture": platform.machine(),
        "cpu": platform.processor(), "cpu_logical": os.cpu_count(), "ram_bytes": psutil.virtual_memory().total,
        "gpu": {"status": "not_used"},
        "thread_counts": {key: os.environ.get(key, "library_default") for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "uv_lock_sha256": sha256(ROOT / "uv.lock"),
    }


Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class ResourceManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: str = "1.0"
    dataset: str
    upstream_release: str
    downloaded_at: str
    urls: list[str]
    sha256s: list[Digest]
    byte_sizes: list[Annotated[int, Field(ge=0)]]
    license_id: str
    license_text_hash: Digest
    attribution_policy: str
    parser_sha256: Digest | None
    row_counts: dict[str, int]
    filtering_counts_by_reason: dict[str, int]
    schema_map_hash: Digest | None
    parent_manifest_hash: Digest | None = None
    provenance: dict[str, Any]

    @model_validator(mode="after")
    def matching_files(self) -> ResourceManifest:
        if not self.sha256s or len(self.sha256s) != len(self.byte_sizes):
            raise ValueError("Resource hashes and byte sizes must identify the same nonempty file list")
        if any(n < 0 for n in (*self.row_counts.values(), *self.filtering_counts_by_reason.values())):
            raise ValueError("Resource counts must be nonnegative")
        return self


class RunManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: str = "1.0"
    run_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}$")
    experiment: str
    preregistration_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    code_commit: str | None
    source_inventory_hash: Digest
    uv_lock_hash: Digest
    config_hash: Digest
    resource_manifest_hashes: dict[str, Digest]
    split_hashes: list[Digest] = []
    seeds: dict[str, int]
    environment_hash: Digest
    start: str
    end: str
    status: str
    command: list[str]
    exit_code: int
    output_hashes: dict[str, Digest]
    live_or_replay: str = "offline"
    exclusions: dict = {}


class Run:
    def __init__(self, run_id: str, kind: str, command: list[str]):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", run_id):
            raise ValueError("Invalid run ID")
        self.path = ROOT / "runs" / run_id
        self.path.mkdir(parents=True, exist_ok=False)
        self.run_id, self.kind, self.command = run_id, kind, command
        self.start = datetime.now(timezone.utc).isoformat()
        self.cfg = config()
        self.env = environment()
        self.inventory = source_inventory()
        self.messages: list[str] = []
        self.exclusions: dict = {}
        self.split_hashes: list[str] = []
        save_json(self.path / "environment.json", self.env)
        save_json(self.path / "source_inventory.json", self.inventory)
        save_json(self.path / "preregistration.json", load_json(ROOT / "experiments/e1/protocol.json"))
        (self.path / "config.resolved.yaml").write_text(yaml.safe_dump(self.cfg, sort_keys=True), encoding="utf-8")

    def __enter__(self) -> Run:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        # Record failure without swallowing it or persisting machine-local paths.
        self.finish(exit_code=0 if exc_type is None else 1, error="" if exc_type is None else exc_type.__name__, exclusions=self.exclusions)
        return False

    def log(self, text: str) -> None:
        print(text, flush=True)
        self.messages.append(text)

    def finish(self, exit_code: int = 0, error: str = "", exclusions: dict | None = None) -> None:
        (self.path / "stdout.log").write_text("\n".join(self.messages) + "\n", encoding="utf-8")
        (self.path / "stderr.log").write_text(error, encoding="utf-8")
        outputs = {p.relative_to(self.path).as_posix(): sha256(p) for p in self.path.rglob("*") if p.is_file()}
        commit = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        resources = {p.stem: sha256(p) for p in (ROOT / "fixtures/manifests").glob("*.json")}
        manifest = RunManifest(
            run_id=self.run_id, experiment=self.kind, preregistration_hash=outputs["preregistration.json"],
            code_commit=commit.stdout.strip() if commit.returncode == 0 else None,
            source_inventory_hash=digest(self.inventory), uv_lock_hash=self.env["uv_lock_sha256"],
            config_hash=digest(self.cfg), resource_manifest_hashes=resources, split_hashes=self.split_hashes, seeds=self.cfg["seeds"],
            environment_hash=digest(self.env), start=self.start, end=datetime.now(timezone.utc).isoformat(),
            status="completed" if exit_code == 0 else "failed", command=self.command,
            exit_code=exit_code, output_hashes=outputs, exclusions=exclusions or {},
            live_or_replay="explicit_fetch" if self.kind == "resources" else "offline",
        )
        save_json(self.path / "manifest.json", manifest.model_dump())
        save_json(self.path / "artifact_index.json", {
            "files": {p.relative_to(self.path).as_posix(): {"sha256": sha256(p), "bytes": p.stat().st_size} for p in sorted(self.path.rglob("*")) if p.is_file()},
            "not_applicable": {name: reason for name, reason in {"predictions.parquet": "No final prediction table for this artifact kind.", "metrics.json": "No final model metrics for this artifact kind.", "bootstrap.npz": "No bootstrap inference executed.", "stage_results.parquet": "No content validation executed.", "trajectories.parquet": "No simulation executed.", "llm_calls.parquet": "No LLM calls made."}.items() if not any(p.name == name for p in self.path.rglob("*"))},
        })


def verify_run(path: Path, *, allow_failed: bool = False) -> RunManifest:
    """Authenticate immutable bytes; failed-run access is diagnostic opt-in only."""
    m = RunManifest.model_validate(load_json(path / "manifest.json"))
    completed = m.status == "completed" and m.exit_code == 0
    recorded_failure = allow_failed and m.status == "failed" and m.exit_code == 1
    if not completed and not recorded_failure:
        raise ValueError("Run did not complete successfully")
    index = load_json(path / "artifact_index.json")["files"]
    actual = {p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()} - {"artifact_index.json"}
    if actual != set(index):
        raise ValueError("Run file inventory changed")
    for name, item in index.items():
        p = path / name
        if p.stat().st_size != item["bytes"] or sha256(p) != item["sha256"]:
            raise ValueError(f"Artifact changed: {name}")
    for name, expected in m.output_hashes.items():
        if sha256(path / name) != expected:
            raise ValueError(f"Manifest output changed: {name}")
    cfg = yaml.safe_load((path / "config.resolved.yaml").read_text(encoding="utf-8"))
    if digest(cfg) != m.config_hash or cfg["seeds"] != m.seeds:
        raise ValueError("Configuration or seeds changed")
    if sha256(path / "preregistration.json") != m.preregistration_hash:
        raise ValueError("Preregistration changed")
    if digest(load_json(path / "environment.json")) != m.environment_hash:
        raise ValueError("Environment changed")
    inv = load_json(path / "source_inventory.json")
    if digest(inv) != m.source_inventory_hash or inv != source_inventory():
        raise ValueError("Source tree differs from recorded run")
    if sha256(ROOT / "uv.lock") != m.uv_lock_hash:
        raise ValueError("Dependency lock changed")
    for name, expected in m.resource_manifest_hashes.items():
        if sha256(ROOT / f"fixtures/manifests/{name}.json") != expected:
            raise ValueError(f"Resource manifest changed: {name}")
    return m
