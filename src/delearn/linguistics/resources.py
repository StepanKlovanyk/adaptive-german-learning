"""Checksum-pinned local acquisition for German linguistic resources."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from delearn.data.download import download
from delearn.repro import ROOT, ResourceManifest, Run, load_json, save_json, sha256

RESOURCE_NAMES = ("kaikki", "tatoeba", "spacy", "languagetool")
_SHA256 = re.compile(r"^[a-f0-9]{64}$")


def recipe_path(name: str) -> Path:
    if name not in RESOURCE_NAMES:
        raise ValueError(f"Unknown linguistic resource: {name}")
    return ROOT / "fixtures/manifests" / f"{name}.json"


def _recipe(name: str) -> dict[str, Any]:
    recipe = load_json(recipe_path(name))
    if recipe.get("dataset") != name or recipe.get("schema_version") != "1.0":
        raise ValueError(f"Invalid resource recipe identity: {name}")
    rel = Path(recipe.get("path", ""))
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Resource path must be repository-relative: {name}")
    artifacts = recipe.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError(f"Resource recipe has no artifacts: {name}")
    for item in artifacts:
        if not isinstance(item.get("filename"), str) or Path(item["filename"]).name != item["filename"]:
            raise ValueError(f"Invalid artifact filename in {name}")
        if not isinstance(item.get("url"), str) or not item["url"].startswith("https://"):
            raise ValueError(f"Resource URLs must use HTTPS: {name}")
        if not isinstance(item.get("bytes"), int) or item["bytes"] <= 0 or not _SHA256.fullmatch(item.get("sha256", "")):
            raise ValueError(f"Invalid byte size or SHA-256 in {name}")
    if not isinstance(recipe.get("license_id"), str) or not recipe.get("license_id"):
        raise ValueError(f"Resource license is required: {name}")
    if not isinstance(recipe.get("license_evidence"), str) or not recipe.get("license_evidence"):
        raise ValueError(f"Frozen license evidence is required: {name}")
    return recipe


def _artifact_path(name: str, filename: str) -> Path:
    recipe = _recipe(name)
    return ROOT / recipe["path"] / filename


def _check_artifact(target: Path, item: dict[str, Any]) -> None:
    if not target.is_file():
        raise FileNotFoundError(f"Frozen resource artifact is missing: {target.name}")
    if target.stat().st_size != item["bytes"]:
        raise ValueError(f"Frozen resource byte size mismatch: {target.name}")
    if sha256(target) != item["sha256"]:
        raise ValueError(f"Frozen resource SHA-256 mismatch: {target.name}")


def _resource_record(name: str, recipe: dict[str, Any], run: Run) -> ResourceManifest:
    files = recipe["artifacts"]
    recipe_file = recipe_path(name)
    license_hash = hashlib.sha256(recipe["license_evidence"].encode("utf-8")).hexdigest()
    return ResourceManifest(
        dataset=name,
        upstream_release=recipe["upstream_release"],
        downloaded_at=run.start,
        urls=[item["url"] for item in files],
        sha256s=[item["sha256"] for item in files],
        byte_sizes=[item["bytes"] for item in files],
        license_id=recipe["license_id"],
        license_text_hash=license_hash,
        attribution_policy=recipe["attribution_policy"],
        parser_sha256=sha256(Path(__file__)),
        row_counts={},
        filtering_counts_by_reason={},
        schema_map_hash=None,
        provenance={
            "recipe_sha256": sha256(recipe_file),
            "license_evidence_url": recipe["license_url"],
            "license_evidence_sha256": license_hash,
            "metadata": recipe.get("metadata", {}),
            "artifacts": [
                {"filename": item["filename"], "sha256": item["sha256"], "bytes": item["bytes"]}
                for item in files
            ],
        },
    )


def freeze_resources(run: Run, names: list[str]) -> None:
    if len(set(names)) != len(names) or set(names) - set(RESOURCE_NAMES):
        raise ValueError("Unknown or duplicate linguistic resource selection")
    for name in names:
        recipe = _recipe(name)
        base = ROOT / recipe["path"]
        base.mkdir(parents=True, exist_ok=True)
        for item in recipe["artifacts"]:
            target = base / item["filename"]
            if target.exists():
                _check_artifact(target, item)
            else:
                download(item["url"], target)
                _check_artifact(target, item)
        record = _resource_record(name, recipe, run)
        record_path = base / "resource.json"
        save_json(record_path, record.model_dump())
        save_json(run.path / f"{name}.resource.json", record.model_dump())
        run.log(
            f"{name}: {len(recipe['artifacts'])} artifact(s); "
            f"{sum(item['bytes'] for item in recipe['artifacts'])} bytes; "
            f"SHA-256 verified; license {recipe['license_id']}"
        )


def verify_frozen_resource(name: str) -> tuple[dict[str, Any], ResourceManifest]:
    recipe = _recipe(name)
    base = ROOT / recipe["path"]
    record_path = base / "resource.json"
    if not record_path.is_file():
        raise FileNotFoundError(f"No frozen resource record for {name}")
    try:
        record = ResourceManifest.model_validate(load_json(record_path))
    except ValidationError as exc:
        raise ValueError(f"Invalid frozen resource record for {name}") from exc
    expected = _resource_record_without_timestamp(recipe)
    if (
        record.dataset != name
        or record.upstream_release != recipe["upstream_release"]
        or record.urls != [item["url"] for item in recipe["artifacts"]]
        or record.sha256s != [item["sha256"] for item in recipe["artifacts"]]
        or record.byte_sizes != [item["bytes"] for item in recipe["artifacts"]]
        or record.license_id != recipe["license_id"]
        or record.license_text_hash != expected["license_text_hash"]
        or record.provenance.get("recipe_sha256") != sha256(recipe_path(name))
    ):
        raise ValueError(f"Frozen resource record differs from its recipe: {name}")
    for item in recipe["artifacts"]:
        _check_artifact(base / item["filename"], item)
    return recipe, record


def _resource_record_without_timestamp(recipe: dict[str, Any]) -> dict[str, str]:
    return {"license_text_hash": hashlib.sha256(recipe["license_evidence"].encode("utf-8")).hexdigest()}


def verify_all_frozen_resources() -> dict[str, Any]:
    verified = {}
    for name in RESOURCE_NAMES:
        recipe, record = verify_frozen_resource(name)
        verified[name] = {
            "upstream_release": recipe["upstream_release"],
            "artifacts": [
                {"filename": item["filename"], "bytes": item["bytes"], "sha256": item["sha256"]}
                for item in recipe["artifacts"]
            ],
            "license_id": record.license_id,
            "manifest_sha256": sha256(ROOT / recipe["path"] / "resource.json"),
        }
    return verified
