"""Create deterministic, split-scoped label exports beside a sealed dataset."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

from pydantic import ValidationError

from .common import canonical
from .records import Label

SPLITS = ("development", "test")
EXPORT_ROOT = "gold_exports"
SCHEMA_VERSION = "1.0"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source_file(root: Path, relative: str) -> tuple[Path, bytes]:
    path = root / relative
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f"Invalid source file: {relative}")
    return resolved, resolved.read_bytes()


def _verify_source_seal(root: Path, source_bytes: dict[str, bytes]) -> bytes:
    _, sealed_bytes = _source_file(root, "sealed_manifest.json")
    sealed = json.loads(sealed_bytes)
    artifacts = sealed.get("artifacts") if isinstance(sealed, dict) else None
    if not isinstance(artifacts, list):
        raise ValueError("Invalid source seal")
    required = set(source_bytes)
    inventory = {}
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            continue
        name = artifact.get("name")
        if not isinstance(name, str) or name not in required:
            continue
        if name in inventory:
            raise ValueError("Duplicate source seal entry")
        inventory[name] = artifact
    for name, contents in source_bytes.items():
        artifact = inventory.get(name)
        if (artifact is None or artifact.get("sha256") != _sha256(contents) or
                type(artifact.get("bytes")) is not int or artifact["bytes"] != len(contents)):
            raise ValueError("Source file differs from its seal")
    return sealed_bytes


def _manifest_ids(data: bytes, split: str) -> list[str]:
    manifest = json.loads(data)
    if not isinstance(manifest, dict) or manifest.get("split") != split:
        raise ValueError(f"Split manifest mismatch: {split}")
    ids = manifest.get("example_ids")
    if (not isinstance(ids, list) or not ids or
            any(not isinstance(value, str) or not value for value in ids)):
        raise ValueError(f"Invalid split IDs: {split}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate split IDs: {split}")
    return ids


def _jsonl(rows: list[dict]) -> bytes:
    return b"".join(canonical(row).encode("utf-8") + b"\n" for row in rows)


def _write_synced(path: Path, contents: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(contents)
        stream.flush()
        os.fsync(stream.fileno())


def _manifest_bytes(value: dict) -> bytes:
    return (canonical(value) + "\n").encode("utf-8")


def _published_files(directory: Path) -> dict[str, bytes]:
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Existing export path is not a directory")
    files = {}
    for path in directory.iterdir():
        if path.is_symlink() or not path.is_file():
            raise ValueError("Existing export contains an unexpected entry")
        files[path.name] = path.read_bytes()
    return files


def _verify_existing(directory: Path, payloads: dict[str, bytes], manifest: bytes) -> None:
    actual = _published_files(directory)
    expected = {**payloads, "manifest.json": manifest}
    if actual.keys() != expected.keys() or actual != expected:
        raise ValueError("Existing export differs from deterministic output")
    parsed = json.loads(actual["manifest.json"])
    for split in SPLITS:
        entry = parsed["exports"][split]
        contents = actual[entry["file"]]
        if entry["sha256"] != _sha256(contents) or entry["bytes"] != len(contents):
            raise ValueError("Existing export manifest does not verify")


def export(data: Path) -> dict:
    """Export complete split labels without changing sealed source artifacts.

    The content-addressed destination is published by one directory rename. A
    manifest is therefore visible only together with both complete split files;
    existing exports are never overwritten.
    """
    root = data.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Data path must be a directory")

    _, labels_bytes = _source_file(root, "gold/labels.jsonl")
    source_bytes = {"gold/labels.jsonl": labels_bytes}
    manifest_ids = {}
    for split in SPLITS:
        relative = f"{split}_manifest.json"
        _, contents = _source_file(root, relative)
        source_bytes[relative] = contents
        manifest_ids[split] = _manifest_ids(contents, split)
    sealed_bytes = _verify_source_seal(root, source_bytes)

    membership = {}
    for split in SPLITS:
        for example_id in manifest_ids[split]:
            if example_id in membership:
                raise ValueError("Development and test IDs overlap")
            membership[example_id] = split

    selected: dict[str, dict[str, dict]] = {split: {} for split in SPLITS}
    seen = set()
    for line_number, line in enumerate(labels_bytes.splitlines(), start=1):
        if not line.strip():
            raise ValueError(f"Blank label row at line {line_number}")
        try:
            label = Label.model_validate_json(line)
        except (ValidationError, ValueError):
            raise ValueError(f"Invalid label row at line {line_number}") from None
        if label.example_id in seen:
            raise ValueError("Duplicate label ID")
        seen.add(label.example_id)
        expected_split = membership.get(label.example_id)
        if expected_split is None:
            if label.split in SPLITS:
                raise ValueError("Label is absent from its split manifest")
            continue
        if label.split != expected_split:
            raise ValueError("Label split membership mismatch")
        selected[expected_split][label.example_id] = label.model_dump(mode="json")

    missing = set(membership) - seen
    if missing:
        raise ValueError("Split manifest IDs are missing from labels")

    payloads = {
        f"{split}.jsonl": _jsonl([selected[split][example_id] for example_id in manifest_ids[split]])
        for split in SPLITS
    }
    source_hashes = {name: _sha256(contents) for name, contents in sorted(source_bytes.items())}
    source_hashes["sealed_manifest.json"] = _sha256(sealed_bytes)
    exports = {
        split: {
            "file": f"{split}.jsonl",
            "rows": len(manifest_ids[split]),
            "sha256": _sha256(payloads[f"{split}.jsonl"]),
            "bytes": len(payloads[f"{split}.jsonl"]),
        }
        for split in SPLITS
    }
    manifest = _manifest_bytes({
        "schema_version": SCHEMA_VERSION,
        "source_sha256": source_hashes,
        "exports": exports,
    })
    export_hash = _sha256(manifest)
    export_root = root / EXPORT_ROOT
    if export_root.exists():
        if export_root.is_symlink() or not export_root.is_dir():
            raise ValueError("Export root is not a directory")
    else:
        export_root.mkdir()
    if not export_root.resolve().is_relative_to(root):
        raise ValueError("Export root escapes the data directory")

    directory_name = export_hash
    final_directory = export_root / directory_name
    if final_directory.exists():
        _verify_existing(final_directory, payloads, manifest)
    else:
        with tempfile.TemporaryDirectory(prefix=".tmp-", dir=export_root) as temporary:
            staging = Path(temporary)
            for name in ("development.jsonl", "test.jsonl"):
                _write_synced(staging / name, payloads[name])
            _write_synced(staging / "manifest.json", manifest)
            if os.name != "nt":
                descriptor = os.open(staging, os.O_RDONLY)
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
            try:
                os.replace(staging, final_directory)
            except OSError:
                if not final_directory.exists():
                    raise
                _verify_existing(final_directory, payloads, manifest)

    relative_directory = f"{EXPORT_ROOT}/{directory_name}"
    return {
        "directory": relative_directory,
        "manifest": f"{relative_directory}/manifest.json",
        "manifest_sha256": export_hash,
        "exports": exports,
    }
