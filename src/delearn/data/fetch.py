"""Explicit network acquisition with immutable checksums and local import."""
from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

from delearn.repro import ROOT, ResourceManifest, Run, digest, load_json, save_json, sha256

DOI = "doi:10.7910/DVN/N8XJME"
METADATA_URL = "https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=" + DOI
REFERENCE = "0041df0dcd436bf1b4aa7a17a020d9c670db70d8"
RAW_BASE = f"https://raw.githubusercontent.com/duolingo/halflife-regression/{REFERENCE}/"
REFERENCE_FILES = ("LICENSE.md", "README.md", "experiment.py", "evaluation.r", "lexeme_reference.txt")
DATA_NAME = "settles.acl16.learning_traces.13m.csv.gz"


def download(url: str, target: Path) -> None:
    """curl uses the host TLS trust store; fail on HTTP errors, never disable TLS."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError("Refusing to overwrite acquisition bytes")
    subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--max-time", "600", "--user-agent", "delearn-research/0.1", url, "--output", str(target)], check=True)


def validate_file(path: Path, metadata: dict, expected_sha256: str) -> None:
    if path.stat().st_size != metadata["filesize"]:
        raise ValueError("Dataset byte size differs from upstream metadata")
    with path.open("rb") as stream:
        md5 = hashlib.file_digest(stream, "md5").hexdigest()
    if metadata["checksum"] != {"type": "MD5", "value": md5}:
        raise ValueError("Dataset upstream checksum mismatch")
    if sha256(path) != expected_sha256:
        raise ValueError("Dataset frozen SHA-256 mismatch")


def import_file(source: Path, target: Path, metadata: dict, expected_sha256: str) -> None:
    validate_file(source, metadata, expected_sha256)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        validate_file(target, metadata, expected_sha256)
        return
    shutil.copyfile(source, target)
    validate_file(target, metadata, expected_sha256)


def freeze(run: Run, only: list[str], from_file: Path | None = None) -> None:
    if len(set(only)) != len(only) or set(only) - {"duolingo", "hlr_reference", "apertium_tags", "kaikki", "tatoeba", "spacy", "languagetool"}:
        raise ValueError("Unknown or duplicate resource selection")
    manifests = ROOT / "fixtures/manifests"
    if "duolingo" in only:
        recipe_path = manifests / "duolingo.json"
        recipe = load_json(recipe_path)
        acquisition = ROOT / "data/raw/duolingo"
        acquisition.mkdir(parents=True, exist_ok=True)
        metadata_path = acquisition / "dataverse.json"
        if not metadata_path.exists():
            download(METADATA_URL, metadata_path)
        meta = load_json(metadata_path)
        version = meta["data"]["latestVersion"]
        if meta["status"] != "OK" or version["versionState"] != "RELEASED":
            raise ValueError("DOI does not resolve to released data")
        if (version["versionNumber"], version["versionMinorNumber"]) != (1, 0):
            raise ValueError("DOI release differs from the frozen version")
        files = [f["dataFile"] for f in version["files"] if f["dataFile"]["filename"] == DATA_NAME and not f["restricted"]]
        if len(files) != 1:
            raise ValueError("Expected exactly one unrestricted documented dataset file")
        metadata = files[0]
        if metadata["id"] != recipe["file_id"] or metadata["filesize"] != recipe["bytes"] or metadata["checksum"] != recipe["upstream_checksum"]:
            raise ValueError("Upstream file metadata changed; explicit new resource version required")
        if "by-nc/4.0" not in version["termsOfUse"]:
            raise ValueError("Dataset license terms changed")
        raw = ROOT / recipe["path"]
        if from_file is not None:
            import_file(from_file, raw, metadata, recipe["sha256"])
        elif not raw.exists():
            download(f"https://dataverse.harvard.edu/api/access/datafile/{metadata['id']}", raw)
        validate_file(raw, metadata, recipe["sha256"])
        frozen = ResourceManifest(dataset="duolingo", upstream_release=recipe["upstream_release"], downloaded_at=run.start, urls=recipe["urls"], sha256s=[recipe["sha256"]], byte_sizes=[recipe["bytes"]], license_id=recipe["license"], license_text_hash=digest(version["termsOfUse"]), attribution_policy=recipe["attribution_policy"], parser_sha256=sha256(ROOT / "src/delearn/data/duolingo.py"), row_counts={}, filtering_counts_by_reason={}, schema_map_hash=sha256(ROOT / "src/delearn/data/duolingo.py"), provenance={"acquisition": "verified_local_import" if from_file is not None else "verified_local_cache_or_download", "metadata_sha256": sha256(metadata_path), "count_status": "not_yet_audited", "recipe_sha256": sha256(recipe_path)}).model_dump()
        save_json(run.path / "duolingo.resource.json", frozen)
        save_json(acquisition / "resource.json", frozen)
        run.log(f"duolingo: {raw.stat().st_size} bytes; SHA-256 {sha256(raw)}; upstream MD5 verified")
    if "apertium_tags" in only:
        revision = load_json(ROOT / "configs/duolingo-tags-v2.json")
        target = ROOT / "data/tag-sources/apertium-deu.deu.dix"
        if not target.exists():
            download(revision["source"]["url"], target)
        if sha256(target) != revision["source"]["sha256"]:
            raise ValueError("Primary tag documentation checksum differs")
        save_json(run.path / "apertium-tags.resource.json", {"source": revision["source"], "verified_at": run.start, "redistribution": "Dictionary stays in ignored local resources; only sourced symbol meanings are recorded publicly."})
        run.log(f"apertium_tags: primary German dictionary {revision['source']['commit']}; SHA-256 verified")
    if "hlr_reference" in only:
        recipe = load_json(manifests / "hlr_reference.json")
        if recipe["commit"] != REFERENCE or recipe["license"] != "MIT":
            raise ValueError("Reference source recipe changed")
        for name in REFERENCE_FILES:
            target = ROOT / "vendor/hlr_reference" / name
            if not target.exists():
                download(RAW_BASE + name, target)
            if sha256(target) != recipe["files"][name]["sha256"]:
                raise ValueError(f"Reference source checksum mismatch: {name}")
        license_path = ROOT / "vendor/hlr_reference/LICENSE.md"
        if "Permission is hereby granted" not in license_path.read_text(encoding="utf-8"):
            raise ValueError("Reference redistribution permission missing")
        source_manifest = ResourceManifest(dataset="hlr_reference", upstream_release=REFERENCE, downloaded_at=run.start, urls=[recipe["repository"]], sha256s=[recipe["files"][name]["sha256"] for name in REFERENCE_FILES], byte_sizes=[recipe["files"][name]["bytes"] for name in REFERENCE_FILES], license_id="MIT", license_text_hash=sha256(license_path), attribution_policy=recipe["attribution_policy"], parser_sha256=None, row_counts={}, filtering_counts_by_reason={}, schema_map_hash=None, provenance={"commit": REFERENCE, "recipe_sha256": sha256(manifests / "hlr_reference.json"), "file_order": list(REFERENCE_FILES), "redistribution": recipe["redistribution"]})
        save_json(run.path / "hlr_reference.resource.json", source_manifest.model_dump())
        run.log(f"hlr_reference: {REFERENCE}; MIT; unmodified source vendored with copyright notice")
    linguistic = [name for name in only if name in {"kaikki", "tatoeba", "spacy", "languagetool"}]
    if linguistic:
        from delearn.linguistics.resources import freeze_resources
        freeze_resources(run, linguistic)
