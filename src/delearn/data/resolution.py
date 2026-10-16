"""Accepted source limitations, sourced tag revision, and frozen sensitivity mask."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import polars as pl

from delearn.data.duolingo import parse_lexeme, source_tag_map
from delearn.repro import ROOT, Run, digest, load_json, save_json, sha256


def documented_tag_map() -> dict[str, str]:
    revision = load_json(ROOT / "configs/duolingo-tags-v2.json")
    tags = source_tag_map(ROOT / revision["extends"])
    for tag, declaration in revision["mappings"].items():
        coordinate = declaration["coordinate"]
        if tag in tags or tag.startswith("*") or not re.fullmatch(r"[a-z_]+:[a-z]+", coordinate):
            raise ValueError("Tag revision overrides a source declaration or has an invalid coordinate")
        tags[tag] = coordinate
    return tags


def resolve_audit(run: Run, audit_run: str) -> None:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", audit_run):
        raise ValueError("Invalid audit run ID")
    source = ROOT / "runs" / audit_run
    report = load_json(source / "audit.json")
    # Prior source inventory may legitimately differ; verify its original outputs,
    # not a claim that today's source existed during the original audit.
    index = load_json(source / "artifact_index.json")["files"]
    for name, artifact in index.items():
        if sha256(source / name) != artifact["sha256"]:
            raise ValueError("Original audit evidence changed")
    revision = load_json(ROOT / "configs/duolingo-tags-v2.json")
    dictionary = ROOT / "data/tag-sources/apertium-deu.deu.dix"
    if sha256(dictionary) != revision["source"]["sha256"]:
        raise ValueError("Pinned primary tag documentation changed or is absent")
    declarations = {e.attrib["n"]: e.attrib.get("c") for e in ET.parse(dictionary).getroot().find("sdefs")}
    for tag, entry in revision["mappings"].items():
        if declarations.get(tag) != entry["description"]:
            raise ValueError(f"Tag declaration is not supported by the pinned primary source: {tag}")
    v1 = source_tag_map(ROOT / revision["extends"])
    v2 = documented_tag_map()
    german = pl.read_parquet(source / "german.parquet")
    counts = german.group_by("lexeme_string").len().sort("lexeme_string")
    coverage = {"german_rows": german.height, "previously_unmapped_rows": 0, "rows_with_newly_mapped_tags": 0, "fully_resolved_previously_unmapped_rows": 0, "still_unmapped_rows": 0}
    remaining = Counter()
    new_tags = Counter()
    for row in counts.iter_rows(named=True):
        old = parse_lexeme(row["lexeme_string"], v1)
        new = parse_lexeme(row["lexeme_string"], v2)
        n = row["len"]
        recovered = set(old.unmapped_tags) - set(new.unmapped_tags)
        coverage["previously_unmapped_rows"] += n * bool(old.unmapped_tags)
        coverage["rows_with_newly_mapped_tags"] += n * bool(recovered)
        coverage["fully_resolved_previously_unmapped_rows"] += n * (bool(old.unmapped_tags) and not new.unmapped_tags)
        coverage["still_unmapped_rows"] += n * bool(new.unmapped_tags)
        for tag in new.unmapped_tags:
            remaining[tag] += n
        for tag in recovered:
            new_tags[tag] += n
    coverage["rows_without_unmapped_tags"] = german.height - coverage["still_unmapped_rows"]
    if coverage["previously_unmapped_rows"] != report["parser"]["german"]["unmapped_rows"]:
        raise ValueError("Tag coverage does not reproduce original audit denominator")
    # This is a sensitivity selector, not a primary exclusion or a feature.
    inconsistent = pl.read_parquet(source / "history_inconsistencies.parquet")
    pairs = inconsistent.select("user_id", "lexeme_id").unique().sort("user_id", "lexeme_id")
    excluded = german.join(pairs, on=["user_id", "lexeme_id"], how="semi").sort("source_row_id")
    pairs.write_parquet(run.path / "inconsistent_pairs.parquet")
    excluded.select("source_row_id", "user_id", "lexeme_id").write_parquet(run.path / "sensitivity_rows.parquet")
    findings = load_json(ROOT / "experiments/e1/findings.json")
    if findings["approved_by"] != "maintainer" or findings["model_claims_status"] != "unblocked":
        raise ValueError("Maintainer audit decision is absent")
    findings["tag_coverage"] = coverage
    findings["still_unmapped_tag_row_counts"] = dict(sorted(remaining.items()))
    save_json(run.path / "findings.json", findings)
    result = {"audit_run": audit_run, "original_audit_sha256": sha256(source / "audit.json"), "decisions_sha256": sha256(ROOT / "experiments/e1/findings.json"), "tag_map_sha256": sha256(ROOT / "configs/duolingo-tags-v2.json"), "source_dictionary_sha256": sha256(dictionary), "tag_coverage": coverage, "newly_mapped_tag_row_counts": dict(sorted(new_tags.items())), "still_unmapped_tag_row_counts": dict(sorted(remaining.items())), "sensitivity": {"pairs": pairs.height, "rows": excluded.height, "users_with_excluded_pairs": excluded["user_id"].n_unique(), "pairs_sha256": sha256(run.path / "inconsistent_pairs.parquet"), "rows_sha256": sha256(run.path / "sensitivity_rows.parquet"), "primary_excluded_rows": 0, "execution": "mask frozen; final test sensitivity not yet run"}, "model_claims_status": "unblocked", "german_models": "not_run"}
    save_json(run.path / "resolution.json", result)
    run.log(f"Accepted audit limitations: {result}")
