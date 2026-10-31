"""Dictionary rows behind the grammar tasks that the pinned lexicon does not hold: plural finite present forms and masculine suffix nouns.

``data/grammar-extra-facts.json`` lists every such row with its own source, license and attribution (the same fields as the
``SourceRef`` an entry carries). The pinned lexicon, the analyzer and the older banks do not read it. ``covered`` tells whether a
source of a bank entry is one of these rows, so the packaged bank can be checked against the file.
"""
from __future__ import annotations

import json
from functools import lru_cache
from importlib.resources import files

from delearn.domain.contracts import SourceRef, require

ROW_KEYS = {"record_id", "uri", "attribution"}


@lru_cache(maxsize=1)
def packaged() -> dict:
    data = json.loads(files("delearn").joinpath("data/grammar-extra-facts.json").read_text(encoding="utf-8"))
    require(data["schema_version"] == "1.0", "Unknown grammar extra facts schema")
    for key in ("dataset", "release", "artifact_sha256", "license_id"):
        require(bool(data["source"].get(key)), f"Grammar extra facts source misses {key}")
    for kind in ("plural_forms", "suffix_nouns"):
        for row in data[kind]:
            require(ROW_KEYS <= set(row) and all(row[k] for k in ROW_KEYS), "A grammar extra fact misses its source or attribution")
    return data


def rows() -> dict[str, dict]:
    """Record id -> row, for both kinds."""
    data = packaged()
    return {row["record_id"]: row for kind in ("plural_forms", "suffix_nouns") for row in data[kind]}


def covered(source: SourceRef) -> bool:
    """True when the source is a row of the file, with every field equal to the file's."""
    row, base = rows().get(source.record_id), packaged()["source"]
    return (row is not None and source.dataset == base["dataset"] and source.release == base["release"]
            and source.artifact_sha256 == base["artifact_sha256"] and source.license_id == base["license_id"]
            and source.uri == row["uri"] and source.attribution == row["attribution"])


def is_extra(source: SourceRef) -> bool:
    """A source that should be listed in the file: a Wiktionary inflection page or a noun page of the kaikki extract."""
    return source.dataset == "kaikki" and (source.record_id.startswith("Flexion:") or source.record_id.startswith("noun:"))
