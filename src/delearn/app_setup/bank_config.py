"""Strict local inputs for a reproducible application-bank build."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from delearn.domain.contracts import ID, Digest, Strict, Topic, require
from delearn.repro import ROOT
from delearn.generation.content import ContentPolicy


class DictionaryInput(Strict):
    database: str
    database_sha256: Digest
    manifest: str
    manifest_sha256: Digest


class CorpusInput(Strict):
    index: str
    detailed: str
    detailed_sha256: Digest
    cc0: str
    cc0_sha256: Digest
    release: str
    manifest: str
    manifest_sha256: Digest
    reservation: str


class BankBuildConfig(Strict):
    schema_version: Literal["1.0"] = "1.0"
    cohort: ID
    database: str
    bundle: str
    dictionary: DictionaryInput
    corpus: CorpusInput
    runtime_config: str
    curriculum: str | None = None
    topics: Annotated[list[Topic], Field(min_length=1)] = Field(
        default_factory=lambda: ["general"]
    )
    minimum_contexts_per_skill: Annotated[int, Field(ge=1, le=100)] = 5
    topic_keywords: list[Annotated[str, Field(pattern=r"^\w+$")]] = Field(default_factory=list)
    content_policy: ContentPolicy | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def unique_outputs(self):
        require(self.database != self.bundle, "Database and bundle paths must differ")
        require(self.content_policy is None or self.content_policy.expected_topic in self.topics,
                "Content policy topic must be a build topic")
        return self


def expand_path(value: str, *, label: str) -> Path:
    """Expand only operator-supplied paths; never load dotenv or print values."""
    expanded = os.path.expandvars(value)
    require(
        expanded == value or ("$" not in expanded and "%" not in expanded),
        f"Unresolved environment variable in {label}",
    )
    path = Path(expanded).expanduser()
    return path if path.is_absolute() else ROOT / path


def load_build_config(path: Path) -> tuple[BankBuildConfig, dict[str, Path]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    config = BankBuildConfig.model_validate(raw)
    paths = {
        "build_config": path.resolve(),
        "database": expand_path(config.database, label="database"),
        "bundle": expand_path(config.bundle, label="bundle"),
        "dictionary_database": expand_path(
            config.dictionary.database, label="dictionary.database"
        ),
        "dictionary_manifest": expand_path(
            config.dictionary.manifest, label="dictionary.manifest"
        ),
        "corpus_index": expand_path(config.corpus.index, label="corpus.index"),
        "corpus_detailed": expand_path(config.corpus.detailed, label="corpus.detailed"),
        "corpus_cc0": expand_path(config.corpus.cc0, label="corpus.cc0"),
        "corpus_manifest": expand_path(config.corpus.manifest, label="corpus.manifest"),
        "reservation": expand_path(
            config.corpus.reservation, label="corpus.reservation"
        ),
        "runtime_config": expand_path(config.runtime_config, label="runtime_config"),
    }
    if config.curriculum is not None:
        paths["curriculum"] = expand_path(config.curriculum, label="curriculum")
    require(
        paths["database"] != paths["bundle"], "Database and bundle paths must differ"
    )
    return config, paths
