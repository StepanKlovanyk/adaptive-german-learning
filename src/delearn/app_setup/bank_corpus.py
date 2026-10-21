"""Target-aware retrieval that filters before applying the two-candidate bound."""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from collections import Counter
from contextlib import closing

from pydantic import Field, model_validator

from delearn.domain.contracts import SourceRef, Strict, require
from delearn.generation.corpus import TatoebaIndex
from delearn.generation.models import Candidate, Target, unique_span
from delearn.repro import digest

_WORD = re.compile(r"\w+", re.UNICODE)


class RetrievalHint(Strict):
    topic_keywords: list[str] = Field(default_factory=list)
    host_surfaces: list[str] = Field(default_factory=list)
    required_tokens: list[str] = Field(default_factory=list)
    required_phrases: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def token_hints(self):
        require(
            all(
                value and value == value.strip() and len(_WORD.findall(value)) == 1
                for value in self.host_surfaces
            ),
            "Each host surface hint must be one nonempty trimmed token",
        )
        require(
            all(re.fullmatch(r"\w+", value) for value in self.topic_keywords),
            "Each topic keyword must be one nonempty word",
        )
        require(
            all(
                value and value == value.strip() and len(_WORD.findall(value)) == 1
                for value in self.required_tokens
            ),
            "Each required-token hint must be one nonempty trimmed token",
        )
        require(
            all(
                value and value == value.strip() and len(value.split()) >= 2
                for value in self.required_phrases
            ),
            "Each required phrase must contain at least two trimmed words",
        )
        return self


class TargetAwareCorpus:
    """Read the pinned index in ID order, rejecting mismatches before limit=2.

    The retrieval hints are a conservative lexical/context prefilter only. Every
    returned candidate still passes the normal contract, analyzer, LanguageTool,
    and independent-judge cascade in ``GenerationService``.
    """

    def __init__(
        self, index: TatoebaIndex, hints: dict[str, dict], *, reserved_ids: set[str]
    ):
        self.index = index
        self.hints = {
            key: RetrievalHint.model_validate(value) for key, value in hints.items()
        }
        self.reserved_ids = set(reserved_ids)
        self.stats: dict[str, Counter] = {}
        self._used_sentences_by_skill: dict[str, set[str]] = {}

    @staticmethod
    def _tokens(sentence: str) -> set[str]:
        return {token.casefold() for token in _WORD.findall(sentence)}

    def search(
        self, target: Target, *, reserved_ids: set[str], limit: int = 2
    ) -> list[Candidate]:
        require(1 <= limit <= 2, "Retrieval is bounded to at most two candidates")
        hint = self.hints.get(target.target_id)
        require(hint is not None, "Missing compiler retrieval hint for target")
        excluded = self.reserved_ids | set(reserved_ids)
        parts = _WORD.findall(target.required_surface)
        require(bool(parts), "Target answer must have a searchable token")
        counts = self.stats.setdefault(target.target_id, Counter())
        accepted: list[Candidate] = []
        db_uri = self.index.path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(db_uri, uri=True)) as db:
            cursor = db.execute(
                "SELECT s.id,s.sentence,s.source "
                "FROM tokens t JOIN sentences s USING(id) "
                "WHERE t.token=? ORDER BY CAST(s.id AS INTEGER),s.id",
                (parts[0],),
            )
            for sid, sentence, source_json in cursor:
                counts["surface_hits_seen"] += 1
                if sid in excluded:
                    counts["reserved_or_excluded"] += 1
                    continue
                if len(sentence) > 240 or not 8 <= len(sentence.split()) <= 25:
                    counts["length_rejected"] += 1
                    continue
                try:
                    unique_span(sentence, target.required_surface)
                except ValueError:
                    counts["non_unique_or_absent_answer"] += 1
                    continue
                tokens = self._tokens(sentence)
                if hint.topic_keywords and not tokens.intersection(
                    keyword.casefold() for keyword in hint.topic_keywords
                ):
                    counts["topic_keyword_rejected"] += 1
                    continue
                if hint.host_surfaces and not any(
                    surface.casefold() in tokens for surface in hint.host_surfaces
                ):
                    counts["host_surface_rejected"] += 1
                    continue
                required = {token.casefold() for token in hint.required_tokens}
                if not required <= tokens:
                    counts["required_token_rejected"] += 1
                    continue
                if hint.required_phrases and not any(
                    re.search(
                        r"(?<!\w)"
                        + r"\s+".join(re.escape(part) for part in phrase.split())
                        + r"(?!\w)",
                        sentence,
                        flags=re.IGNORECASE,
                    )
                    for phrase in hint.required_phrases
                ):
                    counts["required_phrase_rejected"] += 1
                    continue
                sentence_hash = digest(
                    unicodedata.normalize("NFC", " ".join(sentence.split()))
                )
                used = self._used_sentences_by_skill.setdefault(
                    target.constraint.skill, set()
                )
                if sentence_hash in used:
                    counts["duplicate_context_rejected"] += 1
                    continue
                source = SourceRef.model_validate_json(source_json)
                if source.record_id in excluded:
                    counts["reserved_or_excluded"] += 1
                    continue
                accepted.append(
                    Candidate(
                        sentence=sentence,
                        source_kind="tatoeba",
                        sources=[source],
                        cluster_id="tatoeba:" + sid,
                    )
                )
                counts["compatible"] += 1
                used.add(sentence_hash)
                if len(accepted) == limit:
                    break
        return accepted

    def report(self) -> dict[str, dict[str, int]]:
        return {
            target_id: dict(sorted(counts.items()))
            for target_id, counts in sorted(self.stats.items())
        }
