"""The topic of each lexical and translation lemma, read from ``lexical-topics.json``.

A lemma has the topics of its own row; the topics of the grammar sentences it happens to occur in play no part. A lemma
without a row stops the build. A lemma that no field claims is listed as ``general``.
"""
from __future__ import annotations

from importlib.resources import files
from typing import Literal

from pydantic import model_validator

from delearn.domain.contracts import Topic, require
from delearn.lexicon.models import Strict

TOPICS_PATH = files("delearn").joinpath("data/lexical-topics.json")
# The twelve fields of the DTZ (see bank-quotas.json); the topic type also has labels that no lexical lemma takes.
FIELDS = ("work", "finance", "media", "authorities", "education", "shopping", "lessons", "job_search", "children", "housing", "mobility", "health")


class Rater(Strict):
    family: str
    model: str


class LemmaTopics(Strict):
    pos: Literal["NOUN", "VERB"]
    lemma: str
    topics: list[Topic]

    @model_validator(mode="after")
    def _fields_or_general(self) -> LemmaTopics:
        require(self.topics == ["general"] or (bool(self.topics) and set(self.topics) <= set(FIELDS)),
                f"{self.lemma}: a lemma has one or more of the twelve fields, or exactly 'general'")
        return self


class LexicalTopics(Strict):
    schema_version: Literal["1.0"]
    reason: str
    raters: list[Rater]
    lemmas: list[LemmaTopics]

    @model_validator(mode="after")
    def _one_row_per_lemma(self) -> LexicalTopics:
        keys = [(row.pos, row.lemma) for row in self.lemmas]
        require(len(keys) == len(set(keys)), "A lemma has one row in the topic table")
        require(len(self.raters) >= 2, "The table names its independent raters")
        return self

    def of(self, pos: str, lemma: str) -> list[Topic]:
        """The topics of the lemma; a lemma without a row is an error."""
        for row in self.lemmas:
            if row.pos == pos and row.lemma == lemma:
                return list(row.topics)
        raise ValueError(f"{pos} {lemma}: no row in lexical-topics.json")


def load_topics() -> LexicalTopics:
    return LexicalTopics.model_validate_json(TOPICS_PATH.read_text(encoding="utf-8"))
