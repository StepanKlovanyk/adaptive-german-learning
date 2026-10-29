"""Inventory records: every key field carries the provenance of its value."""
from __future__ import annotations

import re
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

ProvenanceKind = Literal["wiktionary-de", "ru-pivot", "ai", "curated"]
PROVENANCE_KINDS = ("wiktionary-de", "ru-pivot", "ai", "curated")
ReflexiveCase = Literal["Akk", "Dat"]
REFLEXIVE_WORD = re.compile(r"\bsich\b")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Provenance(Strict):
    kind: ProvenanceKind
    source: str | None = None
    ai_family: str | None = None
    ai_model: str | None = None

    @model_validator(mode="after")
    def _check(self) -> Provenance:
        if self.kind == "ai":
            if not (self.ai_family and self.ai_model):
                raise ValueError("AI provenance needs the author family and model")
        elif self.ai_family or self.ai_model:
            raise ValueError("Only AI provenance names an author family and model")
        if self.kind in ("wiktionary-de", "ru-pivot") and not self.source:
            raise ValueError("Dictionary provenance needs a source reference")
        return self


class Fact(Strict):
    value: str = Field(pattern=r"\S")
    provenance: Provenance


class Evidence(Strict):
    """A dictionary candidate kept next to the chosen value; never a key."""

    source: str
    sense: str
    words: list[str]


class Sense(Strict):
    sense_id: str = Field(pattern=r"^[^#\s]+#[a-z][a-z-]*$")
    lemma: str
    pos: Literal["NOUN", "VERB"]
    construction: Fact
    reflexive_case: Fact | None  # case of the reflexive pronoun (Akk or Dat): set exactly when the construction has "sich"
    uk_to_de_prompts: list[Fact] = Field(min_length=1)
    de_to_uk_answers: list[Fact] = Field(min_length=1)
    bank_items: list[str] = Field(min_length=1)
    evidence: list[Evidence]

    @model_validator(mode="after")
    def _case_exactly_for_reflexive_senses(self) -> Sense:
        if bool(REFLEXIVE_WORD.search(self.construction.value)) != (self.reflexive_case is not None):
            raise ValueError(f"{self.sense_id}: a reflexive case is recorded exactly for constructions with 'sich'")
        if self.reflexive_case is not None and self.reflexive_case.value not in get_args(ReflexiveCase):
            raise ValueError(f"{self.sense_id}: the reflexive case must be one of {get_args(ReflexiveCase)}")
        return self


class NounFacts(Strict):
    gender: Fact
    plural: Fact


class VerbFacts(Strict):
    perfekt_aux: Fact
    partizip_ii: Fact
    praeteritum: Fact
    praesens_stem_change: Fact | None = None


class Lemma(Strict):
    pos: Literal["NOUN", "VERB"]
    lemma: str
    noun: NounFacts | None = None
    verb: VerbFacts | None = None

    @model_validator(mode="after")
    def _facts_match_pos(self) -> Lemma:
        if (self.pos == "NOUN") != (self.noun is not None) or (self.pos == "VERB") != (self.verb is not None):
            raise ValueError(f"{self.lemma}: lemma facts must match the part of speech")
        return self


class Curation(Strict):
    """One hand-written learning sense; lemma-level fields belong to the first record of a lemma.

    ``de_gloss`` pins the start of the dictionary gloss of ``de_sense``, so a reordered or changed
    extract fails the build instead of attaching translations to another meaning. ``items`` lists
    the bank item ids the sense covers; it may be omitted only when the lemma has a single sense.
    ``reflexive_case`` is the case of ``sich`` (Akk: ich freue mich; Dat: ich merke mir etwas); the
    dictionary does not list it, so it is curated for every construction with ``sich``.
    """

    pos: Literal["NOUN", "VERB"]
    lemma: str
    gloss: str = Field(pattern=r"^[a-z][a-z-]*$")
    de_sense: str | None = None
    de_gloss: str | None = None
    items: list[str] | None = None
    construction: str | None = None
    reflexive_case: ReflexiveCase | None = None
    prompts: list[str] | None = None
    answers: list[str] | None = None
    entry: int = 0
    aux: Literal["haben", "sein"] | None = None
    plural: str | None = None
    praesens: str | None = None
    no_stem_change: bool = False

    @model_validator(mode="after")
    def _sense_is_pinned(self) -> Curation:
        if (self.de_sense is None) != (self.de_gloss is None):
            raise ValueError(f"{self.lemma}#{self.gloss}: de_sense and de_gloss are set together")
        return self


class Inventory(Strict):
    schema_version: Literal["1.0"] = "1.0"
    license: str
    attribution: str
    lemmas: list[Lemma]
    senses: list[Sense]
