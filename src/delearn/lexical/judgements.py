"""Verdicts of a judge of another model family on the model-written facts the lexical tasks rely on.

A Ukrainian prompt written by a model may anchor a stacked task only when the judge accepted it; a preposition the
judge rejected is never offered as a wrong option; a frame the judge rejected is not served. The verdicts live in
``lexical-judgements.json``; each row repeats the judged text, so a changed fact is no longer covered by an old verdict.
"""
from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from delearn.domain.contracts import require
from delearn.lexical.models import FrameCase
from delearn.lexicon.facts import LexicalFacts, packaged_text
from delearn.lexicon.models import Inventory, Strict


class Verdict(Strict):
    verdict: Literal["accept", "reject"]
    reason: str

    @model_validator(mode="after")
    def _reason(self) -> Verdict:
        require(self.verdict == "accept" or bool(self.reason), "A rejection names its reason")
        return self

    @property
    def accepted(self) -> bool:
        return self.verdict == "accept"


class Judge(Strict):
    family: str
    model: str
    judged_on: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")

    @property
    def identity(self) -> str:
        return f"{self.family}/{self.model}"


class SenseJudgement(Strict):
    prompt_text: str
    prompt: Verdict
    construction: str | None  # the verb construction the frame is read from; set exactly when the sense has a frame
    frame: Verdict | None
    not_accepted: dict[str, Verdict]
    sources: list[str]

    @model_validator(mode="after")
    def _frame_parts(self) -> SenseJudgement:
        require((self.construction is None) == (self.frame is None) == (not self.not_accepted),
                "A judged frame has its construction, its verdict and its not-accepted prepositions together")
        return self


class ExcludedUnit(Strict):
    """A unit whose fact depends on the sense, so it cannot be asked about the lemma alone."""

    reason: str
    sources: list[str]

    @model_validator(mode="after")
    def _named(self) -> ExcludedUnit:
        require(bool(self.reason) and bool(self.sources), "An excluded unit names its reason and its sources")
        return self


class Judgements(Strict):
    schema_version: Literal["1.0"] = "1.0"
    judge: Judge
    excluded_units: dict[str, ExcludedUnit] = {}  # unit id -> why no task may ask it
    senses: dict[str, SenseJudgement]

    def check(self, inventory: Inventory, facts: LexicalFacts) -> None:
        """Every verdict covers exactly the fact it was given; every frame is judged; the judge is not an author."""
        known = {s.sense_id: s for s in inventory.senses}
        lemma_ids = {f"de:{row.pos}:{row.lemma}" for row in inventory.lemmas}
        require(all(unit_id.split("|")[0] in lemma_ids for unit_id in self.excluded_units), "An excluded unit names a lemma that is not in the inventory")
        require(set(self.senses) <= set(known), "A verdict names a sense that is not in the inventory")
        frames = {s.sense_id: s.frame for s in facts.senses if s.frame is not None}
        require(set(frames) <= {i for i, j in self.senses.items() if j.frame is not None}, "A frame has no verdict")
        for sense_id, row in self.senses.items():
            sense, frame = known[sense_id], frames.get(sense_id)
            prompt = sense.uk_to_de_prompts[0]
            require(row.prompt_text == prompt.value, f"{sense_id}: the verdict judged another prompt")
            require(prompt.provenance.kind != "ai" or prompt.provenance.ai_family != self.judge.family,
                    f"{sense_id}: the prompt was written by the judge's own family")
            require((frame is None) == (row.frame is None), f"{sense_id}: verdict and inventory disagree on the frame")
            if frame is not None:
                require(row.construction == sense.construction.value and set(row.not_accepted) == {f.value for f in frame.not_accepted},
                        f"{sense_id}: the verdict judged another construction or other prepositions")
                require(all(f.provenance.kind == "ai" and f.provenance.ai_family != self.judge.family for f in frame.not_accepted),
                        f"{sense_id}: a preposition was written by the judge's own family")
                # The construction the frame is read from may be model-written too: the judge is not its author, and the frame agrees with it.
                require(frame.provenance == sense.construction.provenance, f"{sense_id}: the frame and its construction differ in provenance")
                require(frame.provenance.kind != "ai" or frame.provenance.ai_family != self.judge.family,
                        f"{sense_id}: the construction was written by the judge's own family")


def load_judgements() -> Judgements:
    return Judgements.model_validate_json(packaged_text("lexical-judgements.json"))
