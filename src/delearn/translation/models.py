"""Facts a translation key is checked against, and the curation that decides which senses become tasks."""
from __future__ import annotations

from typing import Literal

from pydantic import model_validator

from delearn.domain.contracts import ID, Strict, require

Direction = Literal["uk_de", "de_uk"]
UK_NORMALIZATION = "uk_text_v1"
KIND_OF = {"uk_de": "translate_uk_de", "de_uk": "translate_de_uk"}
FORM_PREFIX = {"uk_de": "meaning.ukde.", "de_uk": "meaning.deuk."}
SEPARATOR = " — "


class TranslationFacts(Strict):
    """Per-task material: what the learner sees and which answers are not dictionary translations."""

    direction: Direction
    sense_id: ID
    normalization: Literal["uk_text_v1"] = UK_NORMALIZATION
    prompt: str          # text before the gap
    display: str         # German form shown in the feedback (with the article for nouns)
    ai_answers: list[str]  # Ukrainian translations written by a model: neutral, never credit or blame

    @model_validator(mode="after")
    def _ai_answers_only_for_german_prompts(self):
        require(self.direction == "de_uk" or not self.ai_answers, "Only German-to-Ukrainian tasks have model-written answers")
        return self


class SenseCuration(Strict):
    """A hand decision on one sense: a display form the rules cannot derive, or an exclusion.

    ``attested`` quotes the de.wiktionary line (page, section, sense number) that shows the display form,
    so a curated form is a choice among what the dictionary lists, never a model's wording.
    """

    display: str | None = None
    attested: str | None = None
    exclude: Literal["grammar_function"] | None = None

    @model_validator(mode="after")
    def _one_decision(self):
        require((self.display is None) != (self.exclude is None), "A curated sense has exactly one of display and exclude")
        require((self.display is None) == (self.attested is None), "A curated display form needs its dictionary attestation")
        return self


class TranslationCuration(Strict):
    schema_version: Literal["1.0"] = "1.0"
    senses: dict[str, SenseCuration]
