"""Private resource bundles and strict HTTP input contracts."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from delearn.diagnosis import FrozenLexicon
from delearn.diagnosis.distractors import DistractorCertificate
from delearn.diagnosis.resources import EnumerationCertificate, SlotLicense
from delearn.diagnosis.rules import RuleBook
from delearn.domain.boundaries import validate_pair
from delearn.domain.handlers import handlers
from delearn.domain.kinds import CURRENT as KINDS
from delearn.domain.kinds import LATEST
from delearn.domain.contracts import (
    ID,
    Digest,
    Exercise,
    FormCell,
    Millis,
    Strict,
    TaskBankItem,
    Topic,
    require,
)
from delearn.learning.dose import DoseShares
from delearn.learning.predictor import Calibration, UnitEncoding
from delearn.lexical.leak import verify_composite
from delearn.lexical.models import Composite, LexicalMaterial
from delearn.translation.models import TranslationFacts


class Material(Strict):
    cells: list[FormCell]
    manifest_sha256: Digest
    licenses: list[SlotLicense]
    enumeration: list[EnumerationCertificate] = Field(default_factory=list)
    rules: RuleBook = Field(default_factory=RuleBook)
    certificates: list[DistractorCertificate] = Field(default_factory=list)
    # Translation tasks carry these facts instead of dictionary cells; absent (and not dumped) for grammar items.
    translation: TranslationFacts | None = Field(default=None, exclude_if=lambda value: value is None)
    # Lexical tasks carry the dictionary fact of their key and the certificates of their options; likewise absent otherwise.
    lexical: LexicalMaterial | None = Field(default=None, exclude_if=lambda value: value is None)

    def option_certificates(self) -> dict:
        """Certificate of every wrong option of the item, by choice id: the grammar ones and the lexical ones."""
        found = {c.choice_id: c for c in self.certificates}
        if self.lexical is not None:
            found.update({o.choice_id: o for o in self.lexical.options})
        return found

    def lexicon(self):
        return FrozenLexicon(
            self.cells,
            self.manifest_sha256,
            licenses=self.licenses,
            enumeration=self.enumeration,
        )

    def validate_for(self, item: TaskBankItem, exercise: Exercise):
        validate_pair(exercise, item)
        kind = handlers(item.target_skill)
        kind.validate_key(item.answer_key, self)
        certs = self.option_certificates()
        require(len(certs) == len(self.certificates) + (len(self.lexical.options) if self.lexical else 0), "Duplicate certificate identity")
        if kind.certify is None:
            require(
                exercise.format == "type_form" and not certs and not item.answer_key.distractors,
                "A typing-only kind carries no choices or certificates",
            )
        for tag in item.answer_key.distractors:
            require(tag.choice_id in certs, "Missing distractor certificate")
            kind.certify(item.answer_key, tag, certs[tag.choice_id], self)


class BankEntry(Strict):
    item: TaskBankItem
    exercise: Exercise
    material: Material
    # A stacked lexical task: the item stays valid for its anchor slot, and this record makes the entry a one- or two-slot task.
    composite: Composite | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _composite_checks(self):
        if self.composite is not None:
            verify_composite(self.item, self.exercise, self.material, self.composite)
        return self


class BankBundle(Strict):
    entries: list[BankEntry]


class PredictorConfig(Strict):
    model_directory: str = "data/models/hlr_history"
    model_id: Literal[
        "hlr_counts",
        "hlr_lex",
        "hlr_lemma_history",
        "hlr_morph_history",
        "hlr_history",
        "hlr_history_monotone",
        "hlr_global_indicators",
        "hlr_lex_squared",
        "hlr_history_squared",
    ] = "hlr_history"
    model_sha256: Digest
    encodings: list[UnitEncoding]
    # Engineering default from the all-validation fit; not evaluated app evidence.
    calibration: Calibration = Calibration(
        kind="logit_temperature", parameter=2.5030548448775112
    )
    # The policy every event of a database written under this setup carries. Absent (and not dumped) for the
    # original setup, so its file keeps its bytes; the stacked setup names learning_state_v2.
    learning_policy: Literal["learning_state_v1", "learning_state_v2"] = Field(
        default="learning_state_v1", exclude_if=lambda value: value == "learning_state_v1"
    )
    # Shares of introduction time per family of units, for a stacked setup; absent (and not dumped) for a setup without them,
    # which plans exactly as before.
    dose_shares: DoseShares | None = Field(default=None, exclude_if=lambda value: value is None)


class SessionInput(Strict):
    budget_seconds: Annotated[float, Field(ge=0, le=86400, allow_inf_nan=False)] = 600
    skills: list[ID] = Field(default_factory=list)  # slot kinds of the setup's registry; the setup narrows the check at the boundary
    topics: list[Topic] = Field(default_factory=list)
    unit_ids: list[ID] = Field(default_factory=list)
    format: Literal["auto", "type_form", "multiple_choice"] = "auto"

    @field_validator("skills")
    @classmethod
    def _known_kinds(cls, skills):
        require(all(skill in ALL_LABELS for skill in skills), "Unknown skill")
        return skills


class AnswerInput(Strict):
    presentation_id: ID
    exercise_id: ID
    exercise_revision: Annotated[int, Field(ge=1, le=2**63 - 1)]
    kind: Literal["text", "choice", "dont_know", "slots"]
    raw_text: Annotated[str, Field(max_length=256)] | None = None
    choice_id: ID | None = None
    # A stacked task: one value per control, a typed text or the presentation alias of a chosen option.
    values: dict[Annotated[str, Field(min_length=1, max_length=64)], Annotated[str, Field(min_length=1, max_length=256)]] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    submitted_at_ms: Millis
    elapsed_ms: Millis
    interruption_ms: Millis = 0

    @model_validator(mode="after")
    def _slot_values(self):
        require(
            (self.kind == "slots") == (self.values is not None),
            "Control values belong to a stacked answer",
        )
        if self.values is not None:
            require(
                self.raw_text is None
                and self.choice_id is None
                and 1 <= len(self.values) <= 4
                and all(v.strip() for v in self.values.values()),
                "A stacked answer carries one nonblank value per control only",
            )
        return self


class AckInput(Strict):
    received_at_ms: Millis
    # Cumulative active action duration: answer plus feedback, interruptions excluded.
    elapsed_ms: Millis
    interruption_ms: Millis = 0


class FlagInput(Strict):
    revision: Annotated[int, Field(ge=1)]
    reason: Annotated[str, Field(min_length=1, max_length=500)]
    void_evidence: bool = False


class ScopeInput(Strict):
    text: Annotated[str, Field(max_length=1000)]


# The learner's tracked skills, and every slot kind the learner can ask to practise.
SKILL_LABELS = {k.kind: k.label for k in KINDS.slot_kinds if k.skill_state}
KIND_LABELS = {k.kind: k.label for k in KINDS.slot_kinds}
# Every slot kind a stacked setup serves, the lexical ones included.
ALL_LABELS = {k.kind: k.label for k in LATEST.slot_kinds}
OUTCOMES = {
    "correct": "Правильно.",
    "incorrect": "Відповідь не збігається з очікуваною.",
    "ambiguous": "Відповідь можна прочитати по-різному, тому помилку не зараховано.",
    "unknown": "Даних замало, щоб оцінити відповідь, тому помилку не зараховано.",
    "invalid_item": "Це завдання вилучено з навчання.",
}
# Short per-skill remark in the diagnosis list; the full outcome sentence is in OUTCOMES.
DIAGNOSIS_NOTES = {
    "correct": "без помилок",
    "incorrect": "є помилка",
    "ambiguous": "відповідь неоднозначна, помилку не зараховано",
    "unknown": "замало даних, помилку не зараховано",
    "invalid_item": "завдання вилучено",
}
