"""Private resource bundles and strict HTTP input contracts."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from delearn.diagnosis import FrozenLexicon, validate_key
from delearn.diagnosis.distractors import DistractorCertificate, verify_certificate
from delearn.diagnosis.resources import EnumerationCertificate, SlotLicense
from delearn.diagnosis.rules import RuleBook
from delearn.domain.boundaries import validate_pair
from delearn.domain.contracts import (
    ID,
    Digest,
    Exercise,
    FormCell,
    Millis,
    Skill,
    Strict,
    TaskBankItem,
    Topic,
    require,
)
from delearn.learning.predictor import Calibration, UnitEncoding


class Material(Strict):
    cells: list[FormCell]
    manifest_sha256: Digest
    licenses: list[SlotLicense]
    enumeration: list[EnumerationCertificate] = Field(default_factory=list)
    rules: RuleBook
    certificates: list[DistractorCertificate] = Field(default_factory=list)

    def lexicon(self):
        return FrozenLexicon(
            self.cells,
            self.manifest_sha256,
            licenses=self.licenses,
            enumeration=self.enumeration,
        )

    def validate_for(self, item: TaskBankItem, exercise: Exercise):
        validate_pair(exercise, item)
        lexicon = self.lexicon()
        validate_key(item.answer_key, lexicon)
        certs = {c.choice_id: c for c in self.certificates}
        require(len(certs) == len(self.certificates), "Duplicate certificate identity")
        for tag in item.answer_key.distractors:
            require(tag.choice_id in certs, "Missing distractor certificate")
            verify_certificate(
                item.answer_key, tag, certs[tag.choice_id], lexicon, rules=self.rules
            )


class BankEntry(Strict):
    item: TaskBankItem
    exercise: Exercise
    material: Material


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


class SessionInput(Strict):
    budget_seconds: Annotated[float, Field(ge=0, le=86400, allow_inf_nan=False)] = 600
    skills: list[Skill] = Field(default_factory=list)
    topics: list[Topic] = Field(default_factory=list)
    unit_ids: list[ID] = Field(default_factory=list)
    format: Literal["auto", "type_form", "multiple_choice"] = "auto"


class AnswerInput(Strict):
    presentation_id: ID
    exercise_id: ID
    exercise_revision: Annotated[int, Field(ge=1)]
    kind: Literal["text", "choice", "dont_know"]
    raw_text: Annotated[str, Field(max_length=256)] | None = None
    choice_id: ID | None = None
    submitted_at_ms: Millis
    elapsed_ms: Millis
    interruption_ms: Millis = 0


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


SKILL_LABELS = {
    "noun_gender": "Рід іменника",
    "prep_case": "Відмінок після прийменника",
    "perfekt_aux": "Допоміжне дієслово в Perfekt",
    "partizip_ii": "Partizip II",
    "praeteritum_strong": "Неправильні форми Präteritum",
    "praesens_form": "Форма Präsens",
    "passive_aux": "Допоміжне дієслово в пасиві",
}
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
INSTRUCTIONS = {
    "fill_gender": "Укажіть артикль за родом іменника.",
    "fill_case": "Заповніть пропуск у заданому відмінку.",
    "fill_perfekt_aux": "Укажіть допоміжне дієслово в Perfekt.",
    "fill_participle": "Уведіть Partizip II.",
    "fill_preterite": "Укажіть форму Präteritum.",
    "fill_present": "Укажіть форму Präsens.",
    "fill_process_passive_aux": "Укажіть допоміжне дієслово Vorgangspassiv.",
}
