"""Versioned domain contracts; linguistic licensing remains a resource-bound check."""
from __future__ import annotations
from functools import lru_cache
from typing import Annotated, Literal, TypedDict, get_args, get_origin
from pydantic import BaseModel, ConfigDict, Field, model_validator
import unicodedata

from delearn.repro import ResourceManifest, RunManifest
from delearn.domain.kinds import LATEST as KINDS
from delearn.domain.normalization import DEFAULT_POLICY, NormalizationPolicy, check_collisions

NonNeg = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Prob = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Finite = Annotated[float, Field(allow_inf_nan=False)]
Millis = Annotated[int, Field(ge=0)]
Count = Annotated[int, Field(ge=0)]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
ID = Annotated[str, Field(min_length=1, max_length=200)]
FormID = Annotated[str, Field(min_length=1, max_length=200, pattern=r'^[a-z][a-z0-9]*(?:\.[a-z0-9]+)*\.v1$')]
Skill = Literal[
    "noun_gender", "prep_case", "perfekt_aux", "partizip_ii",
    "praeteritum_strong", "praesens_form", "passive_aux"
]
Format = Literal["multiple_choice", "type_form"]
SourceKind = Literal["tatoeba", "llm", "curated_fixture", "lexical_inventory"]
BankStatus = Literal["draft", "validating", "ready", "pending", "quarantined", "retired"]
Topic = Literal[
    "general", "appointments", "work", "housing", "shopping", "travel",
    "authorities", "health", "job_search", "education", "finance", "children",
    "media", "lessons", "mobility",
]

SKILLS = get_args(Skill)
# Slot kinds that sub-choice evidence atoms may name besides the seven tracked skills.
LexicalSkill = Literal["translate_uk_de", "translate_de_uk", "lex_gender", "lex_plural", "lex_aux", "lex_part2", "lex_praet", "lex_praes", "lex_frame"]
# Lexical features name the sub-choices of a stacked lexical slot; they are no morphological tags of the expected reading.
LEXICAL_FEATURES = ('lexeme', 'reflexive', 'preposition', 'frame_case')
Feature = Literal['case', 'gender', 'number', 'person', 'tense', 'mood', 'verb_form', 'auxiliary', 'separable',
                  'lexeme', 'reflexive', 'preposition', 'frame_case']
Assessment = Literal['case', 'gender', 'number', 'person', 'tense', 'mood', 'verb_form', 'auxiliary', 'separable',
                     'licensed_form', 'lexeme', 'reflexive', 'preposition', 'frame_case']
Case = Literal['Nom', 'Acc', 'Dat', 'Gen']
Gender = Literal['Masc', 'Fem', 'Neut']


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def normalized(text: str) -> str:
    return unicodedata.normalize('NFC', text).strip()


def unique(values: list, label: str) -> None:
    require(len(values) == len(set(values)), f'Duplicate {label}')


@lru_cache(maxsize=256)
def _possibly_list_fields(model: type) -> tuple[str, ...]:
    # Strict scalar/Literal fields cannot contain lists. Retain every other
    # annotation conservatively, including unions and unconstrained values.
    return tuple(name for name, field in model.model_fields.items()
                 if field.annotation not in (str, int, float, bool, type(None))
                 and get_origin(field.annotation) is not Literal)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    @model_validator(mode='after')
    def canonical_sets(self):
        # Ordered lists (choices, atoms, stages, spans) deliberately retain order.
        for name in _possibly_list_fields(type(self)):
            value = getattr(self, name)
            if isinstance(value, list) and value and all(isinstance(v, str) for v in value) and name not in {'attribution', 'command', 'urls', 'sha256s'}:
                object.__setattr__(self, name, sorted(set(value)))
        return self

class SourceRef(Strict):
    dataset: str
    release: str
    record_id: str
    artifact_sha256: Digest
    license_id: str
    attribution: str
    uri: str

class Morph(Strict):
    pos: Literal["NOUN", "VERB", "AUX", "DET", "ADJ", "OTHER"]
    case: Case | None = None
    gender: Gender | None = None
    number: Literal["Sing", "Plur"] | None = None
    person: Literal[1, 2, 3] | None = None
    tense: Literal["Pres", "Past"] | None = None
    mood: Literal["Ind", "Sub", "Imp"] | None = None
    verb_form: Literal["Fin", "Inf", "Part"] | None = None
    auxiliary: Literal["haben", "sein", "werden"] | None = None
    separable: bool | None = None

class UnitRef(Strict):
    unit_id: ID
    language: Literal["de"] = "de"
    lemma_id: ID                 # language + POS + normalized lemma identity
    lemma: str
    form_id: FormID              # ordered morphological slot code, explicitly versioned
    form: Morph

    @model_validator(mode='after')
    def identity(self):
        require(self.unit_id == self.lemma_id + '|' + self.form_id, 'Unit ID must be lemma_id|form_id')
        require(self.lemma_id == 'de:' + self.form.pos + ':' + self.lemma, 'Lemma ID must be de:POS:NFC-lemma')
        require(self.lemma == normalized(self.lemma) and bool(self.lemma), 'Lemma must be nonempty NFC')
        require('|' not in self.form_id and '|' not in self.lemma_id, 'Reserved unit separator')
        return self


RULE_CELL_FORM_PREFIX = "rule."


def is_rule_cell(unit: UnitRef) -> bool:
    """A rule cell is a unit that belongs to a rule and is shared by many host words: an auxiliary, a preposition or a rule
    name as lemma and a form id that starts with ``rule.``. Its host (the word the sentence asks about) is named by the key's constraint."""
    return unit.form.pos in ("AUX", "OTHER") and unit.form_id.startswith(RULE_CELL_FORM_PREFIX)


def hint_lemma(key: AnswerKey) -> str:
    """The lemma the public exercise names: the target unit's lemma, or for a rule cell the host of the key's constraint."""
    unit = key.target_units[0]
    return key.tested_constraints[0].target_lemma_id.split(":", 2)[2] if is_rule_cell(unit) else unit.lemma


class FormCell(Strict):
    cell_id: ID
    lemma_id: ID
    surface: str
    morph: Morph
    sources: list[SourceRef]
    coverage: Literal["enumerated", "partial", "unknown"]

class Span(Strict):
    start: Count                # Unicode code points, inclusive
    end: Count                  # Unicode code points, exclusive

    @model_validator(mode='after')
    def ordered(self):
        require(self.end > self.start, 'Span must be nonempty and ordered')
        return self


class Contrasts(TypedDict, total=False):
    __pydantic_config__ = ConfigDict(extra='forbid', strict=True)
    case: Annotated[list[Case], Field(min_length=1, json_schema_extra={'uniqueItems': True})]
    gender: Annotated[list[Gender], Field(min_length=1, json_schema_extra={'uniqueItems': True})]


class Constraint(Strict):
    constraint_id: ID
    skill: ID                    # slot kind of the kind registry
    kind: ID                     # constraint kind of that slot kind
    target_lemma_id: ID          # lexical host whose knowledge is assessed
    lookup_lemma_ids: list[ID]   # lemmas of forms that can occupy this slot
    assessed_feature_names: list[Assessment]
    expected_cells: list[ID]
    expected_morph: Morph
    fixed_context_spans: list[Span]
    construction: Literal[
        "nominal", "prepositional", "present", "preterite",
        "perfect", "process_passive", "lexical"
    ]
    government_rule_id: ID | None = None
    auxiliary_license_id: ID | None = None
    evidence_sources: list[SourceRef]
    hard_context_morph: Morph | None = None
    hard_context_source_ids: list[ID] = Field(default_factory=list)
    contrasts: Contrasts = Field(default_factory=dict, exclude_if=lambda value: not value)

    @model_validator(mode='after')
    def licensed_structure(self):
        require(self.kind == KINDS.slot(self.skill).constraint_kind, 'Constraint kind differs from assessed skill')
        require(bool(self.expected_cells) and bool(self.lookup_lemma_ids), 'Expected cells and lookup lemmas required')
        require(bool(self.assessed_feature_names), 'Explicit assessed features required')
        require(all(f == 'licensed_form' or f in LEXICAL_FEATURES or getattr(self.expected_morph, f) is not None for f in self.assessed_feature_names), 'Assessed expected values must be known')
        for feature, competitors in self.contrasts.items():
            require(feature in self.assessed_feature_names, 'Contrast feature must be assessed')
            require(len(competitors) == len(set(competitors)), 'Duplicate contrast value')
            require(getattr(self.expected_morph, feature) not in competitors, 'Contrast cannot include expected value')
        object.__setattr__(self, 'contrasts', {feature: sorted(values) for feature, values in self.contrasts.items()})
        if self.hard_context_morph is not None:
            require(bool(self.hard_context_source_ids), 'Hard context needs sourced facts')
            require(all(getattr(self.hard_context_morph, f) is None for f in self.assessed_feature_names if f != 'licensed_form'), 'Assessed facts cannot be hard filters')
        if self.kind == 'governed_case':
            require(self.government_rule_id is not None, 'Government license required')
        if self.kind in {'perfect_auxiliary', 'process_passive_auxiliary'}:
            require(self.auxiliary_license_id is not None, 'Contextual auxiliary license required')
        return self


class Choice(Strict):
    choice_id: ID
    text: str

class Exercise(Strict):
    schema_version: Literal["1.0"] = "1.0"
    exercise_id: ID
    revision: Annotated[int, Field(ge=1)]
    presentation_id: ID
    format: Format
    sentence_with_marker: str   # exactly one literal {gap}
    instruction_code: ID        # instruction code of a slot kind of the kind registry
    target_lemma: str | None    # absent for kinds whose public exercise must not name the lemma
    choices: list[Choice]       # empty for type_form; 2..4 for MC
    topics: list[Topic]
    attribution: list[str]
    estimated_seconds: NonNeg
    expires_at_ms: Millis | None

    @model_validator(mode='after')
    def public_contract(self):
        require(self.sentence_with_marker.count('{gap}') == 1, 'Exactly one gap required')
        require(self.instruction_code in KINDS.instruction_codes, 'Unknown instruction code')
        if self.format == 'multiple_choice':
            require(2 <= len(self.choices) <= 4, 'Multiple choice requires 2..4 choices')
            unique([c.choice_id for c in self.choices], 'choice IDs')
            unique([normalized(c.text) for c in self.choices], 'choice surfaces')
            require(all(c.text == normalized(c.text) and c.text for c in self.choices), 'Choice text must be nonempty NFC')
        else:
            require(not self.choices, 'Typing must not carry choices')
        return self


class TaggedDistractor(Strict):
    choice_id: ID
    surface: str
    violated_skills: list[Skill]
    violated_constraint_ids: list[ID]
    rule_id: ID
    certificate_sha256: Digest
    grammar_status: Literal["invalid", "valid_other_construction", "unknown"]

class AnswerKey(Strict):
    schema_version: Literal["1.0"] = "1.0"
    key_id: ID
    exercise_id: ID
    revision: Annotated[int, Field(ge=1)]
    canonical_sentence: str
    gap_span: Span
    canonical_answer: str
    accepted_answers: list[str]
    accepted_cell_ids: list[ID]
    target_units: list[UnitRef]
    tested_constraints: list[Constraint]
    incidental_skills: list[Skill]
    distractors: list[TaggedDistractor]
    dictionary_manifest_sha256: Digest
    contract_sha256: Digest
    normalization_policy_id: ID = DEFAULT_POLICY.policy_id
    normalization_policy_sha256: Digest = DEFAULT_POLICY.sha256
    normalization_policy: NormalizationPolicy = DEFAULT_POLICY

    @model_validator(mode='after')
    def key_contract(self):
        require(self.normalization_policy_id == self.normalization_policy.policy_id and self.normalization_policy_sha256 == self.normalization_policy.sha256, 'Normalization policy hash/identity mismatch')
        check_collisions(self.accepted_answers, self.normalization_policy)
        require(self.gap_span.end <= len(self.canonical_sentence), 'Gap outside sentence')
        require(self.canonical_sentence[self.gap_span.start:self.gap_span.end] == self.canonical_answer, 'Gap differs from canonical answer')
        require(unicodedata.normalize('NFC', self.canonical_sentence) == self.canonical_sentence, 'Canonical sentence must be NFC')
        require(self.canonical_answer in self.accepted_answers, 'Canonical answer must be accepted')
        require(all(a == normalized(a) and a for a in self.accepted_answers), 'Answers must be nonempty NFC')
        require(bool(self.target_units) and bool(self.tested_constraints) and bool(self.accepted_cell_ids), 'Targets, accepted cells and constraints required')
        for constraint in self.tested_constraints:
            for span in constraint.fixed_context_spans:
                require(span.end <= len(self.canonical_sentence) and (span.end <= self.gap_span.start or span.start >= self.gap_span.end), 'Fixed context must be inside sentence and outside editable gap')
        unique([u.unit_id for u in self.target_units], 'target units')
        unique([c.constraint_id for c in self.tested_constraints], 'constraint IDs')
        require(not set(self.incidental_skills) & {c.skill for c in self.tested_constraints}, 'Tested skills cannot be incidental')
        require(all(c.target_lemma_id in {u.lemma_id for u in self.target_units} for c in self.tested_constraints)
                or (len(self.target_units) == 1 and is_rule_cell(self.target_units[0])), 'Constraint host must be a target')
        require(all(len(a) <= 256 for a in self.accepted_answers), 'Answer length exceeds submission limit')
        return self

    def masked_sentence(self) -> str:
        return self.canonical_sentence[:self.gap_span.start] + '{gap}' + self.canonical_sentence[self.gap_span.end:]


class AnswerAcceptance(Strict):
    outcome: Literal['accepted', 'accepted_with_note', 'not_accepted']
    reason_code: Literal['diagnosis_correct', 'diagnosis_incorrect', 'umlaut_transliteration',
                         'letter_case', 'noun_case', 'answer_mismatch']
    proper_spelling: str | None = None

    @model_validator(mode='after')
    def consistent(self):
        expected = ('accepted' if self.reason_code == 'diagnosis_correct' else
                    'accepted_with_note' if self.reason_code in {'umlaut_transliteration', 'letter_case'}
                    else 'not_accepted')
        require(self.outcome == expected, 'Acceptance outcome differs from reason')
        require((self.proper_spelling is not None) == (self.reason_code in {
            'umlaut_transliteration', 'letter_case', 'noun_case'}), 'Spelling reason needs the licensed spelling')
        return self


class LearnerAnswer(Strict):
    schema_version: Literal["1.0"] = "1.0"
    answer_id: ID
    presentation_id: ID
    exercise_id: ID
    exercise_revision: Annotated[int, Field(ge=1)]
    submitted_at_ms: Millis
    kind: Literal["text", "choice", "dont_know"]
    raw_text: str | None
    choice_id: ID | None
    elapsed_ms: Millis
    idempotency_key: ID
    payload_sha256: Digest
    # Absent on historical records: retain their original evidence policy.
    acceptance: AnswerAcceptance | None = None

    @model_validator(mode='after')
    def payload_kind(self):
        require((self.raw_text is not None) == (self.kind == 'text'), 'Text is required only for text answers')
        require((self.choice_id is not None) == (self.kind == 'choice'), 'Choice is required only for choice answers')
        require(self.raw_text is None or len(self.raw_text) <= 256, 'Answer exceeds 256 code points')
        return self


class Violation(Strict):
    constraint_id: ID
    skill: Skill
    expected_cell_ids: list[ID]
    candidate_cell_ids: list[ID]
    expected: Morph
    observed_candidates: list[Morph]
    rule_id: ID | None
    certainty: Literal["unique", "ambiguous", "unknown"]
    explanation_fact_codes: list[ID]
    assessed_feature_names: list[Feature] = Field(default_factory=list)
    certain_features: list[Feature] = Field(default_factory=list)
    certain_skills: list[Skill] = Field(default_factory=list)
    violated_assessment_names: list[Assessment] = Field(default_factory=list)
    source_cells: list[ID] = Field(default_factory=list)
    rule_sha256: Digest | None = None
    approved_expected_history_targets: list[Literal['verb_form:Part']] = Field(default_factory=list)

class Diagnosis(Strict):
    schema_version: Literal["1.0"] = "1.0"
    diagnosis_id: ID
    answer_id: ID
    method_version: str
    resource_manifest_sha256: Digest
    normalized_answer: str
    outcome: Literal["correct", "incorrect", "ambiguous", "unknown", "invalid_item"]
    task_compatibility: Literal["compatible", "incompatible", "undetermined"]
    grammaticality: Literal["valid", "invalid", "undetermined"]
    candidate_cell_ids: list[ID]
    violations: list[Violation]
    evidence_kind: Literal[
        "exact_key", "licensed_variant", "dictionary", "error_rule",
        "distractor_tag", "abstention", "explicit_dont_know"
    ]
    advisory_llm_call_id: ID | None
    reason_code: ID
    unit_scoreable: bool
    skill_scoreable: bool
    certain_features: list[Feature] = Field(default_factory=list)
    certain_skills: list[Skill] = Field(default_factory=list)
    raw_answer: str | None = None
    raw_to_normalized_offsets: list[Count] = Field(default_factory=list)
    analysis_sets: list[list[ID]] = Field(default_factory=list)
    minimal_violation_sets: list[list[ID]] = Field(default_factory=list)
    hard_filter_fact_ids: list[ID] = Field(default_factory=list)
    assessed_comparison_ids: list[ID] = Field(default_factory=list)
    coverage_certificate_sha256: Digest | None = None
    enumeration_status: Literal['enumerated', 'partial', 'unknown'] = 'unknown'
    normalization_policy_sha256: Digest | None = None

    @model_validator(mode='before')
    @classmethod
    def legacy_scoring_input(cls, values):
        # Read old durable records/clients without exporting the obsolete flag.
        # New records carry two required, nonnullable scoring axes.
        if isinstance(values, dict) and 'scoreable' in values:
            values = dict(values)
            legacy = values.pop('scoreable')
            require(isinstance(legacy, bool), 'Legacy scoreable must be boolean')
            if values.get('method_version') in {'paradigm_sets_v1', 'paradigm_sets_v2'} and 'unit_scoreable' in values and 'skill_scoreable' in values:
                require(legacy == (values['unit_scoreable'] and values['skill_scoreable']), 'Legacy flag differs from explicit scoring axes')
            else:
                values['unit_scoreable'] = values['skill_scoreable'] = legacy
        return values

    @property
    def scoreable(self) -> bool:
        """Deprecated Python accessor for grammatical-evidence clients."""
        return self.skill_scoreable

    @model_validator(mode='after')
    def safe_scoring(self):
        if self.evidence_kind == 'explicit_dont_know':
            require(self.outcome == 'incorrect' and self.task_compatibility == self.grammaticality == 'undetermined' and not self.violations and not self.certain_features and not self.certain_skills and self.unit_scoreable and not self.skill_scoreable and not self.scoreable and self.reason_code == 'explicit_dont_know', 'Invalid explicit dont-know evidence')
        else:
            require(self.unit_scoreable == self.skill_scoreable, 'Scoring axes differ without explicit no-recall evidence')
        if self.method_version in {'paradigm_sets_v1', 'paradigm_sets_v2'}:
            require(self.unit_scoreable is not None and self.skill_scoreable is not None, 'New diagnoses require explicit scoring axes')
            require(self.raw_answer is not None and len(self.raw_to_normalized_offsets) == len(self.raw_answer) + 1, 'Raw answer offset map is required')
            require(self.raw_to_normalized_offsets == sorted(self.raw_to_normalized_offsets)
                    and self.raw_to_normalized_offsets[0] == 0 and self.raw_to_normalized_offsets[-1] == len(self.normalized_answer), 'Invalid normalized offsets')
            require(self.normalization_policy_sha256 is not None, 'Normalization provenance is required')
            if self.outcome == 'incorrect' and self.evidence_kind != 'explicit_dont_know':
                require(bool(self.certain_skills) and set(self.certain_skills) == {s for v in self.violations for s in v.certain_skills}, 'Incorrect diagnosis requires certified skills')
                require(set(self.certain_features) == {f for v in self.violations for f in v.certain_features}, 'Primitive certainty differs from violations')
            else:
                require(not self.certain_skills and not self.certain_features and not self.violations, 'Nonviolation outcome cannot blame features or skills')
        require(self.normalized_answer == normalized(self.normalized_answer), 'Diagnosis answer must be trimmed NFC')
        if self.scoreable:
            correct = self.outcome == 'correct' and self.evidence_kind in {'exact_key', 'licensed_variant'} and self.task_compatibility == 'compatible'
            wrong = self.outcome == 'incorrect' and bool(self.violations) and all(v.certainty == 'unique' for v in self.violations) and self.evidence_kind in {'dictionary', 'error_rule', 'distractor_tag'}
            require(correct or wrong, 'Scoreable diagnosis requires licensed correctness or unique violations')
        if self.outcome in {'ambiguous', 'unknown', 'invalid_item'}:
            require(not self.scoreable, 'Unresolved outcome cannot be scored')
        return self


class EvidenceAtom(Strict):
    atom_id: ID
    unit_id: ID
    skill: Skill | LexicalSkill | None
    outcome: Literal["success", "failure", "neutral"]
    weight: Prob
    constraint_ids: list[ID]
    reason_code: ID
    assessed_feature_names: list[Feature] = Field(default_factory=list)
    assessment_id: ID | None = None
    assessed_atom_name: ID | None = None

    @model_validator(mode='after')
    def neutral_weight(self):
        require((self.outcome == 'neutral') == (self.weight == 0), 'Neutral evidence has zero weight; credited evidence has positive weight')
        require(self.skill is None or bool(self.constraint_ids), 'Skill evidence requires constraints')
        require(self.skill is None or bool(self.assessed_feature_names) or self.assessed_atom_name == 'skill_incompatibility', 'Skill evidence requires explicit assessed features')
        require(self.skill is not None or not self.assessed_feature_names, 'Unit projections cannot duplicate feature evidence')
        return self


class LearningEvent(Strict):
    schema_version: Literal["1.0"] = "1.0"
    event_id: ID
    sequence: Annotated[int, Field(ge=1)]
    occurred_at_ms: Millis
    recorded_at_ms: Millis
    kind: Literal["answer_scored", "feedback_received", "evidence_voided"]
    learner_id: Literal["local_user"] = "local_user"
    answer_id: ID
    diagnosis_id: ID | None
    item_id: ID
    item_revision: Annotated[int, Field(ge=1)]
    format: Format
    atoms: list[EvidenceAtom]
    exposure_unit_ids: list[ID]
    supersedes_event_id: ID | None
    model_policy_version: str
    previous_event_sha256: Digest | None
    event_sha256: Digest

    credit_policy: Literal['credit_policy_v1', 'credit_policy_v2'] = 'credit_policy_v1'
    history_policy: Literal['app_assessed_v1'] = 'app_assessed_v1'
    # v2 scored events only: the mode each slot of the task was presented in. Absent from v1 events and their bytes.
    presented_modes: dict[ID, Format] | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode='after')
    def event_semantics(self):
        unique([a.atom_id for a in self.atoms], 'atom identities')
        unique([(a.unit_id, a.skill, feature) for a in self.atoms for feature in (a.assessed_feature_names or [None])], 'assessed projections')
        require(self.recorded_at_ms >= self.occurred_at_ms, 'Event recorded before occurrence')
        if self.kind != 'answer_scored':
            require(not self.atoms, 'Feedback and voiding cannot add outcome atoms')
        require((self.kind == 'evidence_voided') == (self.supersedes_event_id is not None), 'Only voiding references a superseded event')
        if self.kind == 'evidence_voided':
            require(not self.exposure_unit_ids, 'Voiding cannot add exposure')
        require((self.credit_policy == 'credit_policy_v2' and self.kind == 'answer_scored') == (self.presented_modes is not None),
                'Presented slot modes belong to scored events of the v2 credit policy')
        return self


class UnitState(Strict):
    unit_id: ID
    weighted_successes: NonNeg
    weighted_failures: NonNeg
    last_exposure_at_ms: Millis | None
    introduced: bool
    half_life_days: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    feature_vector_sha256: Digest

class SkillState(Strict):
    skill: Skill
    success_mass: NonNeg
    failure_mass: NonNeg
    mass_as_of_ms: Millis
    beta: Finite
    gamma: NonNeg
    rho: Annotated[float, Field(le=0, allow_inf_nan=False)]
    lambda_per_day: NonNeg
    parameter_status: Literal["prior", "fitted"]

class HistoryEntry(Strict):
    namespace: Literal["lemma", "morph"]
    key: str
    successes: NonNeg
    failures: NonNeg

class ModelState(Strict):
    schema_version: Literal["1.0"] = "1.0"
    learner_id: Literal["local_user"] = "local_user"
    state_revision: Count
    last_event_sequence: Count
    model_artifact_sha256: Digest
    feature_schema_sha256: Digest
    event_prefix_sha256: Digest
    units: list[UnitState]
    skills: list[SkillState]
    aggregate_history: list[HistoryEntry]
    pending_feedback_answer_ids: list[ID]

    @model_validator(mode='after')
    def complete(self):
        require(sorted(s.skill for s in self.skills) == sorted(SKILLS), 'Exactly all seven skill states required')
        unique([u.unit_id for u in self.units], 'unit states')
        unique([(h.namespace, h.key) for h in self.aggregate_history], 'history entries')
        object.__setattr__(self, 'units', sorted(self.units, key=lambda u: u.unit_id))
        object.__setattr__(self, 'skills', sorted(self.skills, key=lambda s: s.skill))
        object.__setattr__(self, 'aggregate_history', sorted(self.aggregate_history, key=lambda h: (h.namespace, h.key)))
        return self


class ValidationStage(Strict):
    item_revision: Annotated[int, Field(ge=1)]
    contract_sha256: Digest
    resource_manifest_sha256: Digest
    exercise_template_sha256: Digest
    stage: Literal["contract", "analyzer", "languagetool", "judge"]
    revision: str
    result: Literal["pass", "fail", "abstain", "error", "not_run"]
    reason_codes: list[ID]
    elapsed_ms: Millis
    llm_call_id: ID | None
    evidence_artifact_sha256: Digest | None

class TaskBankItem(Strict):
    model_config = ConfigDict(json_schema_extra={
        'if': {'properties': {'status': {'const': 'ready'}}, 'required': ['status']},
        'then': {'properties': {'answer_key': {'properties': {'target_units': {'minItems': 1, 'maxItems': 1}}}}},
    })
    schema_version: Literal["1.0"] = "1.0"
    item_id: ID
    revision: Annotated[int, Field(ge=1)]
    exercise_template_sha256: Digest
    answer_key: AnswerKey
    source_kind: SourceKind
    sources: list[SourceRef]
    status: BankStatus
    validation: list[ValidationStage]
    target_skill: ID             # slot kind of the kind registry
    topics: list[Topic]
    source_sentence_cluster_id: ID
    generator_call_id: ID | None
    judge_model_identity: str | None
    created_at_ms: Millis
    updated_at_ms: Millis
    quarantine_reason: ID | None

    @model_validator(mode='after')
    def bank_status(self):
        require(self.item_id == self.answer_key.exercise_id and self.revision == self.answer_key.revision, 'Item and key revisions differ')
        require(self.updated_at_ms >= self.created_at_ms, 'Item update predates creation')
        unique([v.stage for v in self.validation], 'validation stages')
        if self.status == 'ready':
            require(len(self.answer_key.target_units) == 1, 'Ready requires exactly one target unit')
            stages = list(KINDS.slot(self.target_skill).ready_stages)
            require([v.stage for v in self.validation] == stages, 'Ready requires the ordered passing checks of its slot kind')
            # A judge may be deferred: such an item has no judge identity and is not yet certified.
            deferred = stages[-1] == 'judge' and self.validation[-1].result == 'not_run' and self.judge_model_identity is None
            require(all(v.result == 'pass' for v in (self.validation[:-1] if deferred else self.validation)), 'Ready requires the ordered passing checks of its slot kind')
            require(self.quarantine_reason is None, 'Quarantined item cannot be ready')
            require(all(v.item_revision == self.revision and v.contract_sha256 == self.answer_key.contract_sha256
                        and v.resource_manifest_sha256 == self.answer_key.dictionary_manifest_sha256
                        and v.exercise_template_sha256 == self.exercise_template_sha256 for v in self.validation), 'Ready validation must pin the current item/key/resource/template revision')
        if self.status == 'quarantined':
            require(self.quarantine_reason is not None, 'Quarantine reason required')
        require(self.target_skill in {c.skill for c in self.answer_key.tested_constraints}, 'Target skill is not tested')
        return self


class TokenUsage(Strict):
    input_total: Count | None
    input_cached: Count | None
    input_uncached: Count | None
    output_total: Count | None
    output_reasoning: Count | None
    source: Literal["provider", "tokenizer_estimate", "unknown"]

    @model_validator(mode='after')
    def subsets(self):
        if self.input_cached is not None:
            require(self.input_total is not None and self.input_cached <= self.input_total, 'Cached input exceeds total or total unknown')
        if self.input_uncached is not None:
            require(self.input_total is not None and self.input_uncached <= self.input_total, 'Uncached input exceeds total or total unknown')
        if None not in (self.input_cached, self.input_uncached, self.input_total):
            require(self.input_cached + self.input_uncached == self.input_total, 'Input token partition differs from total')
        if self.output_reasoning is not None:
            require(self.output_total is not None and self.output_reasoning <= self.output_total, 'Reasoning exceeds total or total unknown')
        if self.source == 'unknown':
            require(all(v is None for v in (self.input_total, self.input_cached, self.input_uncached, self.output_total, self.output_reasoning)), 'Unknown usage must remain null')
        return self


class CostRecord(Strict):
    currency: Literal["USD"] = "USD"
    billing_kind: Literal["metered_api", "included_plan", "local", "replay"]
    price_snapshot_id: ID | None
    accrued_usd: NonNeg | None
    estimated_upper_usd: NonNeg | None
    api_equivalent_usd: NonNeg | None
    estimate_method: str | None

class LLMCallRecord(Strict):
    schema_version: Literal["1.0"] = "1.0"
    call_id: ID
    logical_request_id: ID
    attempt_number: Annotated[int, Field(ge=1)]
    component: Literal["context", "judge", "diagnosis_baseline", "explanation", "tags", "probe"]
    run_id: ID | None
    item_id: ID | None
    route_alias: str
    provider: str
    requested_model: str
    returned_model: str | None
    model_fingerprint: str | None
    prompt_version: str
    input_sha256: Digest
    response_sha256: Digest | None
    capability_sha256: Digest
    effective_parameters_sha256: Digest
    started_at_ms: Millis
    first_byte_ms: Millis | None
    first_text_ms: Millis | None
    total_ms: Millis
    outcome: Literal["completed", "refused", "invalid_json", "incomplete", "cancelled", "error", "replayed"]
    usage: TokenUsage
    cost: CostRecord
    http_status: int | None
    provider_request_id: str | None
    error_code: str | None
    retry_of_call_id: ID | None
    replay_of_call_id: ID | None

    @model_validator(mode='after')
    def call_timing(self):
        require(self.http_status is None or 100 <= self.http_status <= 599, 'Invalid HTTP status')
        for elapsed in (self.first_byte_ms, self.first_text_ms):
            require(elapsed is None or elapsed <= self.total_ms, 'First response after completion')
        if self.first_byte_ms is not None and self.first_text_ms is not None:
            require(self.first_byte_ms <= self.first_text_ms, 'Text before first byte')
        require((self.outcome == 'replayed') == (self.replay_of_call_id is not None), 'Replay must reference original call')
        require(self.attempt_number == 1 or self.retry_of_call_id is not None, 'Retry must reference previous attempt')
        if self.outcome in {'completed', 'replayed'}:
            require(self.response_sha256 is not None, 'Completed call requires a response hash')
        return self
