"""Strict evaluator-only records, deliberately separate from model inputs."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator
from delearn.domain.contracts import Morph, Skill, Span

Digest = str  # Digest fields below carry their JSON Schema pattern explicitly.
SHA = r"^[a-f0-9]{64}$"
Construction = Literal['nominal', 'prepositional', 'present', 'preterite', 'perfect', 'process_passive']


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)


class Fact(Strict):
    name: str
    value: str
    source: str


class Label(Strict):
    example_id: str
    source_dataset: Literal['tatoeba', 'merlin']
    source_release: str
    source_manifest_hash: str = Field(pattern=SHA)
    source_record_id: str
    writer_id: str | None
    source_cluster_id: str
    split: Literal['development', 'test', 'lemma_template_stress']
    pair_id: str
    variant: Literal['clean', 'corrupted', 'valid_alternative', 'unknown_control']
    clean_sentence: str
    candidate_sentence: str
    key_span: Span
    candidate_span: Span
    key_surface: str
    candidate_surface: str
    lemma_id: str
    required_construction: Construction
    fixed_context_facts: list[Fact]
    expected_form: Morph
    gold_outcome: Literal['correct', 'incorrect', 'ambiguous', 'unknown']
    gold_skills: list[Skill]
    merlin_broad_group: Literal['article_case', 'verb_form', 'auxiliary'] | None
    task_validity: Literal['valid', 'invalid', 'unknown']
    grammaticality: Literal['valid', 'invalid', 'unknown']
    grammar_label_strength: Literal['source_annotated', 'construction_certified', 'corpus_silver', 'unknown']
    label_origin: Literal['independent_rule', 'merlin_annotation', 'merlin_target_edit']
    rule_or_annotation_id: str
    certificate_hash: str = Field(pattern=SHA)
    background: Literal['original', 'th1_with_original_edit_reinserted']
    exclusion_reason: str | None = None

    @model_validator(mode='after')
    def aligned(self):
        if self.clean_sentence[self.key_span.start:self.key_span.end] != self.key_surface:
            raise ValueError('Key span mismatch')
        if self.candidate_sentence[self.candidate_span.start:self.candidate_span.end] != self.candidate_surface:
            raise ValueError('Candidate span mismatch')
        a, b = self.key_span, self.candidate_span
        if self.clean_sentence[:a.start] != self.candidate_sentence[:b.start] or self.clean_sentence[a.end:] != self.candidate_sentence[b.end:]:
            raise ValueError('Not a single isolated slot edit')
        if self.gold_outcome == 'correct' and self.task_validity != 'valid':
            raise ValueError('Correct label needs positive task license')
        if self.gold_skills and self.gold_outcome != 'incorrect':
            raise ValueError('Only incorrect outcomes carry skill failures')
        return self


class ModelInput(Strict):
    example_id: str
    instruction: str = 'Оцініть форму у виділеному пропуску за заданими умовами.'
    canonical_sentence: str
    candidate_sentence: str
    key_span: Span
    candidate_span: Span
    key_surface: str
    candidate_surface: str
    lemma_id: str
    required_construction: Construction
    expected_form: Morph
    fixed_context_facts: list[Fact]


class Certificate(Strict):
    pair_id: str
    rule_id: str
    template: str
    subtype: str
    source_references: list[Fact]
    original_cells: list[str]
    competing_cells: list[str]
    transformation: list[Fact]
    raw_sentence: str
    raw_to_nfc_offsets: list[int]
    original_span: Span
    changed_surface: str
    gold_outcome: Literal['incorrect', 'unknown', 'correct', 'ambiguous']
    gold_skills: list[Skill]
    coverage_note: str

    @model_validator(mode='after')
    def raw_boundaries(self):
        import unicodedata
        expected = [len(unicodedata.normalize('NFC', self.raw_sentence[:i])) for i in range(len(self.raw_sentence) + 1)]
        if self.raw_to_nfc_offsets != expected or self.original_span.end > len(self.raw_sentence):
            raise ValueError('Invalid source offset lineage')
        if not self.source_references or not self.original_cells:
            raise ValueError('Construction certificate needs source evidence')
        return self


class Artifact(Strict):
    name: str
    sha256: str = Field(pattern=SHA)
    bytes: int = Field(ge=0)


class Seal(Strict):
    schema_version: Literal['1.0'] = '1.0'
    source_commit: str
    source_tree_clean: bool
    builder_sha256: str = Field(pattern=SHA)
    python_version: str
    pydantic_version: str
    domain_contract_sha256: str = Field(pattern=SHA)
    artifacts: list[Artifact]
    examples: int = Field(ge=0)
    split_seed: Literal[1729] = 1729
    synthetic_seed: Literal[31415] = 31415
    merlin_seed: Literal[161803] = 161803
    reviewer_status: Literal['pending_independent_review', 'pending_acceptance'] = 'pending_acceptance'
    limitations: list[str]
