"""Inputs fixed before retrieval; model output never supplies a key or gap."""
from __future__ import annotations

import re
import unicodedata
from typing import Annotated, Literal
from pydantic import Field, model_validator

from delearn.domain.contracts import (Strict, UnitRef, Constraint, FormCell, SourceRef,
    Topic, Digest, AnswerKey, Span, Exercise, TaskBankItem, require)
from delearn.domain.boundaries import contract_hash, template_hash, validate_pair
from delearn.repro import digest

INSTRUCTIONS = dict(zip(
    ['noun_gender', 'prep_case', 'perfekt_aux', 'partizip_ii', 'praeteritum_strong', 'praesens_form', 'passive_aux'],
    ['fill_gender', 'fill_case', 'fill_perfekt_aux', 'fill_participle', 'fill_preterite', 'fill_present', 'fill_process_passive_aux']))


class ContentPolicy(Strict):
    expected_topic: Topic
    field_description: Annotated[str, Field(min_length=1, max_length=1000)]
    keyword_anchors: list[Annotated[str, Field(pattern=r'^\w+$')]] = Field(default_factory=list)
    lemma_anchors: list[Annotated[str, Field(pattern=r'^\w+$')]] = Field(default_factory=list)
    require_b1: bool = True
    generation_setting: Annotated[str, Field(min_length=1, max_length=500)] | None = Field(
        default=None, exclude_if=lambda value: value is None)
    max_rare_words: Annotated[int, Field(ge=0, le=2)] = 2

    @model_validator(mode='after')
    def explicit_anchors(self):
        require(bool(self.field_description.strip()), 'Field description required')
        require(self.generation_setting is None or bool(self.generation_setting.strip()),
                'Generation setting must be nonempty')
        require(bool(self.keyword_anchors or self.lemma_anchors), 'Explicit field anchors required')
        for anchors in (self.keyword_anchors, self.lemma_anchors):
            require(len({a.casefold() for a in anchors}) == len(anchors), 'Repeated field anchor')
        return self


class Target(Strict):
    target_id: str
    unit: UnitRef
    constraint: Constraint
    cells: Annotated[list[FormCell], Field(min_length=1)]
    required_surface: Annotated[str, Field(min_length=1, max_length=256)]
    dictionary_manifest_sha256: Digest
    topics: list[Topic] = ['general']
    fixed_argument_facts: dict[str, str] = Field(default_factory=dict)
    content_policy: ContentPolicy | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode='after')
    def fixed_key(self):
        c = self.constraint
        require(bool(self.target_id), 'Target ID required')
        require(c.target_lemma_id == self.unit.lemma_id, 'Constraint host differs from unit')
        require(not c.fixed_context_spans, 'Sentence-dependent spans cannot be frozen before search')
        require(set(c.expected_cells) == {cell.cell_id for cell in self.cells}, 'Expected cells must be exactly the selected dictionary cells')
        require(len({cell.cell_id for cell in self.cells}) == len(self.cells), 'Repeated cell')
        require(self.required_surface in self.answers, 'Required surface must be dictionary selected')
        require(bool(self.topics) and bool(c.evidence_sources), 'Topics and sourced construction required')
        require(self.content_policy is None or self.content_policy.expected_topic in self.topics,
                'Content policy topic must be a target topic')
        require(set(self.fixed_argument_facts) <= {'auxiliary', 'preposition', 'separable_particle',
                'subject', 'person', 'number', 'gender', 'case', 'government', 'construction_license'},
                'Fixed argument facts must not carry model identities, verdicts or arbitrary metadata')
        for cell in self.cells:
            require(bool(cell.sources) and all(s.license_id and s.attribution for s in cell.sources), 'Dictionary source license and attribution required')
            require(cell.lemma_id in c.lookup_lemma_ids, 'Unexpected lookup lemma')
            require(all(f == 'licensed_form' or getattr(cell.morph, f) == getattr(c.expected_morph, f) for f in c.assessed_feature_names), 'Variants differ on an assessed feature')
            require(cell.surface == unicodedata.normalize('NFC', cell.surface).strip(), 'Dictionary surfaces must be NFC')
        # Auxiliary is a joint construction license, never a Cartesian product.
        if c.auxiliary_license_id:
            require(self.fixed_argument_facts.get('auxiliary') == c.expected_morph.auxiliary, 'Explicit contextual auxiliary fact required')
        if c.government_rule_id:
            require(bool(self.fixed_argument_facts.get('preposition')), 'Explicit governing preposition required')
        return self

    @property
    def answers(self) -> list[str]:
        return sorted({cell.surface for cell in self.cells})

    @property
    def identity(self) -> str:
        return digest(self.model_dump(mode='json'))


class Candidate(Strict):
    sentence: Annotated[str, Field(min_length=1, max_length=240)]
    source_kind: Literal['tatoeba', 'llm', 'curated_fixture']
    sources: list[SourceRef]
    cluster_id: str
    generator_call_id: str | None = None
    generator_model: str | None = None


class CheckResult(Strict):
    result: Literal['pass', 'fail', 'abstain', 'error']
    reason_codes: list[str]
    evidence: dict = Field(default_factory=dict)
    call_id: str | None = None
    model_identity: str | None = None


def unique_span(sentence: str, surface: str) -> Span:
    require(sentence == unicodedata.normalize('NFC', sentence), 'Sentence must be NFC')
    require('{gap}' not in sentence, 'Sentence contains reserved marker')
    matches = list(re.finditer(r'(?<!\w)' + re.escape(surface) + r'(?!\w)', sentence))
    require(len(matches) == 1, 'Target must occur exactly once at word boundaries')
    return Span(start=matches[0].start(), end=matches[0].end())


def construct(target: Target, candidate: Candidate, item_id: str, now_ms: int) -> tuple[TaskBankItem, Exercise]:
    """Pure programmatic key and mask construction, with no generated offsets."""
    target = Target.model_validate_json(target.model_dump_json())
    span = unique_span(candidate.sentence, target.required_surface)
    require(8 <= len(candidate.sentence.split()) <= 25, 'Context outside frozen short-sentence range')
    require(candidate.source_kind == 'llm' or bool(candidate.sources), 'Corpus provenance required')
    for source in candidate.sources:
        require(bool(source.license_id and source.attribution and source.uri and source.record_id), 'Source license/provenance missing')
        if candidate.source_kind == 'tatoeba':
            require(source.dataset == 'tatoeba' and source.license_id in {'CC0-1.0', 'CC-BY-2.0-FR'}, 'Unsupported corpus license')
    key = AnswerKey(key_id=item_id + ':key', exercise_id=item_id, revision=1,
        canonical_sentence=candidate.sentence, gap_span=span, canonical_answer=target.required_surface,
        accepted_answers=target.answers, accepted_cell_ids=[c.cell_id for c in target.cells],
        target_units=[target.unit], tested_constraints=[target.constraint], incidental_skills=[], distractors=[],
        dictionary_manifest_sha256=target.dictionary_manifest_sha256, contract_sha256='0' * 64)
    key = AnswerKey.model_validate({**key.model_dump(), 'contract_sha256': contract_hash(key)})
    # Target validation establishes lexical cells and the sourced expected tuple.
    # It does not impersonate a contextual semantic license: analyzer and judge
    # must affirm the actual sentence and every variant before publication.
    require(set(key.accepted_cell_ids) == {c.cell_id for c in target.cells}, 'Unrepresented accepted cell')
    require(all(c.surface in key.accepted_answers for c in target.cells), 'Unrepresented accepted surface')
    exercise = Exercise(exercise_id=item_id, revision=1, presentation_id='template', format='type_form',
        sentence_with_marker=key.masked_sentence(), instruction_code=INSTRUCTIONS[target.constraint.skill],
        target_lemma=target.unit.lemma, choices=[], topics=target.topics,
        attribution=sorted({s.attribution for s in candidate.sources + [s for c in target.cells for s in c.sources]}),
        estimated_seconds=35.0, expires_at_ms=None)
    item = TaskBankItem(item_id=item_id, revision=1, exercise_template_sha256=template_hash(exercise), answer_key=key,
        source_kind=candidate.source_kind, sources=candidate.sources, status='validating', validation=[],
        target_skill=target.constraint.skill, topics=target.topics, source_sentence_cluster_id=candidate.cluster_id,
        generator_call_id=candidate.generator_call_id, judge_model_identity=None,
        created_at_ms=now_ms, updated_at_ms=now_ms, quarantine_reason=None)
    validate_pair(exercise, item)
    return item, exercise
