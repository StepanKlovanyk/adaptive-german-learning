"""Narrow, source-bound malformed-form artifacts, never edit-distance guesses."""
from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from delearn.domain.contracts import Digest, ID, Skill, SourceRef, Strict, require
from delearn.diagnosis.resources import FrozenLexicon
from delearn.repro import digest


class ErrorRule(Strict):
    rule_id: ID
    version: Literal['1.0'] = '1.0'
    lemma_id: ID
    skill: Skill
    transformation: Literal['weak_past_regularization', 'participle_affix', 'present_ending']
    source_cell_ids: list[ID]
    # The source cell's exact prefix/suffix edit is persisted, not inferred from
    # the learner string. Strong/mixed class selection is an approval decision.
    source_surface: str
    remove_prefix: str = ''
    remove_suffix: str = ''
    add_prefix: str = ''
    add_suffix: str = ''
    sources: list[SourceRef]
    supported_atom: Literal['licensed_form'] = 'licensed_form'
    approved_expected_history_targets: list[Literal['verb_form:Part']] = Field(default_factory=list)

    @model_validator(mode='after')
    def narrow_scope(self):
        expected = {'weak_past_regularization': 'praeteritum_strong', 'participle_affix': 'partizip_ii', 'present_ending': 'praesens_form'}
        require(self.skill == expected[self.transformation], 'Rule transformation/skill mismatch')
        require(bool(self.source_cell_ids) and bool(self.sources), 'Rule needs source cells and evidence')
        require(not self.approved_expected_history_targets or self.skill == 'partizip_ii', 'History mapping outside approved participle target')
        require(self.source_surface.startswith(self.remove_prefix) and self.source_surface.endswith(self.remove_suffix), 'Rule edit does not match source')
        require(len(self.remove_prefix) + len(self.remove_suffix) <= len(self.source_surface), 'Overlapping rule edit')
        require(self.malformed_surface != self.source_surface, 'Rule must change source')
        return self

    @property
    def malformed_surface(self):
        end = len(self.source_surface) - len(self.remove_suffix)
        return self.add_prefix + self.source_surface[len(self.remove_prefix):end] + self.add_suffix

    @property
    def sha256(self) -> str:
        return digest(self.model_dump(mode='json'))

    def validate_sources(self, lexicon: FrozenLexicon) -> None:
        cells = [lexicon.cell(cid) for cid in self.source_cell_ids]
        require(all(c.lemma_id == self.lemma_id for c in cells), 'Rule uses another lemma')
        require(any(c.surface == self.source_surface for c in cells), 'Rule source surface absent')


# Deliberately small approved inventory, not the full skill scope. The historical
# praeteritum_strong identifier includes non-regular strong/mixed/preterite-present
# pasts. Standard variants (wandte/wendete, sandte/sendete) are never corruptions.
# Edits apply only when their exact source-linked cell exists in the lexicon.
APPROVED_EDITS = (
    ('fahren', 'fuhr', 'fahrte', 'praeteritum_strong', 'weak_past_regularization'),
    ('gehen', 'ging', 'gehte', 'praeteritum_strong', 'weak_past_regularization'),
    ('fahren', 'gefahren', 'gefahrt', 'partizip_ii', 'participle_affix'),
    ('gehen', 'gegangen', 'gegangt', 'partizip_ii', 'participle_affix'),
    ('bezahlen', 'bezahlt', 'gebezahlt', 'partizip_ii', 'participle_affix'),
    ('studieren', 'studiert', 'gestudiert', 'partizip_ii', 'participle_affix'),
    ('fahren', 'fahre', 'fahrst', 'praesens_form', 'present_ending'),
)


def approved_rules(lexicon: FrozenLexicon) -> 'RuleBook':
    rules = []
    for lemma, correct, malformed, skill, transformation in APPROVED_EDITS:
        lemma_id = 'de:VERB:' + lemma
        cells = [c for c in lexicon.cells([lemma_id]) if c.surface == correct and c.sources]
        if not cells:
            continue
        # Store the complete exact replacement as an edit. The inventory fixes
        # its linguistic scope; this is not arbitrary distance-based correction.
        rules.append(ErrorRule(rule_id='approved-' + lemma + '-' + malformed + '-v1', lemma_id=lemma_id,
                               skill=skill, transformation=transformation, source_cell_ids=[c.cell_id for c in cells],
                               source_surface=correct, remove_prefix=correct, add_prefix=malformed,
                               sources=[s for c in cells for s in c.sources]))
    return RuleBook(rules=rules)


class RuleBook(Strict):
    policy_id: Literal['malformed_form_rules_v1'] = 'malformed_form_rules_v1'
    rules: list[ErrorRule] = Field(default_factory=list)

    @model_validator(mode='after')
    def distinct_rules(self):
        require(len({r.rule_id for r in self.rules}) == len(self.rules), 'Duplicate rule identity')
        return self

    @property
    def sha256(self) -> str:
        return digest(self.model_dump(mode='json'))

    def matches(self, surface: str, lemma_id: str, skill: str, lexicon: FrozenLexicon) -> list[ErrorRule]:
        matches = []
        for rule in self.rules:
            if rule.lemma_id == lemma_id and rule.skill == skill and rule.malformed_surface == surface:
                rule.validate_sources(lexicon)
                matches.append(rule)
        return matches
