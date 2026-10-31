"""Sibling/rule distractors with reproducible, current coverage certificates."""
from __future__ import annotations

from typing import Literal

from pydantic import Field

from delearn.domain.boundaries import contract_hash
from delearn.domain.contracts import (AnswerKey, Choice, Digest, FormCell, ID, Skill,
                                      Strict, TaggedDistractor, require)
from delearn.domain.normalization import check_collisions, normalize_answer
from delearn.diagnosis.text import POLICY_SHA256, diagnose_text, hard_status, validate_key
from delearn.diagnosis.resources import FrozenLexicon
from delearn.diagnosis.rules import RuleBook, approved_rules
from delearn.repro import digest


def checking_contract_hash(key: AnswerKey) -> str:
    # Excluding the certificates themselves avoids a recursive hash dependency.
    # All answer, normalization, constraint, source and context fields remain bound.
    return digest(key.model_dump(mode='json', exclude={'contract_sha256', 'distractors'}))


class DistractorCertificate(Strict):
    schema_version: Literal['1.0'] = '1.0'
    choice_id: ID
    surface: str
    checking_contract_sha256: Digest
    normalization_policy_sha256: Digest
    diagnosis_policy_sha256: Digest
    rulebook_sha256: Digest
    resource_manifest_sha256: Digest
    coverage_certificate_sha256: Digest
    source_cells: list[FormCell]
    alternative_analyses: list[FormCell]
    violated_skills: list[Skill]
    violated_constraint_ids: list[ID]
    minimal_violation_sets: list[list[ID]]
    rule_id: ID
    grammar_status: Literal['invalid', 'valid_other_construction', 'unknown']

    @property
    def sha256(self):
        return digest(self.model_dump(mode='json'))


class ChoiceSet(Strict):
    format: Literal['multiple_choice', 'type_form']
    choices: list[Choice]
    distractors: list[TaggedDistractor]
    certificates: list[DistractorCertificate]
    reason_code: ID


def certify(key: AnswerKey, surface: str, choice_id: str, lexicon: FrozenLexicon, *,
            rules: RuleBook | None = None) -> tuple[TaggedDistractor, DistractorCertificate]:
    rules = rules if rules is not None else approved_rules(lexicon)
    result = diagnose_text(key, surface, lexicon, rules=rules)
    require(result.normalized_answer == surface, 'Distractor must already be normalized')
    require(result.outcome == 'incorrect' and result.skill_scoreable, 'Distractor not certainly incompatible')
    require(len(result.certain_skills) == 1, 'Distractor requires one certain skill')
    require(len(result.minimal_violation_sets) <= 1, 'Distractor requires a single explanatory violation set')
    scope = sorted({lemma for c in key.tested_constraints for lemma in c.lookup_lemma_ids})
    lookup = lexicon.lookup(surface, scope, key.tested_constraints[0].construction, key.normalization_policy)
    require(lookup.enumeration_status == 'enumerated', 'Distractor requires exhaustive competitor enumeration')
    if lookup.cells:
        # A wrong auxiliary with a wrong person is not a clean auxiliary foil.
        # One viable reading must preserve every known, unassessed context fact;
        # other syncretic readings remain recorded in the certificate.
        clean = any(cell.cell_id in result.candidate_cell_ids and all(
            hard_status(cell, c) == 'satisfied' and all(
                getattr(cell.morph, name) == expected for name, expected in c.expected_morph.model_dump().items()
                if name not in c.assessed_feature_names and expected is not None)
            for c in key.tested_constraints) for cell in lookup.cells)
        require(clean, 'Distractor requires an additional unassessed mismatch')
    source_ids = set(result.candidate_cell_ids)
    for violation in result.violations:
        source_ids.update(violation.source_cells)
    require(bool(source_ids), 'Distractor has no source cell')
    rule_id = next((v.rule_id for v in result.violations if v.rule_id), 'sibling_paradigm_cell_v1')
    grammar = {'valid': 'valid_other_construction', 'invalid': 'invalid', 'undetermined': 'unknown'}[result.grammaticality]
    certificate = DistractorCertificate(
        choice_id=choice_id, surface=surface, checking_contract_sha256=checking_contract_hash(key),
        normalization_policy_sha256=key.normalization_policy_sha256, diagnosis_policy_sha256=POLICY_SHA256,
        rulebook_sha256=rules.sha256, resource_manifest_sha256=lexicon.manifest_sha256,
        coverage_certificate_sha256=lookup.coverage_certificate_sha256,
        source_cells=[lexicon.cell(cid) for cid in sorted(source_ids)], alternative_analyses=lookup.cells,
        violated_skills=result.certain_skills, violated_constraint_ids=[v.constraint_id for v in result.violations],
        minimal_violation_sets=result.minimal_violation_sets, rule_id=rule_id, grammar_status=grammar)
    tag = TaggedDistractor(choice_id=choice_id, surface=surface, violated_skills=certificate.violated_skills,
                          violated_constraint_ids=certificate.violated_constraint_ids, rule_id=rule_id,
                          certificate_sha256=certificate.sha256, grammar_status=grammar)
    return tag, certificate


def verify_certificate(key: AnswerKey, tag: TaggedDistractor, certificate: DistractorCertificate,
                       lexicon: FrozenLexicon, *, rules: RuleBook | None = None) -> None:
    require(tag.certificate_sha256 == certificate.sha256, 'Certificate hash mismatch')
    require(checking_contract_hash(key) == certificate.checking_contract_sha256, 'Checking contract changed')
    # Recompute with the current resources/policy, including every alternative.
    current_tag, current = certify(key, tag.surface, tag.choice_id, lexicon, rules=rules)
    require(current == certificate and current_tag == tag, 'Certificate is stale')


PASSIVE_FOILS_METHOD = 'passive_foils_v2'


def passive_aux_foils(key: AnswerKey, lexicon: FrozenLexicon) -> set[str]:
    """Wrong answers for a passive-auxiliary gap that cannot also be right.

    Offered: the form of haben in the gap's person, number and tense (indicative, and Konjunktiv II in the past), which with
    the participle reads as an active perfect or pluperfect. Never offered: a form of sein, because sein plus participle is
    a valid Zustandspassiv next to the werden passive the item asks for, and a Konjunktiv form of werden (würde, würden,
    werde), because it plus the participle is a valid passive too. A wrong-number form of werden is not a foil here: it
    breaks agreement, a fact the item does not assess, so the diagnosis cannot certify it.
    """
    (constraint,) = key.tested_constraints
    expected = constraint.expected_morph
    require(constraint.skill == 'passive_aux' and None not in (expected.person, expected.number, expected.tense),
            'Passive foils need a passive-auxiliary key with person, number and tense')
    return {cell.surface for cell in lexicon.cells(sorted(constraint.lookup_lemma_ids))
            if cell.lemma_id == 'de:AUX:haben' and cell.morph.verb_form == 'Fin'
            and (cell.morph.person, cell.morph.number, cell.morph.tense) == (expected.person, expected.number, expected.tense)
            and (cell.morph.mood == 'Ind' or expected.tense == 'Past')}


def build_choices(key: AnswerKey, lexicon: FrozenLexicon, *, rules: RuleBook | None = None,
                  max_choices: int = 4, candidates: set[str] | None = None) -> ChoiceSet:
    """Certified choices; ``candidates`` replaces the default pool of every sibling cell and approved malformed form."""
    validate_key(key, lexicon)
    require(2 <= max_choices <= 4, 'Choice count must be 2..4')
    rules = rules if rules is not None else approved_rules(lexicon)
    scope = sorted({lemma for c in key.tested_constraints for lemma in c.lookup_lemma_ids})
    if candidates is None:
        candidates = {c.surface for c in lexicon.cells(scope)}
        for c in key.tested_constraints:
            candidates.update(r.malformed_surface for r in rules.rules if r.lemma_id == c.target_lemma_id and r.skill == c.skill)
    accepted = {normalize_answer(s, key.normalization_policy)[0] for s in key.accepted_answers}
    tags, certificates = [], []
    seen = set(accepted)
    for surface in sorted(candidates):
        surface = normalize_answer(surface, key.normalization_policy)[0]
        if not surface or surface in seen:
            continue
        seen.add(surface)
        try:
            tag, certificate = certify(key, surface, 'd-' + digest(surface)[:16], lexicon, rules=rules)
        except ValueError:
            # Failure of proof is not a learner failure; try another sibling.
            continue
        tags.append(tag)
        certificates.append(certificate)
        if len(tags) == max_choices - 1:
            break
    if not tags:
        return ChoiceSet(format='type_form', choices=[], distractors=[], certificates=[], reason_code='insufficient_certified_distractors')
    choices = [Choice(choice_id='accepted', text=key.canonical_answer)] + [Choice(choice_id=t.choice_id, text=t.surface) for t in tags]
    check_collisions([c.text for c in choices], key.normalization_policy)
    return ChoiceSet(format='multiple_choice', choices=choices, distractors=tags, certificates=certificates, reason_code='certified_choices')


def attach_choices(key: AnswerKey, choices: ChoiceSet) -> AnswerKey:
    data = {**key.model_dump(), 'distractors': [d.model_dump() for d in choices.distractors]}
    provisional = AnswerKey.model_validate(data)
    return AnswerKey.model_validate({**data, 'contract_sha256': contract_hash(provisional)})
