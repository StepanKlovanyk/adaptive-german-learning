"""Ambiguity is preserved even when a preferred reading would be convenient."""
import pytest

from delearn.domain.contracts import AnswerKey, Constraint, Morph
from delearn.diagnosis.engine import compare, diagnose_text
from delearn.diagnosis.resources import FrozenLexicon, SlotLicense
from delearn.diagnosis.rules import RuleBook
from delearn.repro import digest
from tests.diagnosis_cases import SOURCE, all_tasks
from tests.unit.test_diagnosis_contracts import custom_same_skill, malformed_rule, reseal


def test_gender_or_case_explanations_abstain_instead_of_union_blame():
    key, lexicon, *_ = all_tasks()['prep_case'][6]  # dem, masculine dative singular
    c = key.tested_constraints[0]
    case = Constraint.model_validate({**c.model_dump(), 'hard_context_morph': Morph(pos='DET', number='Sing').model_dump()})
    gender = Constraint.model_validate({**case.model_dump(), 'constraint_id': 'gender', 'kind': 'noun_gender',
                                       'skill': 'noun_gender', 'assessed_feature_names': ['gender'], 'government_rule_id': None})
    licenses = [SlotLicense(license_id=x.government_rule_id or x.constraint_id,
                            target_lemma_id=x.target_lemma_id, construction=x.construction,
                            lookup_lemma_ids=x.lookup_lemma_ids, expected_morph=x.expected_morph,
                            context_sha256=digest(key.masked_sentence()), sources=[SOURCE])
                for x in (case, gender)]
    resource = FrozenLexicon(lexicon.cells(c.lookup_lemma_ids), lexicon.manifest_sha256,
                             licenses=licenses, enumeration=lexicon._enumeration)
    key = reseal(key, tested_constraints=[case.model_dump(), gender.model_dump()])
    result = diagnose_text(key, 'der', resource)
    assert result.outcome == 'ambiguous' and not result.unit_scoreable and not result.skill_scoreable
    assert not result.certain_features and not result.certain_skills and not result.violations
    assert len(result.minimal_violation_sets) == 2


def test_unfixed_number_and_unresolved_gender_prevent_negative_certification():
    key, lexicon, *_ = all_tasks()['prep_case'][6]
    c = key.tested_constraints[0]
    c = Constraint.model_validate({**c.model_dump(), 'hard_context_morph': None, 'hard_context_source_ids': []})
    key = reseal(key, tested_constraints=[c.model_dump()])
    result = diagnose_text(key, 'den', lexicon)
    # Accusative singular contradicts case; dative plural has unknown singular
    # noun compatibility. No negative claim is justified by discarding it.
    assert result.outcome == 'unknown' and result.reason_code == 'incomplete_dictionary_evidence'
    assert len(result.candidate_cell_ids) == 2


def test_missing_nonassessed_hard_fact_is_not_affirmative_licensing():
    key, lexicon = custom_same_skill([{'person': 3, 'number': 'Sing', 'tense': 'Pres'}])
    c = key.tested_constraints[0]
    c = Constraint.model_validate({**c.model_dump(), 'hard_context_morph': Morph(pos='VERB', mood='Ind').model_dump(),
                                   'hard_context_source_ids': ['fixed-indicative']})
    from tests.diagnosis_cases import resource
    cells = lexicon.cells(c.lookup_lemma_ids)
    cells = [x.model_copy(update={'morph': x.morph.model_copy(update={'mood': 'Ind'})}) if x.cell_id in key.accepted_cell_ids else x for x in cells]
    lexicon = resource(cells, c)
    key = reseal(key, tested_constraints=[c.model_dump()], dictionary_manifest_sha256=lexicon.manifest_sha256)
    assert diagnose_text(key, 'testform', lexicon).outcome == 'unknown'


def test_empty_sources_or_wrong_lemma_never_establish_a_reading():
    key, lexicon = custom_same_skill([{'person': 3, 'number': 'Sing', 'tense': 'Pres'}])
    c = key.tested_constraints[0]
    candidate = next(x for x in lexicon.cells(c.lookup_lemma_ids) if x.surface == 'testform')
    assert compare(candidate.model_copy(update={'sources': []}), c) == (set(), False)
    assert compare(candidate.model_copy(update={'lemma_id': 'de:VERB:anderes'}), c) == (set(), False)


def test_corroborating_rule_artifacts_do_not_create_artificial_ambiguity():
    key, lexicon, rule = malformed_rule()
    second = rule.model_copy(update={'rule_id': 'another-approval'})
    result = diagnose_text(key, 'fahrte', lexicon, rules=RuleBook(rules=[rule, second]))
    assert result.outcome == 'incorrect' and result.certain_skills == ['praeteritum_strong']
    assert result.violations[0].rule_id == 'another-approval'


def test_rule_atom_replay_mapping_is_explicit_not_observed_morphology():
    from delearn.domain.contracts import Diagnosis
    from delearn.domain.evidence import credit
    from tests.unit.test_diagnosis_contracts import answer_for, public
    key, lexicon, rule = malformed_rule('partizip_ii')
    rule = rule.model_copy(update={'approved_expected_history_targets': ['verb_form:Part']})
    result = diagnose_text(key, rule.malformed_surface, lexicon, answer_id='answer', rules=RuleBook(rules=[rule]))
    saved = Diagnosis.model_validate_json(result.model_dump_json())
    assert saved.certain_features == [] and saved.violations[0].observed_candidates == []
    atoms = credit(answer_for(key, rule.malformed_surface), saved, key, public(key))
    assert [(a.assessed_feature_names, a.outcome) for a in atoms if a.skill] == [(['verb_form'], 'failure')]
    assert saved.violations[0].rule_sha256 == rule.sha256
