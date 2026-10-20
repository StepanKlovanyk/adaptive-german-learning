"""Credit projection tests use authored constraints, not a diagnosis oracle."""
import pytest

from delearn.domain.contracts import AnswerKey, Choice, Constraint, Diagnosis, Exercise, LearnerAnswer, Morph, Violation
from delearn.domain.evidence import credit
from delearn.storage.probes import example

pytestmark = pytest.mark.unit


@pytest.mark.parametrize('skill,kind,feature,morph,construction', [
    ('noun_gender', 'noun_gender', 'gender', {'gender': 'Masc', 'case': 'Nom', 'number': 'Sing'}, 'nominal'),
    ('prep_case', 'governed_case', 'case', {'case': 'Dat', 'gender': 'Masc', 'number': 'Sing'}, 'prepositional'),
    ('perfekt_aux', 'perfect_auxiliary', 'auxiliary', {'auxiliary': 'sein'}, 'perfect'),
    ('partizip_ii', 'paradigm_cell', 'verb_form', {'verb_form': 'Part'}, 'perfect'),
    ('praeteritum_strong', 'paradigm_cell', 'tense', {'tense': 'Past'}, 'preterite'),
    ('praesens_form', 'paradigm_cell', 'person', {'person': 3}, 'present'),
    ('passive_aux', 'process_passive_auxiliary', 'auxiliary', {'auxiliary': 'werden'}, 'process_passive'),
])
def test_unique_wrong_feature_only_credits_the_explicit_target(skill, kind, feature, morph, construction):
    item, exercise, _, _, answer, diagnosis = example()
    c = Constraint.model_validate({**item.answer_key.tested_constraints[0].model_dump(), 'skill': skill, 'kind': kind,
                                   'assessed_feature_names': [feature], 'expected_morph': Morph(pos='DET' if feature in {'case', 'gender'} else 'VERB', **morph).model_dump(),
                                   'construction': construction, 'government_rule_id': 'authored-government', 'auxiliary_license_id': 'authored-auxiliary'})
    key = AnswerKey.model_validate({**item.answer_key.model_dump(), 'tested_constraints': [c.model_dump()], 'incidental_skills': ['praesens_form'] if skill != 'praesens_form' else ['noun_gender']})
    violation = Violation(constraint_id=c.constraint_id, skill=skill, expected_cell_ids=c.expected_cells, candidate_cell_ids=[], expected=c.expected_morph,
                          observed_candidates=[], rule_id='authored-error-rule', certainty='unique', explanation_fact_codes=[], assessed_feature_names=[feature])
    diagnosis = Diagnosis.model_validate({**diagnosis.model_dump(), 'outcome': 'incorrect', 'task_compatibility': 'incompatible', 'grammaticality': 'undetermined',
                                         'evidence_kind': 'error_rule', 'violations': [violation.model_dump()]})
    atoms = credit(answer, diagnosis, key, exercise)
    assert [(a.skill, a.outcome, a.weight) for a in atoms] == [(None, 'failure', 1.0), (skill, 'failure', 1.0)]
    assert atoms[1].assessed_feature_names == [feature]
    assert not {a.skill for a in atoms} & set(key.incidental_skills)


@pytest.mark.parametrize('outcome', ['unknown', 'ambiguous', 'invalid_item'])
def test_unresolved_and_invalid_answers_do_not_create_failure_credit(outcome):
    item, exercise, _, _, answer, diagnosis = example()
    diagnosis = Diagnosis.model_validate({**diagnosis.model_dump(), 'outcome': outcome, 'scoreable': False, 'evidence_kind': 'abstention'})
    atoms = credit(answer, diagnosis, item.answer_key, exercise)
    assert not atoms if outcome == 'invalid_item' else all(a.outcome == 'neutral' and a.weight == 0 for a in atoms)


@pytest.mark.parametrize('choice_count', [2, 3, 4])
def test_multiple_choice_success_weight_is_single_policy(choice_count):
    item, exercise, _, _, answer, diagnosis = example()
    exercise = Exercise.model_validate({**exercise.model_dump(), 'format': 'multiple_choice',
                                       'choices': [{'choice_id': str(i), 'text': str(i)} for i in range(choice_count)]})
    atoms = credit(answer, diagnosis, item.answer_key, exercise)
    assert all(a.outcome == 'success' and a.weight == 1 - 1 / choice_count for a in atoms)


def test_multifeature_failure_cannot_invent_which_feature_failed():
    item, exercise, _, _, answer, diagnosis = example()
    c = item.answer_key.tested_constraints[0]
    c = Constraint.model_validate({**c.model_dump(), 'assessed_feature_names': ['gender', 'case']})
    key = AnswerKey.model_validate({**item.answer_key.model_dump(), 'tested_constraints': [c.model_dump()]})
    violation = Violation(constraint_id=c.constraint_id, skill=c.skill, expected_cell_ids=c.expected_cells, candidate_cell_ids=[], expected=c.expected_morph,
                          observed_candidates=[], rule_id='rule', certainty='unique', explanation_fact_codes=[])
    diagnosis = Diagnosis.model_validate({**diagnosis.model_dump(), 'outcome': 'incorrect', 'scoreable': True, 'evidence_kind': 'error_rule', 'violations': [violation.model_dump()]})
    with pytest.raises(ValueError, match='identify assessed features'):
        credit(answer, diagnosis, key, exercise)
    violation = Violation.model_validate({**violation.model_dump(), 'assessed_feature_names': ['gender']})
    diagnosis = Diagnosis.model_validate({**diagnosis.model_dump(), 'violations': [violation.model_dump()]})
    atoms = credit(answer, diagnosis, key, exercise)
    assert [(a.assessed_feature_names, a.outcome) for a in atoms if a.skill] == [(['case'], 'neutral'), (['gender'], 'failure')]
