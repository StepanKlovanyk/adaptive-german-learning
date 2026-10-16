"""Balanced handcrafted controls across every supported skill family."""
import pytest

from delearn.domain.contracts import Diagnosis
from delearn.diagnosis.engine import diagnose_text
from tests.diagnosis_cases import all_tasks

TASKS = all_tasks()
POSITIVES = [(skill, i, *row) for skill, rows in TASKS.items() for i, row in enumerate(rows)]
NEGATIVES = POSITIVES
UNKNOWNS = [(skill, text, rows[0][0], rows[0][1]) for skill, rows in TASKS.items()
            for text in ('???', 'xyz', 'unbekannteswort', '', '12345')]


@pytest.mark.parametrize('skill,index,key,lexicon,positive,negative', POSITIVES,
                         ids=[f'{s}-positive-{i}' for s, i, *_ in POSITIVES])
def test_diagnosis_correct_forms(skill, index, key, lexicon, positive, negative):
    result = diagnose_text(key, positive, lexicon)
    assert result.outcome == 'correct'
    assert result.unit_scoreable and result.skill_scoreable
    assert result.task_compatibility == 'compatible'
    assert not result.violations and not result.certain_skills
    assert Diagnosis.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize('skill,index,key,lexicon,positive,negative', NEGATIVES,
                         ids=[f'{s}-negative-{i}' for s, i, *_ in NEGATIVES])
def test_diagnosis_wrong_forms(skill, index, key, lexicon, positive, negative):
    result = diagnose_text(key, negative, lexicon)
    assert result.outcome == 'incorrect', result
    assert result.certain_skills == [skill]
    assert result.unit_scoreable and result.skill_scoreable
    assert result.task_compatibility == 'incompatible'
    assert result.enumeration_status == 'enumerated'
    assert result.analysis_sets and result.minimal_violation_sets
    if skill == 'passive_aux':
        assert result.grammaticality == 'valid'


@pytest.mark.parametrize('skill,text,key,lexicon', UNKNOWNS,
                         ids=[f'{s}-unknown-{i}' for i, (s, *_) in enumerate(UNKNOWNS)])
def test_diagnosis_unknowns_never_copy_target_label(skill, text, key, lexicon):
    result = diagnose_text(key, text, lexicon)
    assert result.outcome == 'unknown'
    assert not result.certain_skills and not result.certain_features
    assert not result.unit_scoreable and not result.skill_scoreable


def test_diagnosis_handcrafted_minimum_counts():
    assert set(TASKS) == {'noun_gender', 'prep_case', 'perfekt_aux', 'partizip_ii', 'praeteritum_strong', 'praesens_form', 'passive_aux'}
    for rows in TASKS.values():
        assert len(rows) >= 10
    assert len(UNKNOWNS) == 35
