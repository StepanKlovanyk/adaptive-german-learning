"""Declared competitors are validated, hash-bound, and optional for old keys."""
import pytest

from delearn.domain.boundaries import contract_hash
from delearn.domain.contracts import AnswerKey, Constraint
from delearn.diagnosis.articles import MIT_SOURCE, resolved_contrasts
from delearn.storage.probes import example
from tests.diagnosis_cases import all_tasks
from tests.unit.test_diagnosis_contracts import reseal


def test_absent_contrasts_preserve_legacy_serialization_and_key_hash():
    item, *_ = example()
    raw = item.answer_key.model_dump(mode='json')
    assert 'contrasts' not in raw['tested_constraints'][0]
    legacy = AnswerKey.model_validate(raw)
    assert legacy.tested_constraints[0].contrasts == {}
    assert legacy.model_dump(mode='json') == raw
    assert contract_hash(legacy) == raw['contract_sha256']
    assert AnswerKey.model_validate_json(legacy.model_dump_json()) == legacy


def test_declared_competitors_are_sets_bound_by_the_key_hash():
    item, *_ = example()
    c = item.answer_key.tested_constraints[0]
    declared = Constraint.model_validate({**c.model_dump(), 'contrasts': {'gender': ['Neut', 'Fem']}})
    assert declared.contrasts == {'gender': ['Fem', 'Neut']}
    key = reseal(item.answer_key, tested_constraints=[declared.model_dump()])
    assert key.contract_sha256 != item.answer_key.contract_sha256
    assert AnswerKey.model_validate_json(key.model_dump_json()) == key
    reordered = Constraint.model_validate({**c.model_dump(), 'contrasts': {'gender': ['Fem', 'Neut']}})
    assert reseal(item.answer_key, tested_constraints=[reordered.model_dump()]).contract_sha256 == key.contract_sha256


@pytest.mark.parametrize('contrasts', [
    {'gender': []}, {'gender': ['Masc']}, {'gender': ['Fem', 'Fem']},
    {'gender': ['Dat']}, {'case': ['Acc']}, {'number': ['Plur']},
    {'gender': [1]},
])
def test_invalid_or_unassessed_competitors_fail_fast(contrasts):
    c = example()[0].answer_key.tested_constraints[0]
    with pytest.raises(ValueError):
        Constraint.model_validate({**c.model_dump(), 'contrasts': contrasts})


@pytest.mark.parametrize('case,construction,sourced,expected', [
    ('Dat', 'prepositional', True, {'case': ['Acc', 'Nom']}),
    ('Dat', 'prepositional', False, {}),
    ('Gen', 'prepositional', True, {}),
    ('Dat', 'nominal', True, {}),
])
def test_family_resolution_requires_matching_government_and_construction(case, construction, sourced, expected):
    c = all_tasks()['prep_case'][6][0].tested_constraints[0]
    c = Constraint.model_validate({**c.model_dump(), 'construction': construction,
        'expected_morph': c.expected_morph.model_copy(update={'case': case}),
        'evidence_sources': [MIT_SOURCE] if sourced else c.evidence_sources})
    original = c.model_dump(mode='json')
    assert resolved_contrasts(c) == expected
    assert c.model_dump(mode='json') == original
    assert 'contrasts' not in original


def test_stored_contrast_overrides_the_family_declaration():
    c = all_tasks()['prep_case'][6][0].tested_constraints[0]
    c = Constraint.model_validate({**c.model_dump(), 'evidence_sources': [MIT_SOURCE],
                                   'contrasts': {'case': ['Gen']}})
    assert resolved_contrasts(c) == {'case': ['Gen']}


def test_another_skill_does_not_inherit_the_preposition_case_family():
    c = all_tasks()['noun_gender'][0][0].tested_constraints[0]
    c = Constraint.model_validate({**c.model_dump(), 'construction': 'prepositional',
        'expected_morph': c.expected_morph.model_copy(update={'case': 'Dat'}),
        'government_rule_id': 'mit-license', 'evidence_sources': [MIT_SOURCE]})
    assert resolved_contrasts(c) == {}
