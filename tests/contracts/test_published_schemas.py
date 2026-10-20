"""Published schemas must accept current keys, not only generator output."""
from copy import deepcopy

import pytest
from jsonschema import Draft202012Validator, ValidationError

from delearn.domain.contracts import Constraint
from delearn.domain.schemas import REQUIRED, SUPPORTING, schema_for
from delearn.repro import ROOT, load_json
from tests.diagnosis_cases import all_tasks
from tests.unit.test_diagnosis_contracts import reseal


def test_published_contract_schemas_match_the_exporter():
    for model in REQUIRED + SUPPORTING:
        assert load_json(ROOT / 'schemas' / (model.__name__ + '.schema.json')) == schema_for(model), model.__name__


def published_key_validator(name):
    schema = load_json(ROOT / 'schemas' / (name + '.schema.json'))
    if name != 'AnswerKey':
        schema = {'$defs': schema['$defs'], '$ref': '#/$defs/AnswerKey'}
    return Draft202012Validator(schema)


@pytest.mark.parametrize('name', ['AnswerKey', 'TaskBankItem', 'DevelopmentPanel'])
@pytest.mark.parametrize('skill,feature,target,competitors', [
    ('prep_case', 'case', 'Acc', ['Nom', 'Dat', 'Gen']),
    ('prep_case', 'case', 'Dat', ['Nom', 'Acc', 'Gen']),
    ('prep_case', 'case', 'Gen', ['Nom', 'Acc', 'Dat']),
    ('noun_gender', 'gender', 'Masc', ['Fem', 'Neut']),
    ('noun_gender', 'gender', 'Fem', ['Masc', 'Neut']),
    ('noun_gender', 'gender', 'Neut', ['Masc', 'Fem']),
])
def test_published_key_schema_accepts_declared_contrasts(name, skill, feature, target, competitors):
    key, *_ = next(row for row in all_tasks()[skill]
                  if getattr(row[0].tested_constraints[0].expected_morph, feature) == target)
    c = Constraint.model_validate({**key.tested_constraints[0].model_dump(),
                                   'contrasts': {feature: competitors}})
    key = reseal(key, tested_constraints=[c.model_dump()])
    validator = published_key_validator(name)
    payload = key.model_dump(mode='json')
    validator.validate(payload)
    invalid = deepcopy(payload)
    invalid['tested_constraints'][0]['unexpected'] = 'rejected'
    with pytest.raises(ValidationError, match='Additional properties'):
        validator.validate(invalid)


@pytest.mark.parametrize('name', ['AnswerKey', 'TaskBankItem', 'DevelopmentPanel'])
@pytest.mark.parametrize('contrasts', [
    {'case': ['Bogus']}, {'gender': ['Bogus']},
    {'case': ['Fem']}, {'gender': ['Dat']},
    {'number': ['Sing']}, {'case': ['Acc'], 'number': ['Sing']},
    {'case': []}, {'gender': []},
    {'case': ['Acc', 'Acc']}, {'gender': ['Masc', 'Masc']},
])
def test_published_key_schema_rejects_invalid_contrasts(name, contrasts):
    key, *_ = next(row for row in all_tasks()['prep_case']
                  if row[0].tested_constraints[0].expected_morph.gender == 'Fem'
                  and row[0].tested_constraints[0].expected_morph.case == 'Dat')
    payload = key.model_dump(mode='json')
    payload['tested_constraints'][0]['contrasts'] = contrasts
    with pytest.raises(ValueError):
        Constraint.model_validate(payload['tested_constraints'][0])
    with pytest.raises(ValidationError):
        published_key_validator(name).validate(payload)
