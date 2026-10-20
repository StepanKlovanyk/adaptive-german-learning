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


@pytest.mark.parametrize('name', ['AnswerKey', 'TaskBankItem', 'DevelopmentPanel'])
def test_published_key_schema_accepts_declared_contrasts(name):
    key, *_ = next(row for row in all_tasks()['prep_case']
                  if row[0].tested_constraints[0].expected_morph.gender == 'Fem'
                  and row[0].tested_constraints[0].expected_morph.case == 'Dat')
    c = Constraint.model_validate({**key.tested_constraints[0].model_dump(),
                                   'contrasts': {'case': ['Acc', 'Nom']}})
    key = reseal(key, tested_constraints=[c.model_dump()])
    schema = load_json(ROOT / 'schemas' / (name + '.schema.json'))
    if name != 'AnswerKey':
        schema = {'$defs': schema['$defs'], '$ref': '#/$defs/AnswerKey'}
    validator = Draft202012Validator(schema)
    payload = key.model_dump(mode='json')
    validator.validate(payload)
    invalid = deepcopy(payload)
    invalid['tested_constraints'][0]['unexpected'] = 'rejected'
    with pytest.raises(ValidationError, match='Additional properties'):
        validator.validate(invalid)
