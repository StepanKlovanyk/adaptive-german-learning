"""Declared competitors are validated, hash-bound, and optional for old keys."""
import pytest

from delearn.domain.boundaries import contract_hash
from delearn.domain.contracts import AnswerKey, Constraint
from delearn.storage.probes import example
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
