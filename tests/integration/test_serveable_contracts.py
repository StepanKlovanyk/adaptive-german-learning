"""Ready admission and answer admission agree on the whole-slot target policy."""
import sqlite3

import pytest
from pydantic import ValidationError

from delearn.domain.boundaries import contract_hash, template_hash
from delearn.domain.contracts import AnswerKey, Diagnosis, Exercise, LearnerAnswer, TaskBankItem
from delearn.domain.evidence import credit
from delearn.storage.database import migrate
from delearn.storage.probes import example, initialize, FIXTURE_HASH
from delearn.storage.repository import Store, payload_hash

pytestmark = pytest.mark.integration


def bundle(targets=1, format='type_form'):
    item, exercise, presentation, decision, answer, diagnosis = example()
    key_data = item.answer_key.model_dump()
    key_data['target_units'] = [key_data['target_units'][0]] + [
        {**key_data['target_units'][0], 'form_id': f'article.alt{i}.v1',
         'unit_id': f'de:NOUN:Termin|article.alt{i}.v1'} for i in range(1, targets)]
    if format == 'multiple_choice':
        key_data['distractors'] = [{'choice_id': 'other', 'surface': 'Die', 'violated_skills': ['noun_gender'],
                                   'violated_constraint_ids': ['gender'], 'rule_id': 'authored-rule',
                                   'certificate_sha256': FIXTURE_HASH, 'grammar_status': 'invalid'}]
    key = AnswerKey.model_validate(key_data)
    key = AnswerKey.model_validate({**key.model_dump(), 'contract_sha256': contract_hash(key)})
    exercise = Exercise.model_validate({**exercise.model_dump(), 'format': format,
        'choices': [{'choice_id': 'accepted', 'text': 'Der'}, {'choice_id': 'other', 'text': 'Die'}] if format == 'multiple_choice' else []})
    stages = [{**s.model_dump(), 'contract_sha256': key.contract_sha256, 'exercise_template_sha256': template_hash(exercise)} for s in item.validation]
    item = TaskBankItem.model_validate({**item.model_dump(), 'answer_key': key.model_dump(), 'validation': stages,
                                       'exercise_template_sha256': template_hash(exercise)})
    if format == 'multiple_choice':
        answer = LearnerAnswer.model_validate({**answer.model_dump(), 'kind': 'choice', 'raw_text': None, 'choice_id': 'accepted'})
        answer = LearnerAnswer.model_validate({**answer.model_dump(), 'payload_sha256': payload_hash(answer)})
    return item, exercise, presentation, decision, answer, diagnosis


def test_ready_item_rejects_multiple_whole_slot_targets():
    with pytest.raises(ValidationError, match='exactly one target unit'):
        bundle(targets=2)


def test_exported_ready_schema_states_the_single_target_policy():
    from delearn.domain.schemas import schema_for
    schema = schema_for(TaskBankItem)
    assert schema['if']['properties']['status'] == {'const': 'ready'}
    assert schema['then']['properties']['answer_key']['properties']['target_units'] == {'minItems': 1, 'maxItems': 1}


@pytest.mark.parametrize('transition', ['insert', 'update'])
def test_sql_cannot_activate_an_archived_multi_target_item_as_ready(tmp_path, transition):
    item, exercise, *_ = example()
    key_data = item.answer_key.model_dump()
    other = {**key_data['target_units'][0], 'form_id': 'article.alt1.v1', 'unit_id': 'de:NOUN:Termin|article.alt1.v1'}
    key = AnswerKey.model_validate({**key_data, 'target_units': key_data['target_units'] + [other]})
    key = AnswerKey.model_validate({**key.model_dump(), 'contract_sha256': contract_hash(key)})
    archived = TaskBankItem.model_validate({**item.model_dump(), 'status': 'pending', 'answer_key': key.model_dump()})
    path = tmp_path / 'app.sqlite'
    migrate(path)
    store = Store(path)
    store.put_item(archived, exercise)
    with store.connection() as db:
        if transition == 'update':
            db.execute("INSERT INTO active_items VALUES ('example',1,'pending')")
        sql = "INSERT INTO active_items VALUES ('example',1,'ready')" if transition == 'insert' else "UPDATE active_items SET status='ready'"
        with pytest.raises(sqlite3.IntegrityError, match='ready|target unit'):
            db.execute(sql)


def test_invalid_item_credit_is_empty_even_for_an_unusable_multi_target_key():
    item, exercise, _, _, answer, diagnosis = example()
    key_data = item.answer_key.model_dump()
    other = {**key_data['target_units'][0], 'form_id': 'article.alt1.v1', 'unit_id': 'de:NOUN:Termin|article.alt1.v1'}
    key = AnswerKey.model_validate({**key_data, 'target_units': key_data['target_units'] + [other]})
    diagnosis = Diagnosis.model_validate({**diagnosis.model_dump(), 'outcome': 'invalid_item', 'scoreable': False, 'evidence_kind': 'abstention'})
    assert credit(answer, diagnosis, key, exercise) == []


def test_invalid_item_submission_does_not_call_the_credit_engine(tmp_path, monkeypatch):
    store, item, answer, diagnosis = initialize(tmp_path / 'app.sqlite')
    diagnosis = Diagnosis.model_validate({**diagnosis.model_dump(), 'outcome': 'invalid_item', 'scoreable': False, 'evidence_kind': 'abstention'})
    def forbidden_credit(*args):
        raise AssertionError('Invalid items must bypass credit computation')
    monkeypatch.setattr('delearn.storage.repository.handlers_for', forbidden_credit)
    event = store.submit(answer, diagnosis, expected_contract_hash=item.answer_key.contract_sha256,
                         model_policy_version='authored-v1', recorded_at_ms=2001)[2]
    assert event.atoms == [] and event.exposure_unit_ids == []
    assert store.checkpoint().units == []
    assert store.checkpoint().pending_feedback_answer_ids == []
    with store.connection() as db:
        assert db.execute('SELECT status FROM active_items').fetchone()[0] == 'quarantined'


@pytest.mark.parametrize('targets', [1, 2, 3])
@pytest.mark.parametrize('format', ['type_form', 'multiple_choice'])
@pytest.mark.parametrize('dont_know', [False, True])
def test_every_admitted_ready_target_count_can_be_presented_and_submitted(tmp_path, targets, format, dont_know):
    try:
        item, exercise, presentation, decision, answer, diagnosis = bundle(targets, format)
    except ValidationError:
        assert targets != 1
        return  # Unusable target counts must be rejected before anything is served.
    path = tmp_path / 'app.sqlite'
    migrate(path)
    store = Store(path)
    store.put_item(item, exercise)
    store.activate_item(item.item_id, item.revision)
    store.put_decision(decision)
    store.present(presentation)
    if dont_know:
        answer = LearnerAnswer.model_validate({**answer.model_dump(), 'kind': 'dont_know', 'raw_text': None, 'choice_id': None})
        answer = LearnerAnswer.model_validate({**answer.model_dump(), 'payload_sha256': payload_hash(answer)})
        diagnosis = Diagnosis.model_validate({**diagnosis.model_dump(), 'normalized_answer': '', 'outcome': 'unknown', 'scoreable': False, 'evidence_kind': 'abstention'})
    stored = store.submit(answer, diagnosis, expected_contract_hash=item.answer_key.contract_sha256,
                          model_policy_version='authored-v1', recorded_at_ms=2001)
    assert stored[0] == answer
    assert len(store.events()) == 1
