"""Repository projections and append-only supporting records on real SQLite."""
from uuid import uuid4
import sqlite3

import pytest

from delearn.domain.contracts import Diagnosis, LLMCallRecord, TaskBankItem
from delearn.domain.supporting import Presentation, SplitRef
from delearn.storage.probes import FIXTURE_HASH, example, initialize
from delearn.storage.repository import StalePresentation, Store
from delearn.storage.database import migrate

pytestmark = pytest.mark.integration


def test_repository_getters_return_validated_public_and_private_types(tmp_path):
    store, item, answer, diagnosis = initialize(tmp_path / 'app.sqlite')
    assert store.get_item(item.item_id, item.revision) == item
    public = store.public_exercise(answer.presentation_id)
    assert public.presentation_id == answer.presentation_id
    assert 'answer_key' not in public.model_dump()
    assert store.model_state() is None
    assert store.get_presentation(answer.presentation_id).status == 'open'
    store.submit(answer, diagnosis, expected_contract_hash=item.answer_key.contract_sha256, model_policy_version='v1', recorded_at_ms=2001)
    assert store.get_answer(answer.answer_id) == (answer, diagnosis)
    presentation = store.get_presentation(answer.presentation_id)
    assert presentation.status == 'answered' and presentation.accepted_answer_id == answer.answer_id
    assert presentation.closed_at_ms == 2001
    for operation in (lambda: store.get_item('absent', 1), lambda: store.get_presentation('absent'), lambda: store.get_answer('absent'), lambda: store.public_exercise('absent')):
        with pytest.raises(ValueError, match='Unknown'):
            operation()


def test_item_revisions_are_idempotent_immutable_and_never_silently_reapproved(tmp_path):
    store, item, _, _ = initialize(tmp_path / 'app.sqlite')
    # Use the original template from storage; its presentation ID is irrelevant to delivery.
    with store.connection() as db:
        from delearn.domain.contracts import Exercise
        exercise = Exercise.model_validate_json(db.execute('SELECT exercise FROM items').fetchone()[0])
    store.put_item(item, exercise)
    changed = TaskBankItem.model_validate({**item.model_dump(), 'updated_at_ms': 1001})
    with pytest.raises(ValueError, match='immutable'):
        store.put_item(changed, exercise)
    with pytest.raises(ValueError, match='new validated revision'):
        store.set_item_status(item.item_id, 1, 'ready')
    store.set_item_status(item.item_id, 1, 'pending')
    with pytest.raises(ValueError, match='current ready'):
        p = Presentation(id=str(uuid4()), item_id=item.item_id, revision=1, presented_at_ms=1000, status='open', scheduler_decision_id='decision-example', model_revision=0, expires_at_ms=None)
        store.present(p)


@pytest.mark.parametrize('outcome', ['invalid_item', 'unknown', 'ambiguous'])
def test_unresolved_answers_and_invalid_items_survive_restart_without_false_credit(tmp_path, outcome):
    path = tmp_path / 'app.sqlite'
    store, item, answer, diagnosis = initialize(path)
    diagnosis = Diagnosis.model_validate({**diagnosis.model_dump(), 'scoreable': False, 'outcome': outcome, 'evidence_kind': 'abstention'})
    event = store.submit(answer, diagnosis, expected_contract_hash=item.answer_key.contract_sha256, model_policy_version='v1', recorded_at_ms=2001)[2]
    assert not event.exposure_unit_ids
    assert all(a.outcome == 'neutral' for a in event.atoms)
    pending = Store(path).checkpoint().pending_feedback_answer_ids
    assert pending == ([] if outcome == 'invalid_item' else [answer.answer_id])
    if outcome == 'invalid_item':
        with pytest.raises(StalePresentation, match='unavailable'):
            Store(path).acknowledge_feedback(answer.answer_id, received_at_ms=3000, recorded_at_ms=3001)
        assert len(store.events()) == 1
        assert store.checkpoint().units == []
        with store.connection() as db:
            assert db.execute('SELECT status FROM active_items').fetchone()[0] == 'quarantined'
    else:
        ack = Store(path).acknowledge_feedback(answer.answer_id, received_at_ms=3000, recorded_at_ms=3001)
        assert not ack.atoms
        assert store.checkpoint().units[0].successes == store.checkpoint().units[0].failures == 0.0
        assert store.checkpoint().units[0].last_exposure_at_ms == 3000


def test_physical_call_attempts_are_unique_and_unknown_usage_stays_null(tmp_path):
    path = tmp_path / 'app.sqlite'
    migrate(path)
    store = Store(path)
    call = LLMCallRecord.model_validate({
        'call_id': 'call', 'logical_request_id': 'logical', 'attempt_number': 1, 'component': 'probe', 'run_id': None, 'item_id': None,
        'route_alias': 'fixture', 'provider': 'fixture', 'requested_model': 'text-model', 'returned_model': None, 'model_fingerprint': None,
        'prompt_version': 'fixture-v1', 'input_sha256': FIXTURE_HASH, 'response_sha256': None, 'capability_sha256': FIXTURE_HASH,
        'effective_parameters_sha256': FIXTURE_HASH, 'started_at_ms': 0, 'first_byte_ms': None, 'first_text_ms': None, 'total_ms': 1,
        'outcome': 'incomplete', 'usage': {'input_total': None, 'input_cached': None, 'input_uncached': None, 'output_total': None, 'output_reasoning': None, 'source': 'unknown'},
        'cost': {'billing_kind': 'included_plan', 'price_snapshot_id': None, 'accrued_usd': None, 'estimated_upper_usd': 0.0, 'api_equivalent_usd': None, 'estimate_method': 'handcrafted'},
        'http_status': 200, 'provider_request_id': None, 'error_code': 'interrupted', 'retry_of_call_id': None, 'replay_of_call_id': None,
    })
    store.put_call(call)
    with pytest.raises(sqlite3.IntegrityError, match='append-only'):
        store.put_call(LLMCallRecord.model_validate({**call.model_dump(), 'call_id': 'different-id'}))
    retry = LLMCallRecord.model_validate({**call.model_dump(), 'call_id': 'retry', 'attempt_number': 2, 'retry_of_call_id': call.call_id})
    store.put_call(retry)
    with store.connection() as db:
        saved = [LLMCallRecord.model_validate_json(row[0]) for row in db.execute('SELECT body FROM llm_calls')]
    assert len(saved) == 2 and all(c.usage.input_total is None for c in saved)


def test_supporting_records_are_append_only(tmp_path):
    path = tmp_path / 'app.sqlite'
    migrate(path)
    store = Store(path)
    ref = SplitRef(experiment='e1', split='train', manifest_sha256=FIXTURE_HASH, policy_version='authored-test-only', seed=1729)
    store.put_record('reference', ref)
    with pytest.raises(sqlite3.IntegrityError, match='append-only'):
        store.put_record('reference', ref)
    with pytest.raises(ValueError, match='Unsupported record'):
        store.put_record('untyped', {'key': 'value'})
