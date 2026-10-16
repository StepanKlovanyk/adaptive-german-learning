"""Exactly-once behavior is exercised against actual local SQLite."""
import pytest

from delearn.domain.contracts import LearnerAnswer
from delearn.storage.probes import duplicate_probe, initialize
from delearn.storage.repository import Conflict, StalePresentation, Store, payload_hash
from delearn.storage.verification import inspect_database, sql_uniqueness_probes

pytestmark = pytest.mark.integration


def test_one_hundred_concurrent_duplicate_answers_and_acknowledgements(tmp_path):
    path = tmp_path / 'duplicates.sqlite'
    result = duplicate_probe(path)
    assert result['concurrent_requests'] == 100
    assert result['unique_answer_outcomes'] == result['unique_feedback_outcomes'] == 1
    evidence = inspect_database(path)
    assert evidence['counts'] == {'answers': 1, 'diagnoses': 1, 'events': 2, 'checkpoints': 2}
    assert evidence['checkpoints_replayed'] == 2
    constraints = sql_uniqueness_probes(path)
    assert set(constraints) == {'one_answer_per_presentation', 'one_payload_per_idempotency_key', 'one_scored_event_per_answer', 'one_feedback_event_per_answer'}
    assert all('UNIQUE constraint failed' in s for s in constraints.values())


def test_restarted_store_returns_original_outcome_even_if_new_ids_are_allocated(tmp_path):
    path = tmp_path / 'app.sqlite'
    store, item, answer, diagnosis = initialize(path)
    first = store.submit(answer, diagnosis, expected_contract_hash=item.answer_key.contract_sha256, model_policy_version='v1', recorded_at_ms=2001)
    retry = LearnerAnswer.model_validate({**answer.model_dump(), 'answer_id': 'retry-server-id'})
    saved = Store(path).submit(retry, diagnosis, expected_contract_hash='0' * 64, model_policy_version='other-v2', recorded_at_ms=5000)
    assert saved == first
    assert Store(path).checkpoint().pending_feedback_answer_ids == [answer.answer_id]
    Store(path).acknowledge_feedback(answer.answer_id, received_at_ms=6000, recorded_at_ms=6001)
    checkpoint = Store(path).checkpoint()
    assert checkpoint.pending_feedback_answer_ids == []
    assert checkpoint.units[0].successes == 1.0
    assert checkpoint.units[0].last_exposure_at_ms == 6000


def test_different_idempotency_keys_still_cannot_answer_one_presentation_twice(tmp_path):
    store, item, answer, diagnosis = initialize(tmp_path / 'app.sqlite')
    kwargs = dict(expected_contract_hash=item.answer_key.contract_sha256, model_policy_version='v1', recorded_at_ms=2001)
    store.submit(answer, diagnosis, **kwargs)
    second = LearnerAnswer.model_validate({**answer.model_dump(), 'answer_id': 'different', 'idempotency_key': 'different'})
    with pytest.raises(StalePresentation):
        store.submit(second, diagnosis, **kwargs)
    assert len(store.events()) == 1


def test_same_idempotency_key_with_changed_payload_conflicts(tmp_path):
    store, item, answer, diagnosis = initialize(tmp_path / 'app.sqlite')
    kwargs = dict(expected_contract_hash=item.answer_key.contract_sha256, model_policy_version='v1', recorded_at_ms=2001)
    store.submit(answer, diagnosis, **kwargs)
    changed = LearnerAnswer.model_validate({**answer.model_dump(), 'elapsed_ms': 999})
    changed = LearnerAnswer.model_validate({**changed.model_dump(), 'payload_sha256': payload_hash(changed)})
    with pytest.raises(Conflict, match='different content'):
        store.submit(changed, diagnosis, **kwargs)
    assert len(store.events()) == 1
