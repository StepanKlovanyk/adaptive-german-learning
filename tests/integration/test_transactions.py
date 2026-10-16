"""Rollback, stale revisions, immutable evidence and recoverable checkpoints."""
from uuid import uuid4
import sqlite3

import pytest

from delearn.domain.boundaries import contract_hash, template_hash
from delearn.domain.contracts import AnswerKey, Diagnosis, Exercise, LearnerAnswer, TaskBankItem, LearningEvent
from delearn.domain.replay import replay
from delearn.domain.supporting import Presentation, BudgetReservation
from delearn.storage.database import connect, migrate, transaction
from delearn.storage.probes import FIXTURE_HASH, initialize, example
from delearn.storage.repository import StalePresentation, Store, payload_hash
from delearn.storage.verification import inspect_database, rollback_probe

pytestmark = pytest.mark.integration


def submit(store, item, answer, diagnosis, **kwargs):
    return store.submit(answer, diagnosis, expected_contract_hash=item.answer_key.contract_sha256,
                        model_policy_version='test-v1', recorded_at_ms=2001, **kwargs)


def test_checkpoint_insert_failure_rolls_back_every_answer_effect(tmp_path):
    result = rollback_probe(tmp_path / 'rollback.sqlite')
    assert result['partial_rows_after_rollback'] == 0
    assert result['retry_committed']


def test_nested_exception_rolls_back_real_sqlite_transaction(tmp_path):
    path = tmp_path / 'app.sqlite'
    migrate(path)
    db = connect(path)
    try:
        assert db.execute('PRAGMA foreign_keys').fetchone()[0] == 1
        assert db.execute('PRAGMA busy_timeout').fetchone()[0] == 5000
        assert db.execute('PRAGMA journal_mode').fetchone()[0] == 'wal'
        with pytest.raises(RuntimeError):
            with transaction(db):
                db.execute("INSERT INTO records VALUES ('test','test','{}')")
                raise RuntimeError('abort')
        assert db.execute('SELECT count(*) FROM records').fetchone()[0] == 0
        assert not db.in_transaction
    finally:
        db.close()


@pytest.mark.parametrize('change', ['revision', 'presentation', 'contract', 'resource', 'closed', 'expiry', 'choice', 'payload'])
def test_boundary_changes_leave_no_partial_evidence(tmp_path, change):
    store, item, answer, diagnosis = initialize(tmp_path / 'app.sqlite')
    contract = item.answer_key.contract_sha256
    if change == 'revision':
        answer = LearnerAnswer.model_validate({**answer.model_dump(), 'exercise_revision': 2})
    elif change == 'presentation':
        answer = LearnerAnswer.model_validate({**answer.model_dump(), 'presentation_id': str(uuid4())})
    elif change == 'contract':
        contract = '0' * 64
    elif change == 'resource':
        diagnosis = Diagnosis.model_validate({**diagnosis.model_dump(), 'resource_manifest_sha256': '0' * 64})
    elif change == 'closed':
        store.set_item_status(item.item_id, item.revision, 'quarantined')
    elif change == 'expiry':
        # A new short-lived immutable presentation, not an in-place timestamp edit.
        presentation = Presentation(id=str(uuid4()), item_id=item.item_id, revision=1, presented_at_ms=1000, status='open',
                                    scheduler_decision_id='decision-example', model_revision=0, expires_at_ms=1500)
        store.present(presentation)
        answer = LearnerAnswer.model_validate({**answer.model_dump(), 'presentation_id': presentation.id})
    elif change == 'choice':
        answer = LearnerAnswer.model_validate({**answer.model_dump(), 'kind': 'choice', 'raw_text': None, 'choice_id': 'unlisted'})
    if change != 'payload':
        answer = LearnerAnswer.model_validate({**answer.model_dump(), 'payload_sha256': payload_hash(answer)})
    else:
        answer = LearnerAnswer.model_validate({**answer.model_dump(), 'payload_sha256': '0' * 64})
    with pytest.raises(ValueError):
        store.submit(answer, diagnosis, expected_contract_hash=contract, model_policy_version='v1', recorded_at_ms=2001)
    assert store.events() == []
    assert store.checkpoint() == replay([])


def test_new_item_revision_invalidates_old_open_presentation(tmp_path):
    store, item, answer, diagnosis = initialize(tmp_path / 'app.sqlite')
    key = AnswerKey.model_validate({**item.answer_key.model_dump(), 'revision': 2})
    key = AnswerKey.model_validate({**key.model_dump(), 'contract_sha256': contract_hash(key)})
    _, exercise, *_ = example()
    exercise = Exercise.model_validate({**exercise.model_dump(), 'revision': 2})
    revised = TaskBankItem.model_validate({**item.model_dump(), 'revision': 2, 'status': 'pending', 'answer_key': key.model_dump(), 'exercise_template_sha256': template_hash(exercise)})
    store.put_item(revised, exercise)
    store.activate_item(revised.item_id, revised.revision)
    with pytest.raises(StalePresentation):
        submit(store, item, answer, diagnosis)
    assert store.events() == []


def test_feedback_resets_exposure_without_counting_success_and_voiding_rebuilds(tmp_path):
    path = tmp_path / 'app.sqlite'
    store, item, answer, diagnosis = initialize(path)
    answer = LearnerAnswer.model_validate({**answer.model_dump(), 'kind': 'dont_know', 'raw_text': None})
    answer = LearnerAnswer.model_validate({**answer.model_dump(), 'payload_sha256': payload_hash(answer)})
    diagnosis = Diagnosis.model_validate({**diagnosis.model_dump(), 'normalized_answer': '', 'outcome': 'unknown', 'task_compatibility': 'undetermined', 'grammaticality': 'undetermined', 'scoreable': False, 'evidence_kind': 'abstention'})
    scored = submit(store, item, answer, diagnosis)[2]
    before = store.checkpoint()
    assert before.units[0].failures == 1.0
    assert before.units[0].last_exposure_at_ms is None
    assert all(a.outcome == 'neutral' for a in scored.atoms if a.skill is not None)
    ack = Store(path).acknowledge_feedback(answer.answer_id, received_at_ms=3000, recorded_at_ms=3001)
    after = store.checkpoint()
    assert after.units[0].failures == before.units[0].failures
    assert after.units[0].successes == 0.0
    assert after.units[0].last_exposure_at_ms == 3000
    assert ack.atoms == []
    assert store.checkpoint() == replay(store.events())
    voided = store.void_evidence(scored.event_id, occurred_at_ms=4000, recorded_at_ms=4001)
    assert store.void_evidence(scored.event_id, occurred_at_ms=4000, recorded_at_ms=4001) == voided
    rebuilt = store.checkpoint()
    assert rebuilt.units == [] and rebuilt.pending_feedback_answer_ids == []
    assert rebuilt.voided_event_ids == [scored.event_id]
    assert inspect_database(path)['checkpoints_replayed'] == 3


def test_event_mutation_and_append_only_sql_guards(tmp_path):
    store, item, answer, diagnosis = initialize(tmp_path / 'app.sqlite')
    submit(store, item, answer, diagnosis)
    events = store.events()
    mutated = LearningEvent.model_validate({**events[0].model_dump(), 'occurred_at_ms': 1999})
    with pytest.raises(ValueError, match='hash'):
        replay([mutated])
    with store.connection() as db:
        for table in ('answers', 'diagnoses', 'events', 'checkpoints', 'items'):
            with pytest.raises(sqlite3.IntegrityError, match='append-only'):
                db.execute(f'DELETE FROM {table}')
    with pytest.raises(ValueError, match='before occurrence'):
        store.acknowledge_feedback(answer.answer_id, received_at_ms=3000, recorded_at_ms=2999)
    assert len(store.events()) == 1


def test_migrations_are_idempotent_but_changed_migration_history_fails(tmp_path):
    path = tmp_path / 'app.sqlite'
    migrate(path)
    migrate(path)
    with Store(path).connection() as db:
        db.execute("UPDATE migrations SET sha256=?", ('0' * 64,))
    with pytest.raises(ValueError, match='Migration history'):
        migrate(path)


def test_budget_reservation_is_atomic_and_settlement_is_idempotent(tmp_path):
    path = tmp_path / 'app.sqlite'
    migrate(path)
    store = Store(path)
    one = BudgetReservation(reservation_id='first', logical_request_id='first', maximum_usd=0.6, created_at_ms=0, status='reserved', accrued_usd=None)
    two = BudgetReservation(reservation_id='second', logical_request_id='second', maximum_usd=0.5, created_at_ms=0, status='reserved', accrued_usd=None)
    store.reserve(one, budget_usd=1.0)
    with pytest.raises(ValueError, match='exhausted'):
        store.reserve(two, budget_usd=1.0)
    store.settle(one.reservation_id, 0.2)
    store.settle(one.reservation_id, 0.2)
    store.reserve(two, budget_usd=1.0)
    with pytest.raises(ValueError, match='differently'):
        store.settle(one.reservation_id, 0.1)
    with pytest.raises(ValueError, match='unresolved reservation'):
        store.settle(two.reservation_id, None)
    with pytest.raises(ValueError, match='retain their reservation'):
        store.release(two.reservation_id, never_dispatched=False)
    store.release(two.reservation_id, never_dispatched=True)
    store.release(two.reservation_id, never_dispatched=True)


def test_budget_overrun_persists_actual_spend_before_signalling_failure(tmp_path):
    path = tmp_path / 'app.sqlite'
    migrate(path)
    store = Store(path)
    reservation = BudgetReservation(reservation_id='estimate', logical_request_id='estimate', maximum_usd=0.5, created_at_ms=0, status='reserved', accrued_usd=None)
    store.reserve(reservation, budget_usd=1.0)
    for _ in range(2):
        with pytest.raises(ValueError, match='exceeds reservation'):
            store.settle(reservation.reservation_id, 0.8)
    with store.connection() as db:
        actual = db.execute('SELECT status,accrued_usd FROM reservations').fetchone()
        assert tuple(actual) == ('settled', 0.8)
    next_reservation = BudgetReservation.model_validate({**reservation.model_dump(), 'reservation_id': 'next', 'logical_request_id': 'next', 'maximum_usd': 0.3})
    with pytest.raises(ValueError, match='exhausted'):
        store.reserve(next_reservation, budget_usd=1.0)


def test_optional_model_checkpoint_is_atomic_and_artifact_bound(tmp_path):
    from types import SimpleNamespace
    from delearn.domain.contracts import ModelState, SkillState, SKILLS

    path = tmp_path / 'app.sqlite'
    store, item, answer, diagnosis = initialize(path)
    # Authored checkpoint payload: exercises persistence/validation only, not model math.
    def project(prior, event, prefix):
        return ModelState(state_revision=1 if prior is None else prior.state_revision + 1,
                          last_event_sequence=event.sequence, event_prefix_sha256=event.event_sha256,
                          model_artifact_sha256=FIXTURE_HASH, feature_schema_sha256=FIXTURE_HASH,
                          units=[], aggregate_history=[], pending_feedback_answer_ids=[],
                          skills=[SkillState(skill=k, success_mass=0.0, failure_mass=0.0, mass_as_of_ms=event.occurred_at_ms,
                                             beta=0.0, gamma=0.0, rho=0.0, lambda_per_day=0.0, parameter_status='prior') for k in SKILLS])
    projector = SimpleNamespace(policy_version='test-v1', model_artifact_sha256=FIXTURE_HASH, feature_schema_sha256=FIXTURE_HASH, project=project)
    store = Store(path, projector)
    submit(store, item, answer, diagnosis)
    with store.connection() as db:
        snapshot = ModelState.model_validate_json(db.execute("SELECT body FROM records WHERE family='ModelState'").fetchone()[0])
    assert snapshot.event_prefix_sha256 == store.events()[0].event_sha256
    with pytest.raises(ValueError, match='knowledge projector is required'):
        Store(path).acknowledge_feedback(answer.answer_id, received_at_ms=3000, recorded_at_ms=3001)
    assert len(store.events()) == 1
    store.acknowledge_feedback(answer.answer_id, received_at_ms=3000, recorded_at_ms=3001)
    with store.connection() as db:
        assert db.execute("SELECT count(*) FROM records WHERE family='ModelState'").fetchone()[0] == 2


def test_wrong_model_checkpoint_aborts_the_answer_transaction(tmp_path):
    from types import SimpleNamespace
    path = tmp_path / 'app.sqlite'
    store, item, answer, diagnosis = initialize(path)
    def interrupted(*args):
        raise RuntimeError('interrupted local projector')
    projector = SimpleNamespace(policy_version='test-v1', model_artifact_sha256=FIXTURE_HASH, feature_schema_sha256=FIXTURE_HASH, project=interrupted)
    with pytest.raises(RuntimeError, match='interrupted local projector'):
        submit(Store(path, projector), item, answer, diagnosis)
    assert inspect_database(path)['counts'] == {'answers': 0, 'diagnoses': 0, 'events': 0, 'checkpoints': 0}
