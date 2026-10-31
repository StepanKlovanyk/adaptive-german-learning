"""Raw SQL replacement attacks must not overwrite immutable evidence."""
import sqlite3

import pytest

from delearn.domain.contracts import LearnerAnswer
from delearn.storage.database import APPEND_ONLY, connect, migrate
from delearn.storage.probes import initialize
from delearn.storage.repository import encoded, payload_hash
from delearn.storage.verification import inspect_database, sql_replacement_probes

pytestmark = pytest.mark.integration


@pytest.fixture
def populated_store(tmp_path):
    store, item, answer, diagnosis = initialize(tmp_path / 'app.sqlite')
    store.submit(answer, diagnosis, expected_contract_hash=item.answer_key.contract_sha256,
                 model_policy_version='authored-v1', recorded_at_ms=2001)
    with store.connection() as db:
        db.execute("INSERT INTO llm_calls VALUES ('call','logical',1,'{}')")
        db.execute("INSERT INTO records VALUES ('authored','record','{}')")
    return store


def test_every_connection_enables_recursive_triggers(populated_store):
    for _ in range(2):
        with populated_store.connection() as db:
            assert db.execute('PRAGMA recursive_triggers').fetchone()[0] == 1


@pytest.mark.parametrize('verb', ['INSERT OR REPLACE', 'REPLACE'])
@pytest.mark.parametrize('recursive', [0, 1])
@pytest.mark.parametrize('table', APPEND_ONLY)
def test_sql_replacement_preserves_every_immutable_table(populated_store, table, verb, recursive):
    with populated_store.connection() as db:
        # Insert guards must work even for an external writer using SQLite defaults.
        db.execute(f'PRAGMA recursive_triggers={recursive}')
        original = dict(db.execute(f'SELECT * FROM {table} LIMIT 1').fetchone())
        candidate = {**original, 'body': '{}'}
        before = [tuple(row) for row in db.execute(f'SELECT * FROM {table}')]
        with pytest.raises(sqlite3.IntegrityError, match='append-only'):
            db.execute(f"{verb} INTO {table} ({','.join(candidate)}) VALUES ({','.join('?' for _ in candidate)})", tuple(candidate.values()))
        assert [tuple(row) for row in db.execute(f'SELECT * FROM {table}')] == before


def test_saved_replacement_probe_covers_all_immutable_tables(populated_store):
    result = sql_replacement_probes(populated_store.path)
    assert len(result) == len(APPEND_ONLY) * 4
    assert all('append-only' in error for error in result.values())


@pytest.mark.parametrize('table,changes', [
    ('answers', {'answer_id': 'new-id', 'presentation_id': 'new-presentation'}),
    ('diagnoses', {'diagnosis_id': 'new-id'}),
    ('events', {'sequence': 2, 'event_id': 'new-id', 'event_hash': '1' * 64}),
    ('llm_calls', {'call_id': 'new-id'}),
])
def test_replacement_cannot_delete_evidence_via_an_alternate_unique_identity(populated_store, table, changes):
    with populated_store.connection() as db:
        db.execute('PRAGMA recursive_triggers=OFF')
        original = dict(db.execute(f'SELECT * FROM {table} LIMIT 1').fetchone())
        candidate = {**original, **changes}
        with pytest.raises(sqlite3.IntegrityError, match='append-only'):
            db.execute(f"INSERT OR REPLACE INTO {table} ({','.join(candidate)}) VALUES ({','.join('?' for _ in candidate)})", tuple(candidate.values()))
        assert dict(db.execute(f'SELECT * FROM {table} LIMIT 1').fetchone()) == original


def test_model_checkpoint_sequence_is_also_an_immutable_identity(populated_store):
    with populated_store.connection() as db:
        db.execute('PRAGMA recursive_triggers=OFF')
        db.execute("INSERT INTO records VALUES ('ModelState','original','{\"last_event_sequence\":1}')")
        with pytest.raises(sqlite3.IntegrityError, match='append-only'):
            db.execute("REPLACE INTO records VALUES ('ModelState','different','{\"last_event_sequence\":1}')")


def test_original_schema_upgrades_without_rewriting_evidence(tmp_path):
    from pathlib import Path
    import delearn.storage.database as database
    from delearn.repro import sha256
    from delearn.storage.probes import example
    from delearn.storage.repository import Store

    path = tmp_path / 'legacy.sqlite'
    migration = Path(database.__file__).parent / 'migrations/001_evidence.sql'
    db = connect(path)
    try:
        db.executescript(migration.read_text(encoding='utf-8'))
        db.execute('CREATE TABLE migrations (version INTEGER PRIMARY KEY, sha256 TEXT NOT NULL)')
        db.execute('INSERT INTO migrations VALUES (1,?)', (sha256(migration),))
        for table in APPEND_ONLY:
            for operation in ('UPDATE', 'DELETE'):
                db.execute(f"CREATE TRIGGER {table}_no_{operation.lower()} BEFORE {operation} ON {table} BEGIN SELECT RAISE(ABORT,'append-only record'); END")
    finally:
        db.close()
    store = Store(path)
    item, exercise, presentation, decision, answer, diagnosis = example()
    store.put_item(item, exercise)
    store.activate_item(item.item_id, item.revision)
    store.put_decision(decision)
    # The old schema predates the serving record, so the legacy presentation is written as it was.
    with store.connection() as db:
        db.execute('INSERT INTO presentations VALUES (?,?,?,?,?)', (presentation.id, presentation.item_id, presentation.revision, presentation.scheduler_decision_id, encoded(presentation)))
        db.execute("INSERT INTO presentation_status VALUES (?,'open',NULL,NULL)", (presentation.id,))
    store.submit(answer, diagnosis, expected_contract_hash=item.answer_key.contract_sha256,
                 model_policy_version='authored-v1', recorded_at_ms=2001)
    before = store.events(), store.checkpoint()
    migrate(path)
    migrate(path)
    assert (store.events(), store.checkpoint()) == before
    assert inspect_database(path)['counts'] == {'answers': 1, 'diagnoses': 1, 'events': 1, 'checkpoints': 1}
    with store.connection() as db:
        db.execute('PRAGMA recursive_triggers=OFF')
        row = dict(db.execute('SELECT * FROM diagnoses').fetchone())
        with pytest.raises(sqlite3.IntegrityError, match='append-only'):
            db.execute(f"REPLACE INTO diagnoses ({','.join(row)}) VALUES ({','.join('?' for _ in row)})", tuple(row.values()))


def test_verifier_rejects_diagnosis_for_a_different_submitted_surface(tmp_path):
    path = tmp_path / 'corrupt.sqlite'
    store, item, answer, diagnosis = initialize(path)
    store.submit(answer, diagnosis, expected_contract_hash=item.answer_key.contract_sha256,
                 model_policy_version='authored-v1', recorded_at_ms=2001)
    changed = LearnerAnswer.model_validate({**answer.model_dump(), 'raw_text': 'Die'})
    changed = LearnerAnswer.model_validate({**changed.model_dump(), 'payload_sha256': payload_hash(changed)})
    # Simulate a corrupt imported snapshot while retaining the installed schema.
    with store.connection() as db:
        guard = db.execute("SELECT sql FROM sqlite_master WHERE name='answers_no_update'").fetchone()[0]
        db.execute('DROP TRIGGER answers_no_update')
        db.execute('UPDATE answers SET body=?, payload_hash=? WHERE answer_id=?', (encoded(changed), changed.payload_sha256, answer.answer_id))
        db.execute(guard)
    with pytest.raises(ValueError, match='submitted surface'):
        inspect_database(path)
