"""Saved-artifact verification, SQL constraint probes and independent checkpoint replay."""
from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

from delearn.domain.contracts import Diagnosis, Exercise, LearnerAnswer, LearningEvent, ModelState, TaskBankItem, require
from delearn.domain.boundaries import validate_pair, validate_submission
from delearn.domain.handlers import handlers
from delearn.domain.replay import EvidenceCheckpoint, replay
from delearn.domain.schemas import REQUIRED, SUPPORTING, export, inspect_public_schema, schema_for
from delearn.repro import ROOT, Run, canonical, digest, load_json, save_json, sha256, verify_run
from delearn.storage.database import APPEND_ONLY, migrate, transaction
from delearn.storage.repository import Store, payload_hash
from delearn.storage.probes import duplicate_probe, initialize


def inspect_database(path: Path) -> dict:
    store = Store(path)
    with store.connection() as db:
        require(db.execute('PRAGMA recursive_triggers').fetchone()[0] == 1, 'Recursive triggers are disabled')
        require(db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok', 'SQLite integrity check failed')
        require(not db.execute('PRAGMA foreign_key_check').fetchall(), 'Foreign key violation')
        migrations = {r[0]: r[1] for r in db.execute('SELECT version,sha256 FROM migrations')}
        expected = {int(p.name.split('_')[0]): sha256(p) for p in (Path(__file__).parent / 'migrations').glob('*.sql')}
        require(migrations == expected, 'Migrations differ')
        schema = {r[0]: r[1] for r in db.execute("SELECT name,sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY name")}
        for table in APPEND_ONLY:
            for operation in ('update', 'delete', 'replace'):
                require(f'{table}_no_{operation}' in schema, 'Append-only guard missing')
        for name in ('active_items_no_replace', 'active_items_monotonic', 'active_items_no_delete',
                     'active_items_no_reapproval', 'active_items_ready_insert_guard', 'active_items_ready_update_guard'):
            require(name in schema, 'Active revision guard missing')
        for row in db.execute("SELECT i.body FROM active_items a JOIN items i USING(item_id,revision) WHERE a.status='ready'"):
            active = TaskBankItem.model_validate_json(row[0])
            require(active.status == 'ready' and len(active.answer_key.target_units) == 1, 'Active ready item is not serveable')
        counts = {name: db.execute(f'SELECT count(*) FROM {name}').fetchone()[0] for name in ('answers', 'diagnoses', 'events', 'checkpoints')}
        events = store._events(db)
        prior = None
        for index, event in enumerate(events, 1):
            # Independently hash the saved JSON, excluding only the self digest.
            raw = load_json_value(db.execute('SELECT body FROM events WHERE sequence=?', (index,)).fetchone()[0])
            saved_hash = raw.pop('event_sha256')
            require(hashlib.sha256(canonical(raw)).hexdigest() == saved_hash, 'Saved event hash differs')
            require(raw['previous_event_sha256'] == prior, 'Saved event prefix differs')
            prior = saved_hash
            row = db.execute('SELECT * FROM checkpoints WHERE sequence=?', (index,)).fetchone()
            require(row is not None, 'Missing checkpoint')
            state = EvidenceCheckpoint.model_validate_json(row['body'])
            require(state == replay(events[:index]), 'Incremental checkpoint differs from replay')
            require(row['event_prefix_hash'] == event.event_sha256 and row['state_hash'] == digest(state.model_dump(mode='json')), 'Checkpoint hash mismatch')
            answer_row = db.execute('SELECT body FROM answers WHERE answer_id=?', (event.answer_id,)).fetchone()
            answer = LearnerAnswer.model_validate_json(answer_row[0])
            require(answer.exercise_id == event.item_id and answer.exercise_revision == event.item_revision, 'Event item differs from answer')
        require(counts['checkpoints'] == counts['events'], 'Every event needs exactly one checkpoint')
        require(counts['answers'] == counts['diagnoses'] == sum(e.kind == 'answer_scored' for e in events), 'Missing scored answer/diagnosis')
        for row in db.execute('SELECT * FROM items'):
            item = TaskBankItem.model_validate_json(row['body'])
            require((row['item_id'], row['revision'], row['resource_hash'], row['contract_hash']) == (item.item_id, item.revision, item.answer_key.dictionary_manifest_sha256, item.answer_key.contract_sha256), 'Item SQL identity differs from JSON')
            validate_pair(Exercise.model_validate_json(row['exercise']), item)
        for row in db.execute('SELECT * FROM answers'):
            answer = LearnerAnswer.model_validate_json(row['body'])
            require((row['answer_id'], row['presentation_id'], row['idempotency_key'], row['payload_hash']) == (answer.answer_id, answer.presentation_id, answer.idempotency_key, answer.payload_sha256), 'Answer SQL identity differs from JSON')
            require(answer.payload_sha256 == payload_hash(answer), 'Saved answer payload hash differs')
            diag = db.execute('SELECT * FROM diagnoses WHERE answer_id=?', (answer.answer_id,)).fetchone()
            diagnosis = Diagnosis.model_validate_json(diag['body'])
            require((diag['diagnosis_id'], diag['answer_id']) == (diagnosis.diagnosis_id, diagnosis.answer_id), 'Diagnosis SQL identity differs from JSON')
            item_row = db.execute('SELECT body,exercise FROM items WHERE item_id=? AND revision=?', (answer.exercise_id, answer.exercise_revision)).fetchone()
            item = TaskBankItem.model_validate_json(item_row['body'])
            require(diagnosis.resource_manifest_sha256 == item.answer_key.dictionary_manifest_sha256, 'Diagnosis resource hash differs from key')
            validate_submission(answer, diagnosis, item.answer_key, Exercise.model_validate_json(item_row['exercise']))
            scored = next(e for e in events if e.answer_id == answer.answer_id and e.kind == 'answer_scored')
            require(scored.atoms == handlers(item.target_skill).credit(answer, diagnosis, item.answer_key, Exercise.model_validate_json(item_row['exercise'])), 'Saved credit differs from frozen policy')
        for row in db.execute('SELECT * FROM events'):
            event = LearningEvent.model_validate_json(row['body'])
            require(tuple(row[k] for k in ('sequence','event_id','answer_id','diagnosis_id','kind','supersedes_event_id','previous_event_hash','event_hash')) == (event.sequence,event.event_id,event.answer_id,event.diagnosis_id,event.kind,event.supersedes_event_id,event.previous_event_sha256,event.event_sha256), 'Event SQL identity differs from JSON')
        for row in db.execute("SELECT body FROM records WHERE family='ModelState'"):
            state = ModelState.model_validate_json(row[0])
            require(state.last_event_sequence == 0 or state.last_event_sequence <= len(events), 'Model checkpoint exceeds event prefix')
            expected_prefix = events[state.last_event_sequence - 1].event_sha256 if state.last_event_sequence else '0' * 64
            require(state.event_prefix_sha256 == expected_prefix, 'Model state prefix differs from evidence')
        return {'integrity': 'ok', 'foreign_keys': 'ok', 'counts': counts, 'checkpoints_replayed': len(events),
                'schema_sha256': digest(schema), 'sql_schema': schema, 'migration_hashes': {str(k): v for k, v in migrations.items()}}


def load_json_value(text: str):
    import json
    return json.loads(text)


def sql_uniqueness_probes(path: Path) -> dict:
    """Bypass application checks; real duplicate INSERTs must fail in SQLite."""
    store = Store(path)
    results = {}
    with store.connection() as db:
        answer = dict(db.execute('SELECT * FROM answers LIMIT 1').fetchone())
        event = dict(db.execute("SELECT * FROM events WHERE kind='answer_scored' LIMIT 1").fetchone())
        feedback = dict(db.execute("SELECT * FROM events WHERE kind='feedback_received' LIMIT 1").fetchone())
        for label, table, row, updates in (
            ('one_answer_per_presentation', 'answers', answer, {'answer_id': 'duplicate-answer', 'idempotency_key': 'new-key'}),
            ('one_payload_per_idempotency_key', 'answers', answer, {'answer_id': 'duplicate-key-answer', 'presentation_id': 'unused-presentation'}),
            ('one_scored_event_per_answer', 'events', event, {'sequence': 50, 'event_id': 'duplicate-score', 'event_hash': '1' * 64}),
            ('one_feedback_event_per_answer', 'events', feedback, {'sequence': 51, 'event_id': 'duplicate-feedback', 'event_hash': '2' * 64}),
        ):
            candidate = {**row, **updates}
            try:
                with transaction(db):
                    # Isolate native uniqueness constraints from the insert guard.
                    # The failed transaction rolls this DDL back too.
                    db.execute(f'DROP TRIGGER {table}_no_replace')
                    db.execute(f"INSERT INTO {table} ({','.join(candidate)}) VALUES ({','.join('?' for _ in candidate)})", tuple(candidate.values()))
            except sqlite3.IntegrityError as error:
                require('UNIQUE constraint failed' in str(error), f'{label} failed for another reason')
                results[label] = str(error)
            else:
                raise ValueError(f'SQL allowed {label}')
    return results


def sql_replacement_probes(path: Path) -> dict:
    """Exercise both replacement spellings on every immutable table.

    Unused tables get transaction-local SQL fixtures only; no LLM inference or
    learner activity is fabricated in the persisted ledger.
    """
    results = {}
    with Store(path).connection() as db:
        try:
            for recursive in (0, 1):
                db.execute(f'PRAGMA recursive_triggers={recursive}')
                for table in APPEND_ONLY:
                    with transaction(db):
                        db.execute('SAVEPOINT replacement_probe')
                        try:
                            if table == 'llm_calls' and not db.execute('SELECT 1 FROM llm_calls').fetchone():
                                db.execute("INSERT INTO llm_calls VALUES ('sql-probe','sql-probe',1,'{}')")
                            if table == 'records' and not db.execute('SELECT 1 FROM records').fetchone():
                                db.execute("INSERT INTO records VALUES ('sql-probe','sql-probe','{}')")
                            row = db.execute(f'SELECT * FROM {table} LIMIT 1').fetchone()
                            require(row is not None, f'Replacement probe lacks an authored {table} row')
                            before = [tuple(r) for r in db.execute(f'SELECT * FROM {table}')]
                            candidate = {**dict(row), 'body': '{}'}
                            for verb in ('INSERT OR REPLACE', 'REPLACE'):
                                try:
                                    db.execute(f"{verb} INTO {table} ({','.join(candidate)}) VALUES ({','.join('?' for _ in candidate)})", tuple(candidate.values()))
                                except sqlite3.IntegrityError as error:
                                    require('append-only' in str(error), 'Replacement failed for an unrelated reason')
                                    results[f'{table}/{recursive}/{verb}'] = str(error)
                                else:
                                    raise ValueError(f'Replacement overwrote immutable {table}')
                                require([tuple(r) for r in db.execute(f'SELECT * FROM {table}')] == before, 'Replacement changed saved rows')
                        finally:
                            db.execute('ROLLBACK TO replacement_probe')
                            db.execute('RELEASE replacement_probe')
        finally:
            db.execute('PRAGMA recursive_triggers=ON')
    return results


def rollback_probe(path: Path) -> dict:
    store, item, answer, diagnosis = initialize(path)
    with store.connection() as db:
        db.execute("CREATE TRIGGER fail_checkpoint BEFORE INSERT ON checkpoints BEGIN SELECT RAISE(ABORT,'injected checkpoint failure'); END")
    try:
        store.submit(answer, diagnosis, expected_contract_hash=item.answer_key.contract_sha256, model_policy_version='handcrafted-storage-v1', recorded_at_ms=2001)
    except sqlite3.IntegrityError as error:
        require('injected checkpoint failure' in str(error), 'Unexpected rollback failure')
    else:
        raise ValueError('Rollback fault did not abort')
    with store.connection() as db:
        db.execute('DROP TRIGGER fail_checkpoint')
        require(all(db.execute(f'SELECT count(*) FROM {table}').fetchone()[0] == 0 for table in ('answers', 'diagnoses', 'events', 'checkpoints')), 'Partial answer effects survived rollback')
        require(db.execute('SELECT status FROM presentation_status').fetchone()[0] == 'open', 'Presentation closed despite rollback')
    store.submit(answer, diagnosis, expected_contract_hash=item.answer_key.contract_sha256, model_policy_version='handcrafted-storage-v1', recorded_at_ms=2001)
    return {'injected_sql_failure': True, 'partial_rows_after_rollback': 0, 'retry_committed': True}


def migrate_run(db_path: Path) -> None:
    target = db_path.resolve()
    require(target.parent.parent == ROOT / 'runs' and target.name == 'app.sqlite', 'CLI database snapshots use runs/<run-id>/app.sqlite')
    with Run(target.parent.name, 'storage', ['dlab', 'db', 'migrate', '--db', f'runs/{target.parent.name}/app.sqlite']) as run:
        migrate(target)
        export(run.path / 'schemas')
        snapshot = inspect_database(target)
        save_json(run.path / 'migration.json', snapshot)
        run.log(f"Storage migrated: {len(snapshot['migration_hashes'])} migration; {len(REQUIRED)} required schema families")


def verify_storage(path: Path, run: Run) -> dict:
    manifest = verify_run(path)
    require(manifest.experiment == 'storage', 'Not a storage migration snapshot')
    for model in REQUIRED + SUPPORTING:
        require(load_json(path / 'schemas' / (model.__name__ + '.schema.json')) == schema_for(model), 'Schema export changed')
    inspect_public_schema(load_json(path / 'schemas/Exercise.schema.json'))
    migration = inspect_database(path / 'app.sqlite')
    require(migration == load_json(path / 'migration.json'), 'Migration evidence differs from actual SQLite')
    concurrency = duplicate_probe(run.path / 'duplicates.sqlite')
    uniqueness = sql_uniqueness_probes(run.path / 'duplicates.sqlite')
    replacements = sql_replacement_probes(run.path / 'duplicates.sqlite')
    rollback = rollback_probe(run.path / 'rollback.sqlite')
    duplicate_database = inspect_database(run.path / 'duplicates.sqlite')
    require(duplicate_database['counts'] == {'answers': 1, 'diagnoses': 1, 'events': 2, 'checkpoints': 2}, 'Exactly-once counts differ')
    rollback_database = inspect_database(run.path / 'rollback.sqlite')
    result = {'artifact_kind': 'storage', 'verified': path.name, 'required_schema_families': [m.__name__ for m in REQUIRED],
              'public_schema_reachable_properties': sorted(inspect_public_schema(schema_for(Exercise))),
              'concurrency': concurrency, 'sql_uniqueness': uniqueness, 'sql_replacement_guards': replacements, 'rollback': rollback,
              'duplicate_database': duplicate_database, 'rollback_database': rollback_database,
              'learning_model_status': 'not_run; checkpoints are model-independent evidence indexes'}
    save_json(run.path / 'storage-evidence.json', result)
    return {k: result[k] for k in ('artifact_kind', 'verified', 'required_schema_families', 'concurrency', 'sql_uniqueness', 'rollback', 'learning_model_status')} | {
        'counts': duplicate_database['counts'], 'checkpoints_replayed': duplicate_database['checkpoints_replayed'],
        'replacement_probes_passed': len(replacements), 'evidence_file': 'storage-evidence.json',
    }
