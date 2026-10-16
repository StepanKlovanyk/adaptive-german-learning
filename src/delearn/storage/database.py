"""Short SQLite transactions with checked, numbered migrations."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from collections.abc import Iterator
from threading import Lock, RLock

from delearn.repro import sha256

_WRITER_LOCKS: dict[str, RLock] = {}
_LOCKS_GUARD = Lock()


def writer_lock(path: Path) -> RLock:
    # Avoid a same-process busy-handler herd; SQLite constraints remain authoritative
    # across processes and across independent connections.
    key = str(path.resolve()).casefold()
    with _LOCKS_GUARD:
        return _WRITER_LOCKS.setdefault(key, RLock())


APPEND_ONLY = ('items', 'scheduler_decisions', 'presentations', 'answers', 'diagnoses', 'events', 'checkpoints', 'llm_calls', 'records')


def connect(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path, timeout=5, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA foreign_keys=ON')
    db.execute('PRAGMA recursive_triggers=ON')
    if db.execute('PRAGMA recursive_triggers').fetchone()[0] != 1:
        db.close()
        raise RuntimeError('Recursive SQLite triggers are required')
    db.execute('PRAGMA busy_timeout=5000')
    db.execute('PRAGMA synchronous=FULL')
    return db


@contextmanager
def transaction(db: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    path = Path(db.execute('PRAGMA database_list').fetchone()[2])
    with writer_lock(path):
        db.execute('BEGIN IMMEDIATE')
        try:
            yield db
            db.execute('COMMIT')
        finally:
            # Includes cancellation and failures without swallowing their exception.
            if db.in_transaction:
                db.execute('ROLLBACK')


def migrate(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with_connection = connect(path)
    try:
        with_connection.execute('PRAGMA journal_mode=WAL')
        with transaction(with_connection) as db:
            db.execute('CREATE TABLE IF NOT EXISTS migrations (version INTEGER PRIMARY KEY, sha256 TEXT NOT NULL)')
            scripts = sorted((Path(__file__).parent / 'migrations').glob('*.sql'))
            applied = dict(db.execute('SELECT version, sha256 FROM migrations').fetchall())
            expected = {int(p.name.split('_')[0]): sha256(p) for p in scripts}
            if any(v not in expected or expected[v] != h for v, h in applied.items()):
                raise ValueError('Migration history differs from installed scripts')
            for script in scripts:
                version = int(script.name.split('_')[0])
                if version in applied:
                    continue
                # complete_statement preserves trigger bodies; executescript would commit.
                statement = ''
                for line in script.read_text(encoding='utf-8').splitlines(keepends=True):
                    statement += line
                    if sqlite3.complete_statement(statement):
                        db.execute(statement)
                        statement = ''
                if statement.strip():
                    raise ValueError('Incomplete SQL migration statement')
                for table in APPEND_ONLY:
                    for operation in ('UPDATE', 'DELETE'):
                        db.execute(f"CREATE TRIGGER IF NOT EXISTS {table}_no_{operation.lower()} BEFORE {operation} ON {table} BEGIN SELECT RAISE(ABORT, 'append-only record'); END")
                db.execute('INSERT INTO migrations VALUES (?,?)', (version, expected[version]))
    finally:
        with_connection.close()
