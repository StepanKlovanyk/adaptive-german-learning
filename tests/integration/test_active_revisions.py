"""Archival insertion and activation are distinct, monotonic operations."""
import sqlite3

import pytest

from delearn.domain.boundaries import contract_hash, template_hash
from delearn.domain.contracts import AnswerKey, Exercise, TaskBankItem
from delearn.storage.database import migrate
from delearn.storage.probes import example
from delearn.storage.repository import Store

pytestmark = pytest.mark.integration


def revision(number):
    item, exercise, *_ = example()
    key = AnswerKey.model_validate({**item.answer_key.model_dump(), 'revision': number})
    key = AnswerKey.model_validate({**key.model_dump(), 'contract_sha256': contract_hash(key)})
    exercise = Exercise.model_validate({**exercise.model_dump(), 'revision': number})
    stages = [{**stage.model_dump(), 'item_revision': number, 'contract_sha256': key.contract_sha256,
               'exercise_template_sha256': template_hash(exercise)} for stage in item.validation]
    item = TaskBankItem.model_validate({**item.model_dump(), 'revision': number, 'answer_key': key.model_dump(),
                                      'exercise_template_sha256': template_hash(exercise), 'validation': stages})
    return item, exercise


def stored_revisions(path):
    migrate(path)
    store = Store(path)
    for number in (2, 1):
        store.put_item(*revision(number))
    return store


def test_storing_newer_then_older_revision_does_not_activate_either(tmp_path):
    store = stored_revisions(tmp_path / 'app.sqlite')
    with store.connection() as db:
        assert db.execute('SELECT count(*) FROM items').fetchone()[0] == 2
        assert db.execute('SELECT count(*) FROM active_items').fetchone()[0] == 0


def test_late_older_revision_cannot_replace_an_explicitly_active_newer_revision(tmp_path):
    path = tmp_path / 'app.sqlite'
    migrate(path)
    store = Store(path)
    store.put_item(*revision(2))
    store.activate_item('example', 2)
    store.put_item(*revision(1))
    with pytest.raises(ValueError, match='cannot decrease'):
        store.activate_item('example', 1)
    with store.connection() as db:
        assert db.execute('SELECT revision FROM active_items').fetchone()[0] == 2


@pytest.mark.parametrize('attack', ['update', 'insert_or_replace', 'replace', 'delete'])
def test_sql_cannot_decrease_or_erase_the_active_revision(tmp_path, attack):
    store = stored_revisions(tmp_path / 'app.sqlite')
    with store.connection() as db:
        # Establish the starting state directly so this tests SQL, not activation.
        db.execute('DELETE FROM active_items')
        db.execute("INSERT INTO active_items VALUES ('example',2,'ready')")
        db.execute('PRAGMA recursive_triggers=OFF')
        statements = {
            'update': "UPDATE active_items SET revision=1 WHERE item_id='example'",
            'insert_or_replace': "INSERT OR REPLACE INTO active_items VALUES ('example',1,'ready')",
            'replace': "REPLACE INTO active_items VALUES ('example',1,'ready')",
            'delete': "DELETE FROM active_items WHERE item_id='example'",
        }
        with pytest.raises(sqlite3.IntegrityError, match='active revision'):
            db.execute(statements[attack])
        assert db.execute('SELECT revision FROM active_items').fetchone()[0] == 2
