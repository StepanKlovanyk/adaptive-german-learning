import json

import pytest
from fastapi.testclient import TestClient

from delearn.api.http import create_app
from delearn.api.service import Application
from delearn.domain.contracts import LearnerAnswer
from delearn.storage.verification import inspect_database
from tests.acceptance_cases import acceptance_bank, acceptance_task
from tests.e2e.support import SECRET, Clock, ack, session, submit


@pytest.mark.parametrize('lemma,spelling,raw,pos,outcome,success', [
    ('gehen', 'geht', 'gehst', 'VERB', 'not_accepted', False),
    ('laufen', 'läuft', 'laeuft', 'VERB', 'accepted_with_note', True),
    ('Artikel', 'die', 'DIE', 'DET', 'accepted_with_note', True),
    ('Mann', 'Mann', 'mann', 'NOUN', 'not_accepted', False),
])
def test_answer_acceptance_learning_restart_replay_and_summary(tmp_path, lemma, spelling, raw, pos, outcome, success):
    bank, predictor = acceptance_bank(acceptance_task(lemma, spelling, raw if raw == 'gehst' else None, pos=pos))
    clock = Clock()
    app = Application(tmp_path / 'app.sqlite', predictor, clock=clock)
    app.import_bank(bank)
    client = TestClient(create_app(app, SECRET), headers={'Authorization': 'Bearer ' + SECRET})
    sid = session(client)
    exercise = client.get(f'/sessions/{sid}/next').json()
    with app.store().connection() as db:
        before = app.store().learning_checkpoint(db).model
    result, body = submit(client, clock, exercise, raw=raw)
    assert result.status_code == 200, result.text
    result = result.json()
    assert result['acceptance']['outcome'] == outcome
    assert result['verdict'] == ('correct' if success else 'incorrect')
    assert result['feature_diagnosis']['outcome'] == 'unknown'
    assert not result['feature_diagnosis']['skill_scoreable']
    assert all(f['status'] == 'unknown' for f in result['features'])
    assert all(p['outcome'] == ('success' if success else 'failure') for p in result['projections'])
    if success:
        assert {p['namespace'] for p in result['projections']} == {'unit', 'lemma', 'skill', 'morph'}
        assert 'Правильне написання: ' + spelling in result['explanation']
    else:
        assert {p['namespace'] for p in result['projections']} == {'unit', 'lemma'}
        after = app.store().model_state()
        assert after.skills == before.skills
        assert after.units[0].weighted_failures == before.units[0].weighted_failures + 1
        assert after.units[0].half_life_days < before.units[0].half_life_days
        assert 'Правильна відповідь: ' + spelling + '.' in result['explanation']
        assert 'Не зараховано' not in result['explanation']
        assert ('Іменники пишуться з великої літери' if pos == 'NOUN' else
                'Яку саме ознаку порушено, визначити не вдалося; навичку не змінено.') in result['explanation']
    with app.store().connection() as db:
        saved = LearnerAnswer.model_validate_json(db.execute('SELECT body FROM answers').fetchone()[0])
    assert saved.acceptance.model_dump(mode='json') == result['acceptance']
    assert ack(client, clock, result).status_code == 200
    summary = client.get(f'/sessions/{sid}/summary').json()
    assert summary['items_answered'] == 1 and summary['items_correct'] == int(success)
    progress = client.get('/progress').json()
    assert any(word['lexeme'] == lemma for word in progress['words'])
    if not success:
        skill = bank.entries[0].item.target_skill
        assert not next(s for s in progress['skills'] if s['id'] == skill)['answered']
    restarted = Application(app.path, predictor, clock=clock)
    assert restarted.store().verify_replay()['equal']
    assert inspect_database(app.path)['integrity'] == 'ok'
    retry = TestClient(create_app(restarted, SECRET), headers={'Authorization': 'Bearer ' + SECRET})
    assert retry.post('/answers', json=body, headers={'Idempotency-Key': 'request'}).json() == result


def test_historical_answer_without_acceptance_keeps_neutral_credit():
    from delearn.diagnosis import diagnose
    from delearn.domain.evidence import credit
    from delearn.storage.repository import payload_hash
    from tests.acceptance_cases import learner_answer

    key, lexicon, exercise = acceptance_task('gehen', 'geht', 'gehst')
    answer = learner_answer(exercise, 'gehst')
    body = answer.model_dump(mode='json', exclude={'acceptance'})
    restored = LearnerAnswer.model_validate_json(json.dumps(body))
    assert restored.acceptance is None and payload_hash(restored) == answer.payload_sha256
    diagnosis = diagnose(key, restored, lexicon, exercise=exercise)
    assert all(a.outcome == 'neutral' for a in credit(restored, diagnosis, key, exercise))
