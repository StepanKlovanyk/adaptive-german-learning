"""The real SQLite transaction boundary calls the same pure learning reducer."""
from pathlib import Path

import pytest

from delearn.domain.contracts import ModelState
from delearn.domain.supporting import Presentation, SchedulerDecision
from delearn.learning.predictor import FrozenHLR, UnitEncoding
from delearn.learning.state import EffectiveEvent, Reducer
from delearn.repro import digest
from delearn.storage.database import migrate
from delearn.storage.probes import example
from delearn.storage.repository import Store

pytestmark = pytest.mark.integration


def test_storage_answer_feedback_restart_and_replay(tmp_path: Path):
    item, exercise, presentation, decision, answer, diagnosis = example()
    encoding = UnitEncoding(unit=item.answer_key.target_units[0], tags={'gender:Masc': 'gender:m'})
    predictor = FrozenHLR(('bias', 'unit_success', 'unit_failure'), (0., .5, -.25), [encoding],
                          model_sha256=digest('integration-control'))
    reducer = Reducer(predictor, [item.answer_key])
    path = tmp_path / 'learning.sqlite'
    migrate(path)
    store = Store(path, reducer)
    store.put_item(item, exercise)
    store.activate_item(item.item_id, item.revision)
    decision = SchedulerDecision(**{**decision.model_dump(), 'predictor_artifact_sha256': predictor.artifact_sha256})
    store.put_decision(decision)
    store.present(presentation)
    _, _, scored = store.submit(answer, diagnosis, model_policy_version=reducer.policy_version, recorded_at_ms=2000,
                                 expected_contract_hash=item.answer_key.contract_sha256)
    before = store.model_state()
    assert before.units[0].weighted_successes == 1.
    assert next(s for s in before.skills if s.skill == 'noun_gender').success_mass == 1.
    feedback = store.acknowledge_feedback(answer.answer_id, received_at_ms=3000, recorded_at_ms=3000)
    restarted = Store(path, Reducer(predictor, [item.answer_key]))
    after = restarted.model_state()
    assert after.units[0].weighted_successes == 1.
    assert after.units[0].last_exposure_at_ms == 3000
    assert after.aggregate_history == before.aggregate_history
    assert ModelState.model_validate_json(after.model_dump_json()) == after
    replayed = reducer.replay([EffectiveEvent(event=e, effective_at_ms=e.occurred_at_ms) for e in [scored, feedback]])
    assert replayed.model == after
    assert restarted.acknowledge_feedback(answer.answer_id, received_at_ms=4000, recorded_at_ms=4000) == feedback
    assert restarted.model_state() == after
