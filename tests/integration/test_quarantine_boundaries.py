"""A deactivated revision cannot be served or create new feedback evidence."""
import pytest

from delearn.storage.probes import initialize
from delearn.storage.repository import StalePresentation, Store

pytestmark = pytest.mark.integration


@pytest.mark.parametrize('status', ['quarantined', 'pending', 'retired'])
@pytest.mark.parametrize('operation', ['public_exercise', 'acknowledge_feedback'])
def test_deactivated_revision_blocks_live_serving_and_new_feedback(tmp_path, status, operation):
    path = tmp_path / 'app.sqlite'
    store, item, answer, diagnosis = initialize(path)
    store.submit(answer, diagnosis, expected_contract_hash=item.answer_key.contract_sha256,
                 model_policy_version='authored-v1', recorded_at_ms=2001)
    before_events, before_state = store.events(), store.checkpoint()
    store.set_item_status(item.item_id, item.revision, status)
    restarted = Store(path)
    with pytest.raises(StalePresentation, match='unavailable'):
        if operation == 'public_exercise':
            restarted.public_exercise(answer.presentation_id)
        else:
            restarted.acknowledge_feedback(answer.answer_id, received_at_ms=3000, recorded_at_ms=3001)
    assert restarted.events() == before_events
    assert restarted.checkpoint() == before_state


def test_existing_acknowledgement_replays_after_quarantine_without_new_evidence(tmp_path):
    store, item, answer, diagnosis = initialize(tmp_path / 'app.sqlite')
    store.submit(answer, diagnosis, expected_contract_hash=item.answer_key.contract_sha256,
                 model_policy_version='authored-v1', recorded_at_ms=2001)
    earlier = store.acknowledge_feedback(answer.answer_id, received_at_ms=3000, recorded_at_ms=3001)
    store.set_item_status(item.item_id, item.revision, 'quarantined')
    before = store.checkpoint()
    assert store.acknowledge_feedback(answer.answer_id, received_at_ms=9000, recorded_at_ms=9001) == earlier
    assert store.checkpoint() == before
    assert len(store.events()) == 2
