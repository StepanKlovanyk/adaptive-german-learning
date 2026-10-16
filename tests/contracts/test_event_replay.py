"""Randomized raw-evidence replay equivalence, without learned-model stubs."""
import pytest
from hypothesis import given, strategies as st

from delearn.domain.contracts import EvidenceAtom, LearningEvent
from delearn.domain.replay import advance, event_hash, replay

pytestmark = pytest.mark.property


@given(st.lists(st.sampled_from(['success', 'failure', 'neutral']), min_size=1, max_size=30))
def test_incremental_checkpoints_match_every_replayed_prefix(outcomes):
    events = []
    state = replay([])
    for i, outcome in enumerate(outcomes):
        unit = 'de:VERB:gehen|participle.ii.v1'
        event = LearningEvent(event_id=f'event-{i}', sequence=i + 1, occurred_at_ms=1000 + i * 100,
                              recorded_at_ms=1001 + i * 100, kind='answer_scored', answer_id=f'answer-{i}', diagnosis_id=f'diagnosis-{i}',
                              item_id='authored', item_revision=1, format='type_form',
                              atoms=[EvidenceAtom(atom_id=f'atom-{i}', unit_id=unit, skill=None, outcome=outcome,
                                                  weight=0.0 if outcome == 'neutral' else 1.0, constraint_ids=['target'], reason_code='authored')],
                              exposure_unit_ids=[unit] if outcome == 'success' else [], supersedes_event_id=None,
                              model_policy_version='authored', previous_event_sha256=events[-1].event_sha256 if events else None,
                              event_sha256='0' * 64)
        event = LearningEvent.model_validate({**event.model_dump(), 'event_sha256': event_hash(event)})
        events.append(event)
        state = advance(state, event)
        assert state == replay(events)
    if state.units:
        assert state.units[0].successes == outcomes.count('success')
        assert state.units[0].failures == outcomes.count('failure')
    else:
        assert set(outcomes) == {'neutral'}
