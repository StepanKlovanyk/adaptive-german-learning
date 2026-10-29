"""The task envelope for stacked tasks: dependency, sub-choices, and stored bytes that stay unchanged."""
import pytest
from pydantic import ValidationError

from delearn.domain.contracts import LearningEvent
from delearn.domain.task import Slot, SubChoice, Task
from tests.slot_support import (answer_atoms, entries, make_event, pick, reducer_for, seal, slot_of, stack_of, sub_slot,
                                task_of, unit_of)
from delearn.learning.state import initial

ENTRY = pick('praesens_form')
OTHER = pick('noun_gender', mc=True)
SUBS = [('s1', 2, 'praesens_form', 'person'), ('s2', 3, 'praesens_form', 'number')]


def test_a_slot_may_depend_on_the_anchor_and_carry_sub_choices():
    task = stack_of(ENTRY, OTHER, depends=True)
    assert task.slots[1].depends_on == 'a' and task.slots[0].depends_on is None
    sub = sub_slot(ENTRY, 'a', SUBS)
    assert sub.mode == 'multiple_choice' and sub.choices == [] and len(sub.sub_choices) == 2
    stacked = task_of(sub, slot_of(OTHER, 'b', depends_on='a'))
    assert Task.model_validate_json(stacked.model_dump_json()) == stacked


@pytest.mark.parametrize('subs,message', [
    ([('s1', 2, 'praesens_form', 'person'), ('s2', 3, 'praesens_form', 'person')], 'Duplicate sub-choice features'),
    ([('s1', 2, 'praesens_form', 'person'), ('s1', 3, 'praesens_form', 'number')], 'Duplicate sub-choice IDs'),
    ([('s1', 2, 'praesens_form', 'person'), ('s2', 2, 'praesens_form', 'number'), ('s3', 2, 'praesens_form', 'tense')], 'at most two'),
    ([('s1', 2, 'praesens_form', 'case')], 'not an assessed feature'),
    ([('s1', 2, 'partizip_ii', 'verb_form')], 'not an assessed feature'),
])
def test_sub_choices_name_distinct_assessed_features(subs, message):
    with pytest.raises(ValidationError, match=message):
        sub_slot(ENTRY, 'a', subs)


@pytest.mark.parametrize('options', [1, 5])
def test_a_sub_choice_has_two_to_four_options(options):
    with pytest.raises(ValidationError):
        SubChoice(sub_id='s', options=options, skill='praesens_form', feature='person')


def test_a_sub_choice_slot_is_a_choice_slot_without_flat_choices():
    plain = sub_slot(ENTRY, 'a', SUBS)
    fields = plain.model_dump()
    with pytest.raises(ValidationError, match='choice slot without flat choices'):
        Slot(**{**fields, 'mode': 'type_form'})
    with pytest.raises(ValidationError, match='choice slot without flat choices'):
        Slot(**{**fields, 'choices': OTHER.exercise.choices})


def test_dependency_is_only_the_attached_slots_on_the_anchor():
    a, b = slot_of(ENTRY, 'a', typing=True), slot_of(OTHER, 'b', typing=True)
    task_of(a, b.model_copy(update={'depends_on': 'a'}))
    for first, second, message in [
        (a.model_copy(update={'depends_on': 'b'}), b, 'depends on nothing'),
        (a.model_copy(update={'depends_on': 'a'}), b, 'depends on nothing'),
        (a, b.model_copy(update={'depends_on': 'b'}), 'only on the anchor'),
        (a, b.model_copy(update={'depends_on': 'elsewhere'}), 'only on the anchor'),
    ]:
        with pytest.raises(ValidationError, match=message):
            task_of(first, second)


def test_the_two_slots_of_a_task_have_distinct_units():
    a = slot_of(ENTRY, 'a', typing=True)
    with pytest.raises(ValidationError, match='Duplicate slot units'):
        task_of(a, a.model_copy(update={'slot_id': 'b'}))
    assert unit_of(ENTRY) != unit_of(OTHER)


def test_one_slot_tasks_and_v1_events_keep_their_serialized_bytes():
    entry = entries('work-bank')[0]
    slot = slot_of(entry, 'gap')
    assert set(slot.model_dump()) == {'slot_id', 'kind', 'mode', 'unit', 'choices', 'key'}
    task = task_of(slot)
    assert 'depends_on' not in task.model_dump_json() and 'sub_choices' not in task.model_dump_json()
    reducer = reducer_for([task])
    envelope = make_event(initial(reducer.predictor), entry.item.answer_key, 'answer_scored', 'answer', atoms=answer_atoms(entry, 'right'),
                          v2=False, exposures=[unit_of(entry).unit_id])
    assert 'presented_modes' not in envelope.event.model_dump() and 'presented_modes' not in envelope.event.model_dump_json()
    assert envelope.event.credit_policy == 'credit_policy_v1' and envelope.event.history_policy == 'app_assessed_v1'


def test_presented_modes_belong_to_scored_events_of_the_v2_credit_policy():
    reducer = reducer_for([stack_of(ENTRY, OTHER)])
    checkpoint = initial(reducer.predictor)
    task = stack_of(ENTRY, OTHER)
    modes = {'a': 'type_form', 'b': 'type_form'}
    scored = make_event(checkpoint, task, 'answer_scored', 'answer', modes=modes).event
    assert scored.presented_modes == modes and LearningEvent.model_validate_json(scored.model_dump_json()) == scored
    base = scored.model_dump()
    for update, message in [({'presented_modes': None}, 'Presented slot modes'),
                            ({'credit_policy': 'credit_policy_v1'}, 'Presented slot modes'),
                            ({'kind': 'feedback_received', 'diagnosis_id': None}, 'Presented slot modes')]:
        with pytest.raises(ValidationError, match=message):
            seal(LearningEvent(**{**base, **update}))
    v1 = make_event(checkpoint, ENTRY.item.answer_key, 'answer_scored', 'v1', v2=False).event
    with pytest.raises(ValidationError, match='Presented slot modes'):
        LearningEvent(**{**v1.model_dump(), 'presented_modes': modes})
