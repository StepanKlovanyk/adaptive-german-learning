"""Shared fixtures for the tests of credit and reducer policy v2: real bank keys wrapped as slots and tasks."""
from functools import cache
from importlib.resources import files

from delearn.api.models import BankBundle
from delearn.domain.contracts import Exercise, LearnerAnswer, LearningEvent
from delearn.domain.handlers import handlers
from delearn.domain.kinds import CURRENT
from delearn.domain.replay import event_hash
from delearn.domain.task import Slot, SubChoice, Task
from delearn.learning.predictor import FrozenHLR, UnitEncoding
from delearn.learning.state import EffectiveEvent, Reducer, initial
from delearn.repro import digest

BANKS = ('work-bank', 'dtz-bank', 'translation-bank')
V2 = dict(model_policy_version='learning_state_v2', credit_policy='credit_policy_v2')


@cache
def entries(*names):
    bundles = [BankBundle.model_validate_json(files('delearn').joinpath(f'data/{name}.json').read_text(encoding='utf-8'))
               for name in names or BANKS]
    return tuple(entry for bundle in bundles for entry in bundle.entries)


def typed(exercise: Exercise) -> Exercise:
    return Exercise.model_validate({**exercise.model_dump(), 'format': 'type_form', 'choices': []})


def pick(skill, *, index=0, lemma=None, other_than=(), morph=None, mc=None):
    """A grammar bank entry of a skill, by position among those that satisfy the conditions."""
    found = []
    for entry in entries('work-bank', 'dtz-bank'):
        unit = entry.item.answer_key.target_units[0]
        if entry.item.target_skill != skill or unit.unit_id in other_than:
            continue
        if lemma is not None and unit.lemma_id != lemma:
            continue
        if mc is not None and (entry.exercise.format == 'multiple_choice') != mc:
            continue
        if morph is not None and unit.form != morph:
            continue
        found.append(entry)
    return found[index]


def unit_of(entry):
    return entry.item.answer_key.target_units[0]


def slot_of(entry, slot_id, *, typing=False, **extra) -> Slot:
    """The entry as a slot: its frozen public form, or typing only."""
    exercise = typed(entry.exercise) if typing else entry.exercise
    return Slot(slot_id=slot_id, kind=entry.item.target_skill, mode=exercise.format, unit=unit_of(entry),
                choices=exercise.choices, key=entry.item.answer_key, **extra)


def task_of(*slots, task_id='stack', sentence=None) -> Task:
    sentence = sentence or ' und '.join('{' + s.slot_id + '}' for s in slots)
    return Task(registry_id=CURRENT.registry_id, task_id=task_id, revision=1, status='ready', sentence_with_marker=sentence,
                slots=list(slots), bank=None)


def answer_atoms(entry, how, answer_id='answer', *, exercise=None, raw=None, accept=True):
    """The atoms that today's credit rule gives for a real answer to a bank entry.

    how: right / wrong / dont_know, as typed text or as a choice (``choice_right`` / ``choice_wrong``); ``raw`` types
    that text instead; without ``accept`` the answer has no acceptance record, as in historical records."""
    key = entry.item.answer_key
    if how.startswith('choice'):
        public = exercise or entry.exercise
        assert public.format == 'multiple_choice'
        right = how == 'choice_right'
        choice = next(c for c in public.choices if (c.text in key.accepted_answers) == right)
        raw, kind, choice_id = None, 'choice', choice.choice_id
    else:
        public = exercise or typed(entry.exercise)
        raw = raw or {'right': key.canonical_answer, 'wrong': key.distractors[0].surface if key.distractors else '?'}.get(how)
        kind, choice_id = ('dont_know', None) if how == 'dont_know' else ('text', None)
    answer = LearnerAnswer(answer_id=answer_id, presentation_id=public.presentation_id, exercise_id=key.exercise_id,
                           exercise_revision=key.revision, submitted_at_ms=100, kind=kind, raw_text=raw, choice_id=choice_id,
                           elapsed_ms=10, idempotency_key='request', payload_sha256='0' * 64)
    kinds = handlers(entry.item.target_skill)
    diagnosis = kinds.diagnose(key, answer, entry.material, public)
    if accept:
        answer = LearnerAnswer.model_validate({**answer.model_dump(), 'acceptance': kinds.accept(key, answer, diagnosis, entry.material)})
    return kinds.credit(answer, diagnosis, key, public)


def reducer_for(tasks=(), keys=()) -> Reducer:
    units = {s.unit.unit_id: s.unit for t in tasks for s in t.slots} | {u.unit_id: u for k in keys for u in k.target_units}
    predictor = FrozenHLR(('bias', 'unit_success', 'unit_failure'), (0., .5, -.25),
                          [UnitEncoding(unit=u) for u in units.values()], model_sha256=digest('slot-credit-control'))
    return Reducer(predictor, list(keys), list(tasks))


def seal(event: LearningEvent) -> LearningEvent:
    return LearningEvent(**{**event.model_dump(), 'event_sha256': event_hash(event)})


def make_event(checkpoint, task_or_key, kind, answer_id, *, atoms=(), exposures=(), modes=None, at=1000, v2=True,
               fmt='type_form', **changes) -> EffectiveEvent:
    """A sealed event after the checkpoint; v2 by default (task), v1 for a key."""
    item_id, revision = (task_or_key.task_id, task_or_key.revision) if v2 else (task_or_key.exercise_id, task_or_key.revision)
    model = checkpoint.model
    sequence = model.last_event_sequence + 1
    fields = dict(event_id=digest([answer_id, kind]), sequence=sequence, occurred_at_ms=at, recorded_at_ms=at, kind=kind,
                  answer_id=answer_id, diagnosis_id=digest([answer_id, 'diagnosis']) if kind == 'answer_scored' else None,
                  item_id=item_id, item_revision=revision, format=fmt, atoms=list(atoms), exposure_unit_ids=list(exposures),
                  supersedes_event_id=None, model_policy_version='learning_state_v1',
                  previous_event_sha256=model.event_prefix_sha256 if sequence > 1 else None, event_sha256='0' * 64)
    if v2:
        fields.update(V2)
        if kind == 'answer_scored':
            fields['presented_modes'] = modes
    event = LearningEvent(**{**fields, **changes})
    return EffectiveEvent(event=seal(event), effective_at_ms=at)


def score(reducer, task, atoms, modes, answer_id='answer', *, checkpoint=None, at=1000):
    """Advance by a scored v2 event whose exposures are its unit successes; returns (checkpoint, event)."""
    checkpoint = checkpoint or initial(reducer.predictor)
    wins = [a.unit_id for a in atoms if a.skill is None and a.outcome == 'success']
    envelope = make_event(checkpoint, task, 'answer_scored', answer_id, atoms=atoms, exposures=wins, modes=modes, at=at)
    return reducer.advance(checkpoint, envelope), envelope


def acknowledge(reducer, task, checkpoint, answer_id='answer', at=2000):
    answer = checkpoint.answers[answer_id]
    envelope = make_event(checkpoint, task, 'feedback_received', answer_id, exposures=answer.unit_ids, at=at)
    return reducer.advance(checkpoint, envelope), envelope


def unit_atom(atoms, unit_id):
    return next(a for a in atoms if a.skill is None and a.unit_id == unit_id)


def stack_of(first, second, *, depends=False):
    """A two-slot typing task from two bank entries."""
    return task_of(slot_of(first, 'a', typing=True), slot_of(second, 'b', typing=True, depends_on='a' if depends else None))


def sub_slot(entry, slot_id, subs, **extra) -> Slot:
    return Slot(slot_id=slot_id, kind=entry.item.target_skill, mode='multiple_choice', unit=unit_of(entry), choices=[],
                key=entry.item.answer_key, sub_choices=[SubChoice(sub_id=i, options=k, skill=s, feature=f) for i, k, s, f in subs],
                **extra)
