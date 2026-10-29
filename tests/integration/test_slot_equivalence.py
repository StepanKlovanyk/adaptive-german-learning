"""A one-slot plain task reduces under policy v2 exactly as under v1: the same projections and the same learner state."""
from functools import cache

from delearn.diagnosis.articles import ARTICLE_LEMMA_ID
from delearn.diagnosis.engine import diagnose
from delearn.domain.evidence import credit
from delearn.domain.task import task_from_bank, task_from_key
from delearn.learning.state import initial, projections, task_projections
from tests.diagnosis_cases import all_tasks
from tests.slot_support import answer_atoms, entries, make_event, reducer_for
from tests.unit.test_diagnosis_contracts import answer_for, custom_same_skill, public

ALL = entries('work-bank', 'dtz-bank', 'translation-bank')
CHOICE_WEIGHTS = {1 - 1 / 2, 1 - 1 / 3, 1 - 1 / 4}
AT = 4242


@cache
def bank_context():
    tasks = [task_from_bank(e.item, e.exercise) for e in ALL]
    reducer = reducer_for(tasks, [e.item.answer_key for e in ALL])
    return reducer, initial(reducer.predictor), {t.task_id: t for t in tasks}


def labels(atoms, key):
    unit = next(a for a in atoms if a.skill is None)
    features = [a for a in atoms if a.skill and a.assessed_atom_name != 'skill_incompatibility']
    found = set()
    if unit.reason_code == 'explicit_dont_know':
        found.add('dont know')
    if unit.outcome == 'neutral':
        found.add('neutral unit')
    if unit.outcome == 'failure' and features and all(a.outcome == 'neutral' for a in features):
        found.add('unit failure, features neutral')
    if any(a.outcome == 'failure' for a in features) and any(a.outcome == 'neutral' for a in features):
        found.add('feature failure beside neutral features')
    if any(a.assessed_atom_name == 'skill_incompatibility' for a in atoms):
        found.add('skill incompatibility')
    if any(ARTICLE_LEMMA_ID in c.lookup_lemma_ids for c in key.tested_constraints) and not any(a.outcome != 'neutral' for a in features):
        found.add('article contrast filtering')
    return found


def same_reduction(reducer, checkpoint, key, task, atoms, mode, slot_id):
    """Both policies on the same atoms: equal projections, equal exposures and equal state."""
    wins = [a.unit_id for a in atoms if a.skill is None and a.outcome == 'success']
    one = make_event(checkpoint, key, 'answer_scored', 'answer', atoms=atoms, exposures=wins, v2=False, fmt=mode, at=AT)
    two = make_event(checkpoint, task, 'answer_scored', 'answer', atoms=atoms, exposures=wins, modes={slot_id: mode}, at=AT)
    first, second = projections(one.event, key), task_projections(two.event, task)
    assert first == second
    state = checkpoint.model
    assert (reducer.apply_knowledge(state, tuple(first), set(wins), AT) == reducer.apply_knowledge(state, tuple(second), set(wins), AT))
    return first


def test_every_bank_entry_reduces_alike_under_both_policies():
    reducer, checkpoint, tasks = bank_context()
    seen, weights, count = set(), set(), 0
    for entry in ALL:
        key = entry.item.answer_key
        task = tasks[entry.item.item_id]
        unit = key.target_units[0]
        cells = sorted({c.surface for c in entry.material.cells if c.lemma_id == unit.lemma_id} - set(key.accepted_answers))
        typing = [('right', {}), ('dont_know', {}), ('wrong', {})]
        typing += [('wrong', {'raw': surface}) for surface in cells[:3]] + [('wrong', {'raw': '?', 'accept': False})]
        scenarios = [(how, 'type_form', extra) for how, extra in typing]
        if entry.exercise.format == 'multiple_choice':
            scenarios += [('choice_right', 'multiple_choice', {}), *(('choice_wrong', 'multiple_choice', {}) for _ in key.distractors[:1])]
        for how, mode, extra in scenarios:
            atoms = answer_atoms(entry, how, **extra)
            if how == 'right' or how.startswith('choice'):
                assert next(a for a in atoms if a.skill is None).outcome == ('success' if how.endswith('right') else 'failure')
            first = same_reduction(reducer, checkpoint, key, task, atoms, mode, 'gap')
            count += 1
            seen |= labels(atoms, key)
            if how == 'choice_right':
                weights.add(next(p.weight for p in first if p.namespace == 'unit'))
    assert weights == CHOICE_WEIGHTS and count > 3000
    assert {'dont know', 'neutral unit', 'unit failure, features neutral', 'feature failure beside neutral features'} <= seen


def test_authored_keys_reduce_alike_including_article_filtering_and_skill_incompatibility():
    rows = [row for rows in all_tasks().values() for row in rows]
    ambiguous, lexicon = custom_same_skill([{'person': 2, 'number': 'Sing', 'tense': 'Pres'}, {'person': 3, 'number': 'Plur', 'tense': 'Pres'}])
    incomplete, partial = custom_same_skill([{'person': 2, 'number': 'Sing', 'tense': 'Pres'}], complete=False)
    extra = [(ambiguous, lexicon, 'testform'), (incomplete, partial, 'testform')]
    keys = {key.exercise_id: key for key, *_ in rows} | {key.exercise_id: key for key, *_ in extra}
    tasks = {key.exercise_id: task_from_key(key, key.tested_constraints[0].skill) for key in keys.values()}
    reducer = reducer_for(list(tasks.values()), list(keys.values()))
    checkpoint = initial(reducer.predictor)
    seen = set()
    cases = [(key, lex, raw) for key, lex, good, bad in rows for raw in (good, bad)] + extra
    for key, lex, raw in cases:
        answers = [answer_for(key, raw)] + ([answer_for(key, kind='dont_know', raw=None)] if raw != 'testform' else [])
        for answer in answers:
            diagnosis = diagnose(key, answer, lex)
            atoms = credit(answer, diagnosis, key, public(key))
            same_reduction(reducer, checkpoint, key, tasks[key.exercise_id], atoms, 'type_form', 'gap')
            seen |= labels(atoms, key)
    assert {'article contrast filtering', 'skill incompatibility', 'neutral unit', 'dont know',
            'feature failure beside neutral features'} <= seen
