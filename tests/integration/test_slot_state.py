"""Reducer policy v2 on synthetic two-slot tasks built from real bank keys: every clause of the rule."""
import pytest

from delearn.domain.contracts import AnswerKey, Constraint, EvidenceAtom
from delearn.domain.slot_credit import credit_task
from delearn.domain.task import Slot, SubChoice
from delearn.learning.state import EffectiveEvent, Reducer, initial, task_projections
from tests.slot_support import (acknowledge, answer_atoms, entries, make_event, pick, reducer_for, score, slot_of, stack_of,
                                sub_slot, task_of, unit_of)

A, B = pick('praesens_form'), pick('noun_gender', mc=True)
TYPED = {'a': 'type_form', 'b': 'type_form'}
SUBS = [('s1', 2, 'praesens_form', 'person'), ('s2', 3, 'praesens_form', 'number')]
HALF = 1 - 1 / 2
THIRD = 1 - 1 / 3


def table(projections):
    return sorted((p.namespace, p.target.split('|')[-1] if p.namespace == 'unit' else p.target, p.outcome, p.weight)
                  for p in projections)


def of(projections, namespace):
    return [row[1:] for row in table(projections) if row[0] == namespace]


def unit_state(checkpoint, entry):
    return next(u for u in checkpoint.model.units if u.unit_id == unit_of(entry).unit_id)


def skill_state(checkpoint, skill):
    return next(s for s in checkpoint.model.skills if s.skill == skill)


def history(checkpoint):
    return {(h.namespace, h.key): (h.successes, h.failures) for h in checkpoint.model.aggregate_history}


def run(task, atoms, modes=None, **kwargs):
    reducer = reducer_for([task])
    checkpoint, envelope = score(reducer, task, atoms, modes or {s.slot_id: 'type_form' for s in task.slots}, **kwargs)
    return reducer, checkpoint, envelope, task_projections(envelope.event, task)


def test_both_slots_right_credit_one_unit_per_slot_and_one_lemma_per_task():
    task = stack_of(A, B)
    atoms = credit_task('answer', task, [answer_atoms(A, 'right'), answer_atoms(B, 'right')])
    reducer, checkpoint, envelope, projected = run(task, atoms)
    assert [(p.target, p.outcome) for p in projected if p.namespace == 'unit'] == [
        (unit_of(B).unit_id, 'success'), (unit_of(A).unit_id, 'success')]
    assert of(projected, 'lemma') == [(unit_of(A).lemma_id, 'success', 1.)]
    assert of(projected, 'skill') == [('noun_gender', 'success', 1.), ('praesens_form', 'success', 1.)]
    assert len(of(projected, 'morph')) == 5
    assert unit_state(checkpoint, A).weighted_successes == unit_state(checkpoint, B).weighted_successes == 1.
    assert history(checkpoint)[('lemma', unit_of(A).lemma_id)] == (1., 0.)
    assert ('lemma', unit_of(B).lemma_id) not in history(checkpoint)
    assert checkpoint.answers['answer'].unit_ids == sorted([unit_of(A).unit_id, unit_of(B).unit_id])
    assert checkpoint.answers['answer'].policy == 'learning_state_v2' and checkpoint.model.pending_feedback_answer_ids == ['answer']
    done, _ = acknowledge(reducer, task, checkpoint)
    assert done.model.pending_feedback_answer_ids == [] and unit_state(done, A).introduced and unit_state(done, B).introduced
    assert reducer.replay([envelope, acknowledge(reducer, task, checkpoint)[1]]) == done


def test_anchor_right_and_attached_wrong():
    task = stack_of(A, B)
    atoms = credit_task('answer', task, [answer_atoms(A, 'right'), answer_atoms(B, 'wrong')])
    _, checkpoint, envelope, projected = run(task, atoms)
    assert dict(((p.namespace, p.target), p.outcome) for p in projected if p.namespace in {'unit', 'skill'}) == {
        ('unit', unit_of(A).unit_id): 'success', ('unit', unit_of(B).unit_id): 'failure',
        ('skill', 'praesens_form'): 'success', ('skill', 'noun_gender'): 'failure'}
    assert of(projected, 'lemma') == [(unit_of(A).lemma_id, 'success', 1.)]
    assert envelope.event.exposure_unit_ids == [unit_of(A).unit_id]
    assert unit_state(checkpoint, B).weighted_failures == 1. and not unit_state(checkpoint, B).introduced
    assert skill_state(checkpoint, 'noun_gender').failure_mass == 1.


@pytest.mark.parametrize('anchor', ['wrong', 'unresolved', 'dont_know'])
def test_a_dependent_slot_after_an_anchor_that_is_not_right_is_neutral(anchor):
    first = sub_slot(A, 'a', SUBS)
    task = task_of(first, slot_of(B, 'b', typing=True, depends_on='a'))
    given = {'wrong': {'s1': 'wrong', 's2': 'right'}, 'unresolved': {'s1': 'right', 's2': 'unresolved'}, 'dont_know': None}[anchor]
    atoms = credit_task('answer', task, [given, answer_atoms(B, 'right')], dont_know=anchor == 'dont_know')
    reducer, checkpoint, envelope, projected = run(task, atoms, {'a': 'multiple_choice', 'b': 'type_form'})
    assert not [p for p in projected if p.target.startswith(unit_of(B).lemma_id) or p.target == 'noun_gender']
    assert unit_state(checkpoint, B).weighted_successes == unit_state(checkpoint, B).weighted_failures == 0.
    assert checkpoint.answers['answer'].unit_ids == sorted([unit_of(A).unit_id, unit_of(B).unit_id])
    done, _ = acknowledge(reducer, task, checkpoint)
    assert unit_state(done, B).introduced and unit_state(done, A).introduced
    assert done.model.pending_feedback_answer_ids == []


def test_an_independent_attached_slot_is_credited_after_a_wrong_or_neutral_anchor():
    task = task_of(sub_slot(A, 'a', SUBS), slot_of(B, 'b', typing=True))
    for given, lemma_row in [({'s1': 'wrong', 's2': 'right'}, [(unit_of(A).lemma_id, 'failure', 1.)]),
                             ({'s1': 'right', 's2': 'unresolved'}, [])]:
        atoms = credit_task('answer', task, [given, answer_atoms(B, 'right')])
        _, checkpoint, envelope, projected = run(task, atoms, {'a': 'multiple_choice', 'b': 'type_form'})
        assert unit_state(checkpoint, B).weighted_successes == 1.
        assert of(projected, 'lemma') == lemma_row
        assert ('skill', 'noun_gender', 'success', 1.) in table(projected)
        assert envelope.event.exposure_unit_ids == [unit_of(B).unit_id]


@pytest.mark.parametrize('results,unit,skill,morph', [
    (('right', 'right'), ('success', 1 - 1 / 6), ('success', 1 - 1 / 6), {'person:3': ('success', HALF), 'number:Sing': ('success', THIRD)}),
    (('right', 'wrong'), ('failure', 1.), ('failure', 1.), {'person:3': ('success', HALF), 'number:Sing': ('failure', 1.)}),
    (('wrong', 'wrong'), ('failure', 1.), ('failure', 1.), {'person:3': ('failure', 1.), 'number:Sing': ('failure', 1.)}),
    (('right', 'unresolved'), None, None, {'person:3': ('success', HALF)}),
    (('wrong', 'unresolved'), ('failure', 1.), ('failure', 1.), {'person:3': ('failure', 1.)}),
    (('unresolved', 'unresolved'), None, None, {}),
])
def test_mixed_sub_choices_of_one_skill_fold_by_conjunction_with_per_feature_morph_credit(results, unit, skill, morph):
    task = task_of(sub_slot(A, 'a', SUBS), slot_of(B, 'b', typing=True))
    atoms = credit_task('answer', task, [dict(zip(('s1', 's2'), results)), answer_atoms(B, 'right')])
    _, checkpoint, _, projected = run(task, atoms, {'a': 'multiple_choice', 'b': 'type_form'})
    anchor = [p for p in projected if p.namespace == 'unit' and p.target == unit_of(A).unit_id]
    assert [(p.outcome, p.weight) for p in anchor] == ([unit] if unit else [])
    assert [(p.outcome, p.weight) for p in projected if p.namespace == 'skill' and p.target == 'praesens_form'] == ([skill] if skill else [])
    assert {p.target: (p.outcome, p.weight) for p in projected if p.namespace == 'morph' and ':' in p.target
            and p.target.split(':')[0] in {'person', 'number'}} == morph
    state = skill_state(checkpoint, 'praesens_form')
    assert (state.success_mass, state.failure_mass) == ((skill[1], 0.) if skill and skill[0] == 'success' else (0., 1.) if skill else (0., 0.))


def two_skill_key():
    """The key of A with a second tested skill on the same lemma, so that sub-choices can name two skills."""
    other = pick('partizip_ii').item.answer_key.tested_constraints[0]
    extra = Constraint.model_validate({**other.model_dump(), 'constraint_id': 'extra-participle', 'target_lemma_id': unit_of(A).lemma_id})
    return AnswerKey.model_validate({**A.item.answer_key.model_dump(),
                                     'tested_constraints': [*A.item.answer_key.tested_constraints, extra]})


@pytest.mark.parametrize('results,skills', [
    (('right', 'right'), {'praesens_form': ('success', HALF), 'partizip_ii': ('success', THIRD)}),
    (('right', 'wrong'), {'praesens_form': ('success', HALF), 'partizip_ii': ('failure', 1.)}),
    (('wrong', 'unresolved'), {'praesens_form': ('failure', 1.)}),
])
def test_sub_choices_of_two_skills_fold_each_skill_on_its_own(results, skills):
    key = two_skill_key()
    slot = Slot(slot_id='a', kind='praesens_form', mode='multiple_choice', unit=unit_of(A), choices=[], key=key,
                sub_choices=[SubChoice(sub_id='s1', options=2, skill='praesens_form', feature='person'),
                             SubChoice(sub_id='s2', options=3, skill='partizip_ii', feature='verb_form')])
    task = task_of(slot, slot_of(B, 'b', typing=True))
    atoms = credit_task('answer', task, [dict(zip(('s1', 's2'), results)), answer_atoms(B, 'right')])
    _, _, _, projected = run(task, atoms, {'a': 'multiple_choice', 'b': 'type_form'})
    assert {p.target: (p.outcome, p.weight) for p in projected if p.namespace == 'skill' and p.target != 'noun_gender'} == skills


def related():
    """Two grammar entries with the same lemma and different units."""
    by_lemma = {}
    for entry in entries('work-bank', 'dtz-bank'):
        by_lemma.setdefault(unit_of(entry).lemma_id, []).append(entry)
    return next((x, y) for group in by_lemma.values() for x in group for y in group if unit_of(x) != unit_of(y))


def test_lemma_history_comes_from_the_anchor_only_with_the_same_lemma_or_different_ones():
    first, second = related()
    assert unit_of(first).lemma_id == unit_of(second).lemma_id
    for entries_, lemma in [((first, second), unit_of(first).lemma_id), ((A, B), unit_of(A).lemma_id)]:
        task = stack_of(*entries_)
        atoms = credit_task('answer', task, [answer_atoms(entries_[0], 'right'), answer_atoms(entries_[1], 'wrong')])
        _, checkpoint, _, projected = run(task, atoms)
        assert of(projected, 'lemma') == [(lemma, 'success', 1.)]
        assert history(checkpoint)[('lemma', lemma)] == (1., 0.)
        assert len([key for key in history(checkpoint) if key[0] == 'lemma']) == 1
    # A wrong anchor puts the failure on the anchor's lemma, whatever the attached slot does.
    task = stack_of(A, B)
    atoms = credit_task('answer', task, [answer_atoms(A, 'wrong'), answer_atoms(B, 'right')])
    _, checkpoint, _, _ = run(task, atoms)
    assert {key: value for key, value in history(checkpoint).items() if key[0] == 'lemma'} == {('lemma', unit_of(A).lemma_id): (0., 1.)}


def test_a_morph_tag_seen_by_both_slots_keeps_the_anchors_observation():
    twin = pick('praesens_form', other_than=(unit_of(A).unit_id,), morph=unit_of(A).form)
    assert unit_of(twin).lemma_id != unit_of(A).lemma_id
    task = stack_of(A, twin)
    atoms = credit_task('answer', task, [answer_atoms(A, 'right'), answer_atoms(twin, 'wrong')])
    _, checkpoint, _, projected = run(task, atoms)
    assert of(projected, 'morph') == [('number:Sing', 'success', 1.), ('person:3', 'success', 1.), ('tense:Pres', 'success', 1.),
                                      ('verb_form:Fin', 'success', 1.)]
    assert history(checkpoint)[('morph', 'person:3')] == (1., 0.)
    # With the roles swapped the anchor's failure is the one kept.
    reverse = stack_of(twin, A)
    atoms = credit_task('answer', reverse, [answer_atoms(twin, 'right'), answer_atoms(A, 'wrong')])
    assert of(run(reverse, atoms)[3], 'morph') == of(projected, 'morph')
    atoms = credit_task('answer', reverse, [answer_atoms(twin, 'wrong'), answer_atoms(A, 'right')])
    # A tag the anchor does not project (no feature blamed) stays with the attached slot.
    assert of(run(reverse, atoms)[3], 'morph') == of(projected, 'morph')


def test_a_skill_tested_by_both_slots_is_updated_by_each_of_them():
    twin = pick('praesens_form', other_than=(unit_of(A).unit_id,))
    task = stack_of(A, twin)
    atoms = credit_task('answer', task, [answer_atoms(A, 'right'), answer_atoms(twin, 'right')])
    _, checkpoint, _, projected = run(task, atoms)
    assert len([p for p in projected if p.namespace == 'skill']) == 2
    assert skill_state(checkpoint, 'praesens_form').success_mass == 2.
    atoms = credit_task('answer', task, [answer_atoms(A, 'right'), answer_atoms(twin, 'wrong')])
    _, checkpoint, _, projected = run(task, atoms)
    assert sorted(p.outcome for p in projected if p.namespace == 'skill') == ['success']
    assert (skill_state(checkpoint, 'praesens_form').success_mass, skill_state(checkpoint, 'praesens_form').failure_mass) == (1., 0.)


def test_dont_know_blames_only_units_and_the_anchors_lemma():
    task = stack_of(A, B)
    atoms = credit_task('answer', task, [None, None], dont_know=True)
    reducer, checkpoint, envelope, projected = run(task, atoms)
    assert sorted((p.namespace, p.outcome, p.weight) for p in projected) == [
        ('lemma', 'failure', 1.), ('unit', 'failure', 1.), ('unit', 'failure', 1.)]
    assert envelope.event.exposure_unit_ids == [] and checkpoint.model.pending_feedback_answer_ids == ['answer']
    assert all(s.failure_mass == 0 for s in checkpoint.model.skills)
    done, _ = acknowledge(reducer, task, checkpoint)
    assert unit_state(done, A).introduced and unit_state(done, B).introduced


def test_an_invalid_item_has_no_atoms_no_exposure_and_no_feedback_duty():
    task = stack_of(A, B)
    atoms = credit_task('answer', task, [[], answer_atoms(B, 'right')])
    reducer, checkpoint, envelope, projected = run(task, atoms)
    assert atoms == [] and projected == [] and checkpoint.answers['answer'].unit_ids == []
    assert checkpoint.model.pending_feedback_answer_ids == [] and not unit_state(checkpoint, A).introduced
    done, _ = acknowledge(reducer, task, checkpoint)
    assert not unit_state(done, A).introduced and not unit_state(done, B).introduced


def test_the_presented_mode_decides_the_weight_of_one_frozen_choice_slot():
    task = task_of(slot_of(A, 'a', typing=True), slot_of(B, 'b'))
    assert task.slots[1].mode == 'multiple_choice'
    typing = credit_task('typed', task, [answer_atoms(A, 'right'), answer_atoms(B, 'right')])
    choice = credit_task('chosen', task, [answer_atoms(A, 'right', 'chosen'), answer_atoms(B, 'choice_right', 'chosen')])
    reducer = reducer_for([task])
    first, _ = score(reducer, task, typing, TYPED, 'typed')
    second, _ = score(reducer, task, choice, {'a': 'type_form', 'b': 'multiple_choice'}, 'chosen')
    assert unit_state(first, B).weighted_successes == 1. and unit_state(second, B).weighted_successes == THIRD
    for atoms, modes in [(typing, {'a': 'type_form', 'b': 'multiple_choice'}), (choice, TYPED)]:
        with pytest.raises(ValueError, match='format policy'):
            score(reducer, task, atoms, modes, 'wrong-weight')
    with pytest.raises(ValueError, match='cannot be presented as a choice'):
        score(reducer, task, typing, {'a': 'multiple_choice', 'b': 'type_form'}, 'not-frozen-as-choice')


def test_a_sub_choice_slot_is_presented_as_a_choice_and_weighs_by_the_product_of_its_options():
    task = task_of(sub_slot(A, 'a', SUBS), slot_of(B, 'b', typing=True))
    atoms = credit_task('answer', task, [{'s1': 'right', 's2': 'right'}, answer_atoms(B, 'right')])
    with pytest.raises(ValueError, match='presented as a choice'):
        score(reducer_for([task]), task, atoms, TYPED)
    checkpoint, _ = score(reducer_for([task]), task, atoms, {'a': 'multiple_choice', 'b': 'type_form'})
    assert unit_state(checkpoint, A).weighted_successes == 1 - 1 / 6


def mutate(atoms, match, **changes):
    return [EvidenceAtom(**{**a.model_dump(), **changes}) if match(a) else a for a in atoms]


def of_unit(entry):
    return lambda a: a.unit_id == unit_of(entry).unit_id


def of_unit_atom(entry):
    return lambda a: a.unit_id == unit_of(entry).unit_id and a.skill is None


def rejected(task, atoms, message, modes=None, **changes):
    reducer = reducer_for([task])
    checkpoint = initial(reducer.predictor)
    modes = modes or {s.slot_id: 'type_form' for s in task.slots}
    wins = [a.unit_id for a in atoms if a.skill is None and a.outcome == 'success']
    envelope = make_event(checkpoint, task, 'answer_scored', 'answer', atoms=atoms, exposures=wins, modes=modes, **changes)
    with pytest.raises(ValueError, match=message):
        reducer.advance(checkpoint, envelope)


def test_events_that_break_the_rule_are_rejected():
    plain = stack_of(A, B)
    dependent = stack_of(A, B, depends=True)
    sub = task_of(sub_slot(A, 'a', SUBS), slot_of(B, 'b', typing=True))
    sub_modes = {'a': 'multiple_choice', 'b': 'type_form'}
    both = credit_task('answer', plain, [answer_atoms(A, 'right'), answer_atoms(B, 'right')])
    sub_atoms = credit_task('answer', sub, [{'s1': 'right', 's2': 'wrong'}, answer_atoms(B, 'right')])
    rejected(plain, [a for a in both if a.skill or a.unit_id != unit_of(B).unit_id], 'One explicit response-unit atom')
    rejected(plain, [a for a in both if a.unit_id == unit_of(A).unit_id], 'One explicit response-unit atom')
    rejected(plain, [a for a in both if not of_unit_atom(B)(a)], 'One explicit response-unit atom')
    rejected(sub, mutate(sub_atoms, of_unit_atom(A), outcome='success', weight=1 - 1 / 6), 'differs from the sub-choice conjunction', sub_modes)
    rejected(sub, mutate(sub_atoms, of_unit_atom(A), outcome='neutral', weight=0.), 'differs from the sub-choice conjunction', sub_modes)
    rejected(sub, [a for a in sub_atoms if not (a.unit_id == unit_of(A).unit_id and a.assessed_feature_names == ['number'])],
             'One atom per sub-choice', sub_modes)
    rejected(sub, mutate(sub_atoms, lambda a: a.assessed_feature_names == ['person'], weight=.75), 'option count', sub_modes)
    rejected(plain, mutate(both, lambda a: a.assessed_feature_names == ['person'], outcome='failure', weight=1.), 'Conflicting outcome')
    neutral_unit = mutate(both, of_unit(A), outcome='neutral', weight=0.)
    rejected(plain, mutate(neutral_unit, lambda a: a.assessed_feature_names == ['person'], outcome='failure', weight=1.), 'conflicts with response-unit')
    wrong_anchor = credit_task('answer', plain, [answer_atoms(A, 'wrong'), answer_atoms(B, 'right')])
    rejected(dependent, wrong_anchor, 'carries no evidence')
    rejected(plain, mutate(wrong_anchor, of_unit_atom(A), weight=.5), 'Failure credit must be one')
    rejected(plain, both, 'Exposure outside', exposure_unit_ids=[unit_of(A).unit_id, 'de:VERB:other|form.v1'])
    stranger = answer_atoms(pick('prep_case', mc=True), 'right')
    rejected(plain, [*both, *stranger], 'unassessed unit', exposure_unit_ids=[unit_of(A).unit_id, unit_of(B).unit_id])
    rejected(plain, both, 'Unknown reducer policy version', model_policy_version='learning_state_v1')
    rejected(plain, both, 'Unknown reducer policy version', credit_policy='credit_policy_v1', presented_modes=None)
    rejected(plain, both, 'Presented modes differ', modes={'a': 'type_form', 'x': 'type_form'})
    # The presented modes are checked even when an invalid item leaves the answer without atoms.
    rejected(sub, [], 'presented as a choice')
    rejected(plain, [], 'cannot be presented as a choice', {'a': 'multiple_choice', 'b': 'type_form'})
    rejected(plain, both, 'Unknown frozen task', item_revision=2)


def test_dont_know_atoms_must_stay_on_units():
    sub = task_of(sub_slot(A, 'a', SUBS), slot_of(B, 'b', typing=True))
    plain = stack_of(A, B)
    know = credit_task('answer', plain, [None, None], dont_know=True)
    feature = [a for a in credit_task('answer', plain, [answer_atoms(A, 'right'), answer_atoms(B, 'right')]) if a.skill][0]
    blame = EvidenceAtom(**{**feature.model_dump(), 'outcome': 'failure', 'weight': 1.})
    rejected(plain, [*know, blame], 'Do-not-know cannot blame')
    rejected(plain, mutate(know, of_unit_atom(A), weight=.5), 'weight one')
    sub_know = credit_task('answer', sub, [None, None], dont_know=True)
    sub_feature = credit_task('answer', sub, [{'s1': 'right', 's2': 'right'}, answer_atoms(B, 'right')])
    mixed = [a for a in sub_feature if of_unit(A)(a) and a.skill]
    rejected(sub, [*sub_know, *mixed], 'Do-not-know cannot blame', {'a': 'multiple_choice', 'b': 'type_form'})
    # A don't know covers the whole answer, never one slot of it.
    for given in [(answer_atoms(A, 'dont_know'), answer_atoms(B, 'right')), (answer_atoms(A, 'right'), answer_atoms(B, 'dont_know'))]:
        rejected(plain, credit_task('answer', plain, list(given)), 'covers every slot')
    # Neutral skill atoms may come with a don't know, in a sub-choice slot as well.
    ids = sorted(c.constraint_id for c in A.item.answer_key.tested_constraints if c.skill == 'praesens_form')
    incompatible = EvidenceAtom(atom_id='incompatible', unit_id=unit_of(A).unit_id, skill='praesens_form', outcome='neutral',
                                weight=0., constraint_ids=ids, reason_code='skill_incompatibility', assessment_id=ids[0],
                                assessed_atom_name='skill_incompatibility')
    projected = run(sub, [*sub_know, incompatible], {'a': 'multiple_choice', 'b': 'type_form'})[3]
    assert sorted((p.namespace, p.outcome) for p in projected) == [('lemma', 'failure'), ('unit', 'failure'), ('unit', 'failure')]


def test_an_event_of_the_other_version_cannot_acknowledge_a_scored_answer():
    key = A.item.answer_key
    first = task_of(slot_of(A, 'gap', typing=True), task_id=key.exercise_id)
    reducer = reducer_for([first], [key])
    checkpoint, _ = score(reducer, first, answer_atoms(A, 'right'), {'gap': 'type_form'})
    envelope = make_event(checkpoint, key, 'feedback_received', 'answer', exposures=checkpoint.answers['answer'].unit_ids, v2=False)
    with pytest.raises(ValueError, match='another policy'):
        reducer.advance(checkpoint, envelope)
    assert isinstance(envelope, EffectiveEvent)


def test_a_reducer_refuses_duplicate_task_revisions_and_units_outside_its_catalog():
    task = stack_of(A, B)
    foreign = reducer_for([stack_of(A, pick('prep_case', mc=True))]).predictor
    with pytest.raises(ValueError, match='model catalog'):
        Reducer(foreign, [], [task])
    with pytest.raises(ValueError, match='Duplicate task revisions'):
        reducer_for([task, task])


def journal():
    """A v1 answer, two v2 answers and the feedback of each, in one chain; returns the envelopes in order."""
    entry = pick('perfekt_aux')
    key = entry.item.answer_key
    task = stack_of(A, B)
    reducer = reducer_for([task], [key])
    checkpoint = initial(reducer.predictor)
    log = []

    def push(envelope):
        nonlocal checkpoint
        checkpoint = reducer.advance(checkpoint, envelope)
        log.append(envelope)

    unit = unit_of(entry).unit_id
    push(make_event(checkpoint, key, 'answer_scored', 'one', atoms=answer_atoms(entry, 'right', 'one'), exposures=[unit], v2=False, at=1000))
    push(make_event(checkpoint, key, 'feedback_received', 'one', exposures=[unit], v2=False, at=1500))
    for name, hows, at in [('two', ('right', 'wrong'), 2000), ('three', ('wrong', 'right'), 3000)]:
        atoms = credit_task(name, task, [answer_atoms(A, hows[0], name), answer_atoms(B, hows[1], name)])
        wins = [a.unit_id for a in atoms if a.skill is None and a.outcome == 'success']
        push(make_event(checkpoint, task, 'answer_scored', name, atoms=atoms, exposures=wins, modes=TYPED, at=at))
        push(make_event(checkpoint, task, 'feedback_received', name, exposures=checkpoint.answers[name].unit_ids, at=at + 500))
    return reducer, task, key, log, checkpoint


def test_a_journal_mixing_versions_replays_each_event_by_its_own_rule():
    reducer, _, _, log, checkpoint = journal()
    assert {e.event.credit_policy for e in log} == {'credit_policy_v1', 'credit_policy_v2'}
    assert [e.event.sequence for e in log] == list(range(1, 7))
    assert reducer.replay(log) == checkpoint
    assert EffectiveEvent.model_validate_json(log[2].model_dump_json()) == log[2]


def test_the_events_of_a_voided_answer_are_dispatched_by_their_own_policy_and_leave_no_learning_effect():
    reducer, task, key, log, checkpoint = journal()
    target = next(e for e in log if e.event.answer_id == 'three' and e.event.kind == 'answer_scored')
    sealed = reducer.replay(log)
    void = make_event(sealed, task, 'evidence_voided', 'three', supersedes_event_id=target.event.event_id, at=5000)
    voided = reducer.replay([*log, void])
    kept = reducer.replay([e for e in log if e.event.answer_id != 'three'])
    assert (voided.model.units, voided.model.skills, voided.model.aggregate_history) == (
        kept.model.units, kept.model.skills, kept.model.aggregate_history)
    assert voided.voided_event_ids == [target.event.event_id] and voided.model.last_event_sequence == 7
    wrong_version = make_event(sealed, task, 'evidence_voided', 'three', supersedes_event_id=target.event.event_id, at=5000,
                               model_policy_version='learning_state_v1', credit_policy='credit_policy_v1')
    with pytest.raises(ValueError, match='another policy than the scored answer'):
        reducer.replay([*log, wrong_version])
    # A voided v1 answer is skipped by its own rule as well.
    first = next(e for e in log if e.event.answer_id == 'one' and e.event.kind == 'answer_scored')
    void_one = make_event(sealed, key, 'evidence_voided', 'one', supersedes_event_id=first.event.event_id, at=5000, v2=False)
    assert reducer.replay([*log, void_one]).model.last_event_sequence == 7
