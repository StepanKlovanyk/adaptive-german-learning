"""Credit policy v2, clause by clause, on tasks built from real bank keys."""
import pytest

from delearn.domain.slot_credit import credit_task
from tests.slot_support import answer_atoms, pick, slot_of, stack_of, sub_slot, task_of, unit_atom, unit_of

A, B = pick('praesens_form'), pick('noun_gender', mc=True)
SUBS = [('s1', 2, 'praesens_form', 'person'), ('s2', 3, 'praesens_form', 'number')]


def shape(atoms):
    return [(a.unit_id.split('|')[1], a.skill, tuple(a.assessed_feature_names), a.outcome, a.weight) for a in atoms]


def unit_outcomes(atoms):
    return [(a.outcome, a.weight) for a in atoms if a.skill is None]


def test_a_plain_slot_keeps_the_atoms_of_its_kind_and_every_slot_has_one_unit_atom():
    task = stack_of(A, B)
    for first, second in [('right', 'right'), ('right', 'wrong'), ('wrong', 'right'), ('wrong', 'wrong')]:
        given = [answer_atoms(A, first), answer_atoms(B, second)]
        atoms = credit_task('answer', task, given)
        assert atoms == given[0] + given[1]
        assert len([a for a in atoms if a.skill is None]) == 2


def test_an_invalid_item_in_either_slot_leaves_the_whole_answer_without_atoms():
    task = stack_of(A, B)
    assert credit_task('answer', task, [[], answer_atoms(B, 'right')]) == []
    assert credit_task('answer', task, [answer_atoms(A, 'right'), []]) == []
    # A dependency or a don't know does not hide an invalid item.
    assert credit_task('answer', stack_of(A, B, depends=True), [answer_atoms(A, 'wrong'), []]) == []
    assert credit_task('answer', task, [[], None], dont_know=True) == []


def test_a_plain_choice_slot_credits_by_its_presented_choices():
    task = task_of(slot_of(A, 'a', typing=True), slot_of(B, 'b'))
    atoms = credit_task('answer', task, [answer_atoms(A, 'right'), answer_atoms(B, 'choice_right')])
    assert unit_outcomes(atoms) == [('success', 1.), ('success', 1 - 1 / 3)]


@pytest.mark.parametrize('results,unit,features', [
    (('right', 'right'), ('success', 1 - 1 / 6), [('success', 1 - 1 / 2), ('success', 1 - 1 / 3)]),
    (('right', 'wrong'), ('failure', 1.), [('success', 1 - 1 / 2), ('failure', 1.)]),
    (('wrong', 'right'), ('failure', 1.), [('failure', 1.), ('success', 1 - 1 / 3)]),
    (('wrong', 'wrong'), ('failure', 1.), [('failure', 1.), ('failure', 1.)]),
    (('right', 'unresolved'), ('neutral', 0.), [('success', 1 - 1 / 2), ('neutral', 0.)]),
    (('unresolved', 'unresolved'), ('neutral', 0.), [('neutral', 0.), ('neutral', 0.)]),
    (('wrong', 'unresolved'), ('failure', 1.), [('failure', 1.), ('neutral', 0.)]),
])
def test_a_sub_choice_slot_credits_each_sub_choice_and_their_conjunction(results, unit, features):
    task = task_of(sub_slot(A, 'a', SUBS), slot_of(B, 'b', typing=True))
    atoms = credit_task('answer', task, [{'s1': results[0], 's2': results[1]}, answer_atoms(B, 'right')])
    anchor = [a for a in atoms if a.unit_id == unit_of(A).unit_id]
    assert unit_outcomes(anchor) == [unit]
    assert [(a.outcome, a.weight) for a in anchor if a.skill] == features
    assert [a.assessed_feature_names for a in anchor if a.skill] == [['person'], ['number']]
    assert all(a.skill == 'praesens_form' and a.constraint_ids for a in anchor if a.skill)


def test_sub_choices_need_a_result_for_exactly_the_sub_choices():
    task = task_of(sub_slot(A, 'a', SUBS), slot_of(B, 'b', typing=True))
    for results in ({'s1': 'right'}, {'s1': 'right', 's2': 'right', 's3': 'right'}, {'s1': 'right', 'other': 'right'}):
        with pytest.raises(ValueError, match='One result per sub-choice'):
            credit_task('answer', task, [results, answer_atoms(B, 'right')])


@pytest.mark.parametrize('anchor', ['wrong', 'unresolved'])
def test_a_dependent_slot_after_an_anchor_that_is_not_right_is_neutral(anchor):
    task = task_of(sub_slot(A, 'a', SUBS), slot_of(B, 'b', typing=True, depends_on='a'))
    given = {'s1': 'wrong', 's2': 'right'} if anchor == 'wrong' else {'s1': 'right', 's2': 'unresolved'}
    for second in (answer_atoms(B, 'right'), None):
        atoms = credit_task('answer', task, [given, second])
        attached = [a for a in atoms if a.unit_id == unit_of(B).unit_id]
        assert [a.outcome for a in attached] == ['neutral'] * len(attached) and {a.weight for a in attached} == {0.}
        assert len([a for a in attached if a.skill is None]) == 1 and len(attached) == 2


def test_a_dependent_slot_after_a_right_anchor_is_credited_and_an_independent_one_always_is():
    dependent = task_of(sub_slot(A, 'a', SUBS), slot_of(B, 'b', typing=True, depends_on='a'))
    independent = task_of(sub_slot(A, 'a', SUBS), slot_of(B, 'b', typing=True))
    right = {'s1': 'right', 's2': 'right'}
    assert unit_outcomes(credit_task('answer', dependent, [right, answer_atoms(B, 'right')]))[1] == ('success', 1.)
    for anchor in ({'s1': 'wrong', 's2': 'right'}, {'s1': 'right', 's2': 'unresolved'}):
        atoms = credit_task('answer', independent, [anchor, answer_atoms(B, 'wrong')])
        assert unit_outcomes(atoms)[1] == ('failure', 1.)


def test_a_dependent_plain_slot_is_neutral_on_every_assessed_feature_of_its_key():
    task = stack_of(B, A, depends=True)
    atoms = credit_task('answer', task, [answer_atoms(B, 'wrong'), answer_atoms(A, 'right')])
    attached = shape(atoms[len(answer_atoms(B, 'wrong')):])
    assert [row[2] for row in attached] == [(), ('number',), ('person',), ('tense',), ('verb_form',)]
    assert {row[3:] for row in attached} == {('neutral', 0.)}


def test_dont_know_fails_every_slot_the_dependency_does_not_neutralize():
    independent = task_of(sub_slot(A, 'a', SUBS), slot_of(B, 'b', typing=True))
    atoms = credit_task('answer', independent, [None, None], dont_know=True)
    assert [(a.skill, a.outcome, a.weight) for a in atoms] == [(None, 'failure', 1.)] * 2
    assert {a.reason_code for a in atoms} == {'explicit_dont_know'}
    assert atoms[1] == unit_atom(answer_atoms(B, 'dont_know', 'answer'), unit_of(B).unit_id)
    dependent = task_of(slot_of(A, 'a', typing=True), slot_of(B, 'b', typing=True, depends_on='a'))
    atoms = credit_task('answer', dependent, [None, None], dont_know=True)
    assert unit_outcomes(atoms[:1]) == [('failure', 1.)] and {a.outcome for a in atoms[1:]} == {'neutral'}
    assert len(atoms) > 2


def test_the_inputs_must_match_the_slots():
    task = stack_of(A, B)
    with pytest.raises(ValueError, match='One input per slot'):
        credit_task('answer', task, [answer_atoms(A, 'right')])
    with pytest.raises(ValueError, match='one unit atom'):
        credit_task('answer', task, [answer_atoms(A, 'right'), answer_atoms(A, 'right')])
