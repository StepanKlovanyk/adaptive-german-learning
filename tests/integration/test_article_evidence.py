"""Real diagnosis, feature credit and learning updates agree on observability."""
import pytest

from delearn.diagnosis.articles import MIT_SOURCE, article_cells
from delearn.diagnosis.engine import diagnose
from delearn.domain.contracts import Constraint, Morph
from delearn.domain.evidence import credit
from delearn.learning.forecast import Candidate, binary_events, sealed_event
from delearn.learning.predictor import FrozenHLR, UnitEncoding
from delearn.learning.state import Reducer, initial, projections
from delearn.repro import digest
from tests.diagnosis_cases import all_tasks, task
from tests.unit.test_diagnosis_contracts import answer_for, public

pytestmark = pytest.mark.integration
TASKS = all_tasks()


def learning_context(key):
    unit = key.target_units[0]
    predictor = FrozenHLR(('bias', 'unit_success', 'unit_failure'), (0., .5, -.25),
                          [UnitEncoding(unit=unit)], model_sha256=digest('article-update-control'))
    reducer = Reducer(predictor, [key])
    candidate = Candidate(item_id=key.exercise_id, revision=key.revision, unit_id=unit.unit_id,
                          target_skill=key.tested_constraints[0].skill, format='type_form', choice_count=0)
    return reducer, initial(predictor), candidate


@pytest.mark.parametrize('skill,case,gender,observable', [
    ('prep_case', 'Acc', 'Fem', False), ('prep_case', 'Dat', 'Fem', False),
    ('prep_case', 'Gen', 'Fem', False), ('prep_case', 'Acc', 'Masc', True),
    ('prep_case', 'Dat', 'Masc', True), ('prep_case', 'Gen', 'Masc', True),
    ('noun_gender', 'Dat', 'Masc', False), ('noun_gender', 'Gen', 'Neut', False),
    ('noun_gender', 'Nom', 'Fem', True),
])
@pytest.mark.parametrize('correct', [True, False])
def test_credit_and_state_keep_unit_outcome_without_unobservable_skill_mass(skill, case, gender, observable, correct):
    key, lexicon, good, bad = next(row for row in TASKS[skill]
        if row[0].tested_constraints[0].expected_morph.case == case
        and row[0].tested_constraints[0].expected_morph.gender == gender)
    answer = answer_for(key, good if correct else bad)
    diagnosis = diagnose(key, answer, lexicon)
    assert diagnosis.outcome == ('correct' if correct else 'incorrect')
    atoms = credit(answer, diagnosis, key, public(key))
    assert bool([a for a in atoms if a.skill and a.outcome != 'neutral']) is observable
    reducer, before, candidate = learning_context(key)
    event = sealed_event(before, answer_id=answer.answer_id, item=candidate, at_ms=100,
                         kind='answer_scored', atoms=atoms, exposures=[candidate.unit_id] if correct else [])
    after = reducer.advance(before, event)
    state = next(s for s in after.model.skills if s.skill == skill)
    assert state.success_mass == float(observable and correct)
    assert state.failure_mass == float(observable and not correct)
    assert after.model.units[0].weighted_successes == float(correct)
    assert after.model.units[0].weighted_failures == float(not correct)
    if not observable:
        assert after.model.skills == before.model.skills
        assert all(h.namespace != 'morph' for h in after.model.aggregate_history)
        assert not any(p.namespace in {'skill', 'morph'} for p in projections(event.event, key))
    assert reducer.replay([event]).model == after.model


def test_wrong_answer_keeps_only_the_observable_feature():
    original, _, *_ = next(row for row in TASKS['noun_gender']
        if row[0].tested_constraints[0].expected_morph == Morph(pos='DET', case='Nom', gender='Fem', number='Sing'))
    c = Constraint.model_validate({**original.tested_constraints[0].model_dump(),
        'assessed_feature_names': ['case', 'gender'], 'hard_context_morph': Morph(pos='DET', number='Sing')})
    key, lexicon = task(article_cells(), c.expected_cells, c)
    answer = answer_for(key, 'den')  # Acc/Masc contradicts both expected features.
    diagnosis = diagnose(key, answer, lexicon)
    assert diagnosis.certain_features == ['case', 'gender']
    atoms = credit(answer, diagnosis, key, public(key))
    assert [(a.assessed_feature_names, a.outcome) for a in atoms if a.skill] == [(['gender'], 'failure')]


def test_skill_only_incompatibility_cannot_restore_unobservable_blame():
    original, _, *_ = next(row for row in TASKS['noun_gender']
        if row[0].tested_constraints[0].expected_morph == Morph(pos='DET', case='Dat', gender='Masc', number='Sing'))
    c = Constraint.model_validate({**original.tested_constraints[0].model_dump(),
        'assessed_feature_names': ['case', 'gender'], 'hard_context_morph': Morph(pos='DET', number='Sing')})
    key, lexicon = task(article_cells(), c.expected_cells, c)
    answer = answer_for(key, 'der')
    diagnosis = diagnose(key, answer, lexicon)
    assert diagnosis.outcome == 'incorrect' and diagnosis.certain_skills == ['noun_gender']
    assert diagnosis.certain_features == []
    assert not any(a.skill and a.outcome == 'failure' for a in credit(answer, diagnosis, key, public(key)))


@pytest.mark.parametrize('gender,observable', [('Fem', False), ('Masc', True)])
def test_binary_forecast_uses_the_same_observable_feature_credit(gender, observable):
    key, lexicon, good, _ = next(row for row in TASKS['prep_case']
        if row[0].tested_constraints[0].expected_morph.case == 'Dat'
        and row[0].tested_constraints[0].expected_morph.gender == gender)
    reducer, before, candidate = learning_context(key)
    answer = answer_for(key, good)
    actual = credit(answer, diagnose(key, answer, lexicon), key, public(key))
    after, events = binary_events(reducer, before, candidate, True, 100, answer.answer_id)
    assert [(a.skill, a.assessed_feature_names, a.outcome, a.weight) for a in events[0].event.atoms] == [
        (a.skill, a.assessed_feature_names, a.outcome, a.weight) for a in actual]
    assert next(s for s in after.model.skills if s.skill == 'prep_case').success_mass == float(observable)


@pytest.mark.parametrize('case,competitors,observable', [
    ('Dat', ['Acc', 'Nom'], True), ('Dat', ['Gen'], False),
    ('Dat', ['Nom', 'Gen'], False), ('Nom', ['Acc'], False), ('Dat', None, True),
])
@pytest.mark.parametrize('correct', [True, False])
def test_declared_feminine_contrasts_control_credit_state_and_forecast(case, competitors, observable, correct):
    original, _, *_ = next(row for row in TASKS['prep_case']
        if row[0].tested_constraints[0].expected_morph == Morph(pos='DET', case='Dat', gender='Fem', number='Sing'))
    cells = article_cells()
    expected = next(cell for cell in cells if cell.morph == Morph(pos='DET', case=case, gender='Fem', number='Sing'))
    c = Constraint.model_validate({**original.tested_constraints[0].model_dump(),
        'expected_morph': expected.morph, 'expected_cells': [expected.cell_id],
        'evidence_sources': original.tested_constraints[0].evidence_sources + ([MIT_SOURCE] if case == 'Dat' else []),
        'contrasts': {} if competitors is None else {'case': competitors}})
    key, lexicon = task(cells, c.expected_cells, c)
    wrong = 'die' if case == 'Dat' else 'der'
    answer = answer_for(key, expected.surface if correct else wrong)
    diagnosis = diagnose(key, answer, lexicon)
    assert diagnosis.outcome == ('correct' if correct else 'incorrect')
    atoms = credit(answer, diagnosis, key, public(key))
    assert bool([a for a in atoms if a.skill and a.outcome != 'neutral']) is observable
    reducer, before, candidate = learning_context(key)
    event = sealed_event(before, answer_id=answer.answer_id, item=candidate, at_ms=100,
                         kind='answer_scored', atoms=atoms, exposures=[candidate.unit_id] if correct else [])
    after = reducer.advance(before, event)
    state = next(s for s in after.model.skills if s.skill == 'prep_case')
    assert state.success_mass == float(observable and correct)
    assert state.failure_mass == float(observable and not correct)
    if correct:
        forecast, events = binary_events(reducer, before, candidate, True, 100, answer.answer_id)
        assert [(a.skill, a.assessed_feature_names, a.outcome) for a in events[0].event.atoms] == [
            (a.skill, a.assessed_feature_names, a.outcome) for a in atoms]
        assert next(s for s in forecast.model.skills if s.skill == 'prep_case').success_mass == float(observable)


@pytest.mark.parametrize('skill,case,omitted', [
    ('prep_case', 'Dat', ['gender']), ('prep_case', 'Dat', ['gender', 'number']),
    ('noun_gender', 'Nom', ['case']), ('noun_gender', 'Nom', ['case', 'number']),
])
@pytest.mark.parametrize('correct', [True, False])
def test_fixed_context_completes_article_reading_for_credit_and_forecast(skill, case, omitted, correct):
    original, _, good, bad = next(row for row in TASKS[skill]
        if row[0].tested_constraints[0].expected_morph == Morph(pos='DET', case=case, gender='Fem', number='Sing'))
    c = original.tested_constraints[0]
    c = Constraint.model_validate({**c.model_dump(),
        'expected_morph': c.expected_morph.model_copy(update={f: None for f in omitted}),
        'contrasts': {'case': ['Acc']} if skill == 'prep_case' else {}})
    before_constraint = c.model_dump(mode='json')
    key, lexicon = task(article_cells(), c.expected_cells, c)
    answer = answer_for(key, good if correct else bad)
    diagnosis = diagnose(key, answer, lexicon)
    assert diagnosis.outcome == ('correct' if correct else 'incorrect')
    atoms = credit(answer, diagnosis, key, public(key))
    assert [(a.skill, a.outcome) for a in atoms if a.skill] == [(skill, 'success' if correct else 'failure')]
    reducer, before, candidate = learning_context(key)
    event = sealed_event(before, answer_id=answer.answer_id, item=candidate, at_ms=100,
                         kind='answer_scored', atoms=atoms, exposures=[candidate.unit_id] if correct else [])
    state = next(s for s in reducer.advance(before, event).model.skills if s.skill == skill)
    assert state.success_mass == float(correct) and state.failure_mass == float(not correct)
    forecast, _ = binary_events(reducer, before, candidate, True, 100, answer.answer_id)
    assert next(s for s in forecast.model.skills if s.skill == skill).success_mass == 1.0
    assert c.model_dump(mode='json') == before_constraint


@pytest.mark.parametrize('missing,message', [('gender', 'gender/number'), ('number', 'case and number')])
def test_unresolved_article_context_still_fails_fast(missing, message):
    original, _, good, _ = next(row for row in TASKS['prep_case']
        if row[0].tested_constraints[0].expected_morph == Morph(pos='DET', case='Dat', gender='Fem', number='Sing'))
    c = original.tested_constraints[0]
    c = Constraint.model_validate({**c.model_dump(), 'contrasts': {'case': ['Acc']},
        'expected_morph': c.expected_morph.model_copy(update={missing: None}),
        'hard_context_morph': c.hard_context_morph.model_copy(update={missing: None})})
    key, lexicon = task(article_cells(), c.expected_cells, c)
    answer = answer_for(key, good)
    diagnosis = diagnose(key, answer, lexicon)
    assert diagnosis.outcome == 'correct'
    with pytest.raises(ValueError, match=message):
        credit(answer, diagnosis, key, public(key))
