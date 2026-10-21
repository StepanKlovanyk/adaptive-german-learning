import pytest

from delearn.acceptance import accept_answer
from delearn.diagnosis import diagnose
from delearn.domain.evidence import credit
from delearn.domain.normalization import NormalizationPolicy
from tests.acceptance_cases import acceptance_task, learner_answer
from tests.unit.test_diagnosis_contracts import reseal


@pytest.mark.parametrize('lemma,spelling,raw,pos,expected,reason', [
    ('gehen', 'geht', 'geht', 'VERB', 'accepted', 'diagnosis_correct'),
    ('gehen', 'geht', 'gehst', 'VERB', 'not_accepted', 'answer_mismatch'),
    ('kommen', 'kommt', 'kommst', 'VERB', 'not_accepted', 'answer_mismatch'),
    ('lesen', 'liest', 'las', 'VERB', 'not_accepted', 'answer_mismatch'),
    ('bleiben', 'geblieben', 'gegangen', 'VERB', 'not_accepted', 'answer_mismatch'),
    ('laufen', 'läuft', 'laeuft', 'VERB', 'accepted_with_note', 'umlaut_transliteration'),
    ('Artikel', 'die', 'DIE', 'DET', 'accepted_with_note', 'letter_case'),
    ('Mann', 'Mann', 'mann', 'NOUN', 'not_accepted', 'noun_case'),
    ('dass', 'dass', 'daß', 'DET', 'not_accepted', 'answer_mismatch'),
    ('daß', 'daß', 'dass', 'DET', 'accepted_with_note', 'umlaut_transliteration'),
])
def test_acceptance_examples_preserve_feature_diagnosis(lemma, spelling, raw, pos, expected, reason):
    key, lexicon, exercise = acceptance_task(lemma, spelling, raw if reason == 'answer_mismatch' and pos == 'VERB' else None, pos=pos)
    answer = learner_answer(exercise, raw)
    diagnosis = diagnose(key, answer, lexicon, exercise=exercise)
    original = diagnosis.model_dump(mode='json')
    acceptance = accept_answer(key, answer, diagnosis, lexicon)
    assert acceptance.outcome == expected and acceptance.reason_code == reason
    assert diagnosis.model_dump(mode='json') == original
    if expected != 'accepted':
        assert diagnosis.outcome == 'unknown' and not diagnosis.skill_scoreable
    atoms = credit(answer.model_copy(update={'acceptance': acceptance}), diagnosis, key, exercise)
    assert atoms[0].outcome == ('failure' if expected == 'not_accepted' else 'success')
    if expected == 'not_accepted':
        assert all(a.outcome == 'neutral' for a in atoms[1:])
    else:
        assert all(a.outcome == 'success' for a in atoms)
    if reason in {'umlaut_transliteration', 'letter_case', 'noun_case'}:
        assert acceptance.proper_spelling == spelling


@pytest.mark.parametrize('spelling,raw', [('Ähre', 'Aehre'), ('Öl', 'Oel'), ('Übung', 'Uebung'),
                                        ('schön', 'schoen'), ('für', 'fuer'), ('heißt', 'heisst')])
def test_each_transliteration_is_key_to_input_only(spelling, raw):
    key, lexicon, exercise = acceptance_task('word', spelling)
    answer = learner_answer(exercise, raw)
    result = accept_answer(key, answer, diagnose(key, answer, lexicon, exercise=exercise), lexicon)
    assert result.reason_code == 'umlaut_transliteration'


def test_certified_violation_keeps_both_failure_channels():
    key, lexicon, exercise = acceptance_task('gehen', 'geht', 'gehst', complete=True)
    answer = learner_answer(exercise, 'gehst')
    diagnosis = diagnose(key, answer, lexicon, exercise=exercise)
    assert diagnosis.outcome == 'incorrect' and diagnosis.certain_skills == ['praesens_form']
    accepted = answer.model_copy(update={'acceptance': accept_answer(key, answer, diagnosis, lexicon)})
    assert credit(accepted, diagnosis, key, exercise) == credit(answer, diagnosis, key, exercise)
    atoms = credit(accepted, diagnosis, key, exercise)
    assert atoms[0].outcome == 'failure'
    assert any(a.skill == 'praesens_form' and a.outcome == 'failure' for a in atoms)


@pytest.mark.parametrize('kind,raw', [('dont_know', None), ('text', ''), ('text', '   ')])
def test_empty_and_dont_know_keep_original_credit(kind, raw):
    key, lexicon, exercise = acceptance_task('gehen', 'geht')
    answer = learner_answer(exercise, raw, kind=kind)
    diagnosis = diagnose(key, answer, lexicon, exercise=exercise)
    assert accept_answer(key, answer, diagnosis, lexicon) is None
    atoms = credit(answer, diagnosis, key, exercise)
    assert atoms[0].outcome == ('failure' if kind == 'dont_know' else 'neutral')
    assert all(a.outcome == 'neutral' for a in atoms[1:])


@pytest.mark.parametrize('raw,reason', [('läuft', 'diagnosis_correct'), ('laeuft', 'umlaut_transliteration')])
def test_positively_licensed_variant_stays_accepted(raw, reason):
    key, lexicon, exercise = acceptance_task('laufen', 'laufet', variants=('läuft',))
    answer = learner_answer(exercise, raw)
    diagnosis = diagnose(key, answer, lexicon, exercise=exercise)
    result = accept_answer(key, answer, diagnosis, lexicon)
    assert result.reason_code == reason
    assert result.outcome != 'not_accepted'


def test_existing_normalization_and_explicit_alias_are_respected():
    key, lexicon, exercise = acceptance_task('gehen', 'geht')
    policy = NormalizationPolicy(policy_id='explicit-case', surface_aliases={'Geht': 'geht'})
    key = reseal(key, normalization_policy=policy.model_dump(), normalization_policy_id=policy.policy_id,
                 normalization_policy_sha256=policy.sha256)
    answer = learner_answer(exercise, ' Geht ')
    diagnosis = diagnose(key, answer, lexicon, exercise=exercise)
    assert accept_answer(key, answer, diagnosis, lexicon).reason_code == 'diagnosis_correct'


def test_case_conflicting_reading_is_not_a_harmless_case_variant():
    key, lexicon, exercise = acceptance_task('word', 'sie', 'Sie', pos='DET')
    answer = learner_answer(exercise, 'SIE')
    diagnosis = diagnose(key, answer, lexicon, exercise=exercise)
    assert accept_answer(key, answer, diagnosis, lexicon).outcome == 'not_accepted'


def test_article_case_variant_is_harmless_when_lexical_host_is_a_noun():
    from tests.diagnosis_cases import article_tasks

    key, lexicon, _, _ = next(t for t in article_tasks('noun_gender') if t[2] == 'die')
    assert key.target_units[0].form.pos == 'NOUN'
    _, _, exercise = acceptance_task('article', 'die', pos='DET')
    exercise = exercise.model_copy(update={'exercise_id': key.exercise_id,
        'target_lemma': key.target_units[0].lemma, 'sentence_with_marker': key.masked_sentence(),
        'instruction_code': 'fill_gender'})
    answer = learner_answer(exercise, 'DIE')
    diagnosis = diagnose(key, answer, lexicon, exercise=exercise)
    assert diagnosis.outcome == 'unknown'
    assert accept_answer(key, answer, diagnosis, lexicon).reason_code == 'letter_case'


def test_invalid_item_cannot_receive_answer_acceptance_or_credit():
    key, lexicon, exercise = acceptance_task('gehen', 'geht')
    answer = learner_answer(exercise, 'gehst').model_copy(update={'exercise_revision': 2})
    diagnosis = diagnose(key, answer, lexicon, exercise=exercise)
    assert diagnosis.outcome == 'invalid_item'
    assert accept_answer(key, answer, diagnosis, lexicon) is None
    assert credit(answer, diagnosis, key, exercise) == []


def test_other_non_noun_form_accepts_case_without_conflicting_resource_evidence():
    key, lexicon, exercise = acceptance_task('es', 'es', pos='OTHER')
    answer = learner_answer(exercise, 'ES')
    diagnosis = diagnose(key, answer, lexicon, exercise=exercise)
    assert accept_answer(key, answer, diagnosis, lexicon).reason_code == 'letter_case'


def test_case_variant_of_dictionary_variant_uses_the_existing_space_policy():
    from tests.diagnosis_cases import resource
    from tests.unit.test_diagnosis_ambiguity import custom_same_skill

    key, lexicon = custom_same_skill([{'person': 3, 'number': 'Sing', 'tense': 'Pres'}])
    c = key.tested_constraints[0]
    cells = [cell.model_copy(update={'surface': 'test  form'}) if cell.surface == 'testform' else cell
             for cell in lexicon.cells(c.lookup_lemma_ids)]
    lexicon = resource(cells, c)
    policy = NormalizationPolicy(policy_id='licensed-spaces', collapse_internal_space=True)
    key = reseal(key, dictionary_manifest_sha256=lexicon.manifest_sha256,
                 normalization_policy=policy.model_dump(), normalization_policy_id=policy.policy_id,
                 normalization_policy_sha256=policy.sha256)
    _, _, exercise = acceptance_task('word', 'word')
    exercise = exercise.model_copy(update={'exercise_id': key.exercise_id,
        'target_lemma': key.target_units[0].lemma, 'sentence_with_marker': key.masked_sentence()})
    answer = learner_answer(exercise, ' TEST FORM ')
    diagnosis = diagnose(key, answer, lexicon, exercise=exercise)
    acceptance = accept_answer(key, answer, diagnosis, lexicon)
    assert acceptance.reason_code == 'letter_case' and acceptance.proper_spelling == 'test form'
