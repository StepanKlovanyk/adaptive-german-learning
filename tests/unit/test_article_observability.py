"""Surface contrasts use the frozen article paradigm, not sentence guesses."""
import pytest

from delearn.diagnosis.articles import article_cells, contrast_observable, feature_observable
from delearn.domain.contracts import Morph


@pytest.mark.parametrize('case,competitor,gender,number,observable', [
    ('Nom', 'Acc', 'Fem', 'Sing', False),
    ('Nom', 'Acc', 'Neut', 'Sing', False),
    ('Nom', 'Acc', None, 'Plur', False),
    ('Acc', 'Nom', 'Fem', 'Sing', False),
    ('Acc', 'Nom', 'Neut', 'Sing', False),
    ('Acc', 'Nom', None, 'Plur', False),
    ('Dat', 'Gen', 'Fem', 'Sing', False),
    ('Gen', 'Dat', 'Fem', 'Sing', False),
    ('Nom', 'Acc', 'Masc', 'Sing', True),
    ('Acc', 'Nom', 'Masc', 'Sing', True),
    ('Dat', 'Gen', 'Masc', 'Sing', True),
    ('Gen', 'Dat', 'Masc', 'Sing', True),
])
def test_directed_case_contrasts(case, competitor, gender, number, observable):
    expected = Morph(pos='DET', case=case, gender=gender, number=number)
    contrast = expected.model_copy(update={'case': competitor})
    assert contrast_observable(expected, contrast, article_cells()) is observable


@pytest.mark.parametrize('case,competitor', [
    ('Nom', 'Dat'), ('Nom', 'Gen'), ('Acc', 'Dat'), ('Acc', 'Gen'),
    ('Dat', 'Nom'), ('Dat', 'Acc'), ('Gen', 'Nom'), ('Gen', 'Acc'),
])
def test_other_eight_case_directions_are_observable_for_every_gender_and_number(case, competitor):
    for gender, number in [('Masc', 'Sing'), ('Neut', 'Sing'), ('Fem', 'Sing'), (None, 'Plur')]:
        expected = Morph(pos='DET', case=case, gender=gender, number=number)
        assert contrast_observable(expected, expected.model_copy(update={'case': competitor}), article_cells())


@pytest.mark.parametrize('case,gender,competitor,observable', [
    ('Nom', 'Fem', 'Masc', True), ('Nom', 'Fem', 'Neut', True),
    ('Acc', 'Masc', 'Neut', True), ('Dat', 'Masc', 'Neut', False),
    ('Gen', 'Neut', 'Masc', False), ('Dat', 'Fem', 'Masc', True),
])
def test_gender_contrasts_hold_case_and_number_fixed(case, gender, competitor, observable):
    expected = Morph(pos='DET', case=case, gender=gender, number='Sing')
    assert contrast_observable(expected, expected.model_copy(update={'gender': competitor}), article_cells()) is observable


def test_categorical_credit_requires_every_competitor_to_be_observable():
    feminine_dative = Morph(pos='DET', case='Dat', gender='Fem', number='Sing')
    assert not feature_observable(feminine_dative, 'case')
    assert feature_observable(feminine_dative, 'gender')
    masculine_dative = feminine_dative.model_copy(update={'gender': 'Masc'})
    assert feature_observable(masculine_dative, 'case')
    assert not feature_observable(masculine_dative, 'gender')


@pytest.mark.parametrize('case,competitors,observable', [
    ('Dat', ['Acc', 'Nom'], True), ('Dat', ['Gen'], False),
    ('Dat', ['Nom', 'Gen'], False), ('Nom', ['Acc'], False),
])
def test_only_declared_case_competitors_limit_the_contrast(case, competitors, observable):
    expected = Morph(pos='DET', case=case, gender='Fem', number='Sing')
    assert feature_observable(expected, 'case', competitors) is observable


@pytest.mark.parametrize('competitors', [[], ['Dat'], ['Fem']])
def test_invalid_declared_article_competitors_fail_fast(competitors):
    expected = Morph(pos='DET', case='Dat', gender='Fem', number='Sing')
    with pytest.raises(ValueError, match='Invalid article competitors'):
        feature_observable(expected, 'case', competitors)


@pytest.mark.parametrize('changes', [{}, {'case': 'Acc', 'gender': 'Neut'}, {'number': 'Plur'}])
def test_invalid_contrasts_fail_fast(changes):
    expected = Morph(pos='DET', case='Nom', gender='Masc', number='Sing')
    with pytest.raises(ValueError, match='exactly case or gender'):
        contrast_observable(expected, expected.model_copy(update=changes), article_cells())


def test_missing_reading_and_unknown_key_features_fail_fast():
    expected = Morph(pos='DET', case='Nom', gender='Masc', number='Sing')
    contrast = expected.model_copy(update={'case': 'Acc'})
    with pytest.raises(ValueError, match='missing from paradigm'):
        contrast_observable(expected, contrast, [c for c in article_cells() if c.morph != contrast])
    with pytest.raises(ValueError, match='case and number'):
        contrast_observable(expected.model_copy(update={'number': None}), contrast.model_copy(update={'number': None}), article_cells())
    with pytest.raises(ValueError, match='gender/number'):
        contrast_observable(expected.model_copy(update={'number': 'Plur'}), contrast.model_copy(update={'number': 'Plur'}), article_cells())
