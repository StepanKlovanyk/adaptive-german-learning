"""Case-only lexical evidence never becomes an answer-normalization license."""
import pytest

from delearn.diagnosis.engine import diagnose_text
from delearn.diagnosis.resources import FrozenLexicon
from delearn.domain.contracts import Morph
from tests.diagnosis_cases import SOURCE, cell, task, verb_tasks


@pytest.mark.parametrize('complete', [False, True])
def test_case_only_matching_or_incompatible_tuple_remains_unscoreable(complete):
    original, lexicon, positive, negative = verb_tasks('praesens_form')[0]
    constraint = original.tested_constraints[0]
    key, resource = task(lexicon.cells(constraint.lookup_lemma_ids), original.accepted_cell_ids,
                         constraint, complete=complete, sentence=original.masked_sentence())
    for surface in (positive.capitalize(), negative.capitalize()):
        result = diagnose_text(key, surface, resource)
        assert result.method_version == 'paradigm_sets_v2'
        assert result.outcome == 'unknown' and result.reason_code == 'case_variant_analysis_only'
        assert result.candidate_cell_ids and not result.violations
        assert not result.unit_scoreable and not result.skill_scoreable
        assert result.task_compatibility == result.grammaticality == 'undetermined'
        assert result.raw_answer == result.normalized_answer == surface
        assert result.raw_to_normalized_offsets == list(range(len(surface) + 1))
        assert result.normalization_policy_sha256 == key.normalization_policy_sha256
    assert diagnose_text(key, positive, resource).outcome == 'correct'


def test_exact_lookup_does_not_add_case_candidates(monkeypatch):
    key, resource, positive, negative = verb_tasks('praesens_form')[0]
    monkeypatch.setattr(resource, 'case_candidates', lambda *args: pytest.fail('exact lookup must win'))
    assert diagnose_text(key, positive, resource).outcome == 'correct'
    assert diagnose_text(key, negative, resource).outcome == 'incorrect'


def test_case_only_contextual_alternative_does_not_certify_sentence_grammar():
    key, resource, _, negative = verb_tasks('passive_aux')[0]
    assert diagnose_text(key, negative, resource).grammaticality == 'valid'
    result = diagnose_text(key, negative.capitalize(), resource)
    assert result.candidate_cell_ids and result.outcome == 'unknown'
    assert result.grammaticality == 'undetermined'


def test_case_candidates_preserve_scope_and_do_not_casefold_or_delete_characters():
    cells = [cell('de:VERB:heißen', 'heißt', Morph(pos='VERB'), 'one'),
             cell('de:VERB:other', 'HEISST', Morph(pos='VERB'), 'two')]
    resource = FrozenLexicon(cells, SOURCE.artifact_sha256)
    assert resource.case_candidates('HEISST', ['de:VERB:heißen']) == []
    assert resource.case_candidates('HEIẞT', ['de:VERB:heißen'])[0].surface == 'heißt'
    for surface in ('HEI\u00adẞT', 'HEI\u200bẞT'):
        assert resource.case_candidates(surface, ['de:VERB:heißen']) == []


def test_explicit_alias_still_licenses_capitalized_surface():
    from delearn.domain.normalization import NormalizationPolicy
    from tests.unit.test_diagnosis_contracts import reseal
    key, resource, positive, _ = verb_tasks('praesens_form')[0]
    policy = NormalizationPolicy(policy_id='authored_explicit_alias_v1',
                                 surface_aliases={positive.capitalize(): positive})
    key = reseal(key, normalization_policy=policy.model_dump(), normalization_policy_id=policy.policy_id,
                 normalization_policy_sha256=policy.sha256)
    assert diagnose_text(key, positive.capitalize(), resource).outcome == 'correct'
