"""Adversarial normalization, syncretism, completeness and certainty controls."""
from copy import deepcopy

import pytest

from delearn.domain.boundaries import contract_hash
from delearn.domain.contracts import (AnswerKey, Choice, Constraint, Diagnosis, Exercise, LearnerAnswer, Morph)
from delearn.domain.evidence import credit
from delearn.domain.normalization import (DEFAULT_POLICY, NormalizationPolicy, check_collisions, normalize_answer)
from delearn.diagnosis.articles import ARTICLE_LEMMA_ID, article_cells
from delearn.diagnosis.distractors import (attach_choices, build_choices, certify, verify_certificate)
from delearn.diagnosis.engine import diagnose, diagnose_text, minimal_sets, validate_key
from delearn.diagnosis.resources import FrozenLexicon, SlotLicense
from delearn.diagnosis.rules import ErrorRule, RuleBook
from tests.diagnosis_cases import SOURCE, all_tasks, cell, resource, task

TASKS = all_tasks()


def reseal(key, **changes):
    provisional = AnswerKey.model_validate({**key.model_dump(), **changes})
    return AnswerKey.model_validate({**provisional.model_dump(), 'contract_sha256': contract_hash(provisional)})


def answer_for(key, raw='?', kind='text', choice_id=None):
    return LearnerAnswer(answer_id='answer', presentation_id='presentation', exercise_id=key.exercise_id,
                         exercise_revision=key.revision, submitted_at_ms=100, kind=kind,
                         raw_text=raw if kind == 'text' else None, choice_id=choice_id,
                         elapsed_ms=10, idempotency_key='request', payload_sha256='0' * 64)


def public(key, choices=(), expires=None):
    instructions = {'noun_gender': 'fill_gender', 'prep_case': 'fill_case', 'praesens_form': 'fill_present',
                    'praeteritum_strong': 'fill_preterite', 'partizip_ii': 'fill_participle',
                    'perfekt_aux': 'fill_perfekt_aux', 'passive_aux': 'fill_process_passive_aux'}
    return Exercise(exercise_id=key.exercise_id, revision=key.revision, presentation_id='presentation',
                    format='multiple_choice' if choices else 'type_form', sentence_with_marker=key.masked_sentence(),
                    instruction_code=instructions[key.tested_constraints[0].skill], target_lemma=key.target_units[0].lemma,
                    choices=list(choices), topics=['general'], attribution=[], estimated_seconds=20.0, expires_at_ms=expires)


def test_normalization_policy_roundtrip():
    policy = NormalizationPolicy(policy_id='spaces_and_initial_article_v1', collapse_internal_space=True, surface_aliases={'Der': 'der'})
    assert NormalizationPolicy.model_validate_json(policy.model_dump_json()) == policy
    assert normalize_answer('  Der  ', policy)[0] == 'der'
    assert normalize_answer('a  b', policy) == ('a b', [0, 1, 2, 2, 3])
    assert normalize_answer('a  b')[0] == 'a  b'
    key, _, *_ = TASKS['noun_gender'][0]
    assert AnswerKey.model_validate_json(key.model_dump_json()) == key
    with pytest.raises(ValueError, match='Normalization policy'):
        reseal(key, normalization_policy_sha256='f' * 64)
    with pytest.raises(ValueError, match='idempotent'):
        NormalizationPolicy(surface_aliases={'der': 'die', 'die': 'der'})
    with pytest.raises(ValueError, match='trimmed NFC'):
        NormalizationPolicy(surface_aliases={' Der ': 'der'})
    with pytest.raises(ValueError, match='bounded identity'):
        NormalizationPolicy(policy_id='')
    with pytest.raises(ValueError, match='space policy'):
        NormalizationPolicy(collapse_internal_space=True, surface_aliases={'a  b': 'a b'})


def test_nfc_offset_map():
    assert normalize_answer('  a\u0308  ') == ('ä', [0, 0, 0, 1, 1, 1, 1])
    raw = ' \u1100\u1161\u11a8 '  # Hangul NFC composition, not just Latin combining marks.
    text, offsets = normalize_answer(raw)
    assert text == '각' and len(offsets) == len(raw) + 1
    assert offsets == sorted(offsets) and offsets[0] == 0 and offsets[-1] == len(text)


@pytest.mark.parametrize('raw', ['DER', 'Der', 'dér', 'der.', 'de r', 'd e r', 'deß', 'der\u200b'])
def test_no_global_casefold_or_autocorrection(raw):
    key, lexicon, *_ = TASKS['noun_gender'][0]
    assert diagnose_text(key, raw, lexicon).outcome == 'unknown'
    assert normalize_answer('ß ss ä ae')[0] == 'ß ss ä ae'


def test_normalized_choice_collision():
    with pytest.raises(ValueError, match='collision'):
        check_collisions(['ä', 'a\u0308'], DEFAULT_POLICY)
    with pytest.raises(ValueError, match='collision'):
        check_collisions(['der', 'Der'], NormalizationPolicy(policy_id='initial_v1', surface_aliases={'Der': 'der'}))


def test_article_full_paradigm_and_syncretism():
    cells = article_cells()
    assert len(cells) == 16
    assert len([c for c in cells if c.surface == 'den']) == 2
    assert len([c for c in cells if c.surface == 'der']) == 4
    assert len([c for c in cells if c.surface == 'die']) == 4


def test_wrong_person_survives_context_filter_for_comparison():
    key, lexicon, *_ = TASKS['praesens_form'][0]  # ich fahre
    result = diagnose_text(key, 'fährst', lexicon)
    assert result.outcome == 'incorrect' and result.certain_features == ['person']
    assert result.candidate_cell_ids and not result.hard_filter_fact_ids
    assert any(s.endswith(':person') for s in result.assessed_comparison_ids)


def test_governed_case_not_filtered_away_and_unassessed_number_can_filter():
    key, lexicon, *_ = TASKS['prep_case'][6]  # dative masculine singular, dem
    result = diagnose_text(key, 'den', lexicon)
    assert result.outcome == 'incorrect' and result.certain_features == ['case']
    assert len(result.candidate_cell_ids) == 1
    assert result.hard_filter_fact_ids == ['fixed-noun-facts']
    c = key.tested_constraints[0]
    with pytest.raises(ValueError, match='hard filters'):
        Constraint.model_validate({**c.model_dump(), 'hard_context_morph': Morph(pos='DET', case='Dat').model_dump()})


def custom_same_skill(analyses, *, complete=True):
    expected = cell('de:VERB:testen', 'testet', Morph(pos='VERB', person=3, number='Sing', tense='Pres'), 'expected')
    cells = [expected] + [cell(expected.lemma_id, 'testform', Morph(pos='VERB', **m), str(i)) for i, m in enumerate(analyses)]
    c = Constraint(constraint_id='person-number', skill='praesens_form', kind='paradigm_cell',
                   target_lemma_id=expected.lemma_id, lookup_lemma_ids=[expected.lemma_id],
                   assessed_feature_names=['person', 'number'], expected_cells=[expected.cell_id],
                   expected_morph=expected.morph, fixed_context_spans=[], construction='present', evidence_sources=[SOURCE])
    return task(cells, [expected.cell_id], c, complete=complete)


def test_skill_certain_feature_ambiguous_and_no_union_of_possible_errors():
    key, lexicon = custom_same_skill([{'person': 2, 'number': 'Sing', 'tense': 'Pres'},
                                    {'person': 3, 'number': 'Plur', 'tense': 'Pres'}])
    result = diagnose_text(key, 'testform', lexicon, answer_id='answer')
    assert result.outcome == 'incorrect' and result.certain_skills == ['praesens_form']
    assert result.certain_features == []
    assert len(result.minimal_violation_sets) == 2
    atoms = credit(answer_for(key, 'testform'), result, key, public(key))
    assert len([a for a in atoms if a.skill and a.outcome == 'failure']) == 1
    assert all(not a.assessed_feature_names for a in atoms if a.outcome == 'failure')
    assert {tuple(a.assessed_feature_names) for a in atoms if a.outcome == 'neutral'} == {('person',), ('number',)}


def test_shared_person_only():
    key, lexicon = custom_same_skill([{'person': 2, 'number': 'Sing', 'tense': 'Pres'},
                                    {'person': 1, 'number': 'Plur', 'tense': 'Pres'}])
    result = diagnose_text(key, 'testform', lexicon)
    assert result.certain_features == ['person']
    assert result.violations[0].certain_features == ['person']
    assert result.violations[0].violated_assessment_names == ['person']


def test_partial_lookup_missing_valid_reading_abstains():
    key, lexicon = custom_same_skill([{'person': 2, 'number': 'Sing', 'tense': 'Pres'}], complete=False)
    result = diagnose_text(key, 'testform', lexicon)
    assert result.outcome == 'unknown' and not result.unit_scoreable
    assert result.reason_code == 'incomplete_lookup_enumeration'
    with pytest.raises(ValueError):
        certify(key, 'testform', 'bad', lexicon)


def test_partial_lookup_exact_key_still_correct():
    key, lexicon = custom_same_skill([], complete=False)
    assert diagnose_text(key, 'testet', lexicon).outcome == 'correct'


def test_unknown_fact_is_not_a_contradiction():
    key, lexicon = custom_same_skill([{'person': None, 'number': 'Sing', 'tense': 'Pres'},
                                    {'person': 1, 'number': 'Sing', 'tense': 'Pres'}])
    result = diagnose_text(key, 'testform', lexicon)
    assert result.outcome == 'unknown' and result.analysis_sets[0] == []
    assert not result.certain_skills


def test_minimal_sets_remove_supersets_but_keep_independent_atoms():
    assert minimal_sets([{'a', 'b'}, {'a'}, {'c'}, set(), {'a'}]) == [['a'], ['c']]


def test_dont_know_unit_only_failure():
    key, lexicon, *_ = TASKS['partizip_ii'][0]
    answer = answer_for(key, kind='dont_know')
    result = diagnose(key, answer, lexicon)
    assert result.outcome == 'incorrect' and result.evidence_kind == 'explicit_dont_know'
    assert result.unit_scoreable and not result.skill_scoreable and not result.violations
    assert result.task_compatibility == result.grammaticality == 'undetermined'
    assert Diagnosis.model_validate_json(result.model_dump_json()) == result
    assert 'scoreable' not in result.model_dump()
    schema = Diagnosis.model_json_schema()
    assert 'scoreable' not in schema['properties']
    assert {'unit_scoreable', 'skill_scoreable'} <= set(schema['required'])
    atoms = credit(answer, result, key, public(key))
    assert len(atoms) == 1 and atoms[0].skill is None and atoms[0].weight == 1
    assert atoms[0].outcome == 'failure'


def test_revision_presentation_and_expiry_fail_closed():
    key, lexicon, good, _ = TASKS['partizip_ii'][0]
    answer = answer_for(key, good)
    bad = LearnerAnswer.model_validate({**answer.model_dump(), 'exercise_revision': 2})
    assert diagnose(key, bad, lexicon).outcome == 'invalid_item'
    bad = LearnerAnswer.model_validate({**answer.model_dump(), 'presentation_id': 'other'})
    assert diagnose(key, bad, lexicon, exercise=public(key)).reason_code == 'presentation_mismatch'
    assert diagnose(key, answer, lexicon, exercise=public(key, expires=100)).reason_code == 'presentation_expired'
    assert diagnose(key, answer, lexicon, exercise=public(key, expires=101)).outcome == 'correct'
    with pytest.raises(ValueError, match='hash'):
        validate_key(key.model_copy(update={'contract_sha256': 'f' * 64}), lexicon)


def malformed_rule(skill='praeteritum_strong'):
    key, lexicon, *_ = TASKS[skill][0]
    source_id = key.accepted_cell_ids[0]
    source = lexicon.cell(source_id).surface
    # Exact sourced edits: fuhr -> fahrte; gemacht -> gemachen; fahre -> fahrst.
    edit = {'praeteritum_strong': dict(remove_prefix='fuhr', add_prefix='fahrte'),
            'partizip_ii': dict(remove_suffix='t', add_suffix='en'),
            'praesens_form': dict(remove_suffix='e', add_suffix='st')}[skill]
    rule = ErrorRule(rule_id='approved-' + skill, lemma_id=key.target_units[0].lemma_id, skill=skill,
                     transformation={'praeteritum_strong': 'weak_past_regularization', 'partizip_ii': 'participle_affix',
                                     'praesens_form': 'present_ending'}[skill],
                     source_cell_ids=[source_id], source_surface=source, sources=[SOURCE], **edit)
    return key, lexicon, rule


@pytest.mark.parametrize('skill', ['praeteritum_strong', 'partizip_ii', 'praesens_form'])
def test_approved_malformed_rules_only_assert_licensed_form(skill):
    key, lexicon, rule = malformed_rule(skill)
    result = diagnose_text(key, rule.malformed_surface, lexicon, rules=RuleBook(rules=[rule]))
    assert result.outcome == 'incorrect' and result.evidence_kind == 'error_rule'
    assert result.certain_features == [] and result.certain_skills == [skill]
    assert result.violations[0].violated_assessment_names == ['licensed_form']
    assert result.violations[0].rule_sha256 == rule.sha256
    assert not result.violations[0].observed_candidates


def test_fahrte_never_accepted_by_a_tagger():
    key, lexicon, rule = malformed_rule()
    assert diagnose_text(key, 'fahrte', lexicon, rules=RuleBook()).outcome == 'unknown'
    assert diagnose_text(key, 'fahrte', lexicon).outcome == 'incorrect'
    assert diagnose_text(key, 'fahrte', lexicon, rules=RuleBook(rules=[rule])).outcome == 'incorrect'
    assert diagnose_text(key, 'fahre!', lexicon, rules=RuleBook(rules=[rule])).outcome == 'unknown'


def test_malformed_participle_no_incidental_tense_person_credit():
    key, lexicon, rule = malformed_rule('partizip_ii')
    answer = answer_for(key, rule.malformed_surface)
    result = diagnose(key, answer, lexicon, rules=RuleBook(rules=[rule]))
    atoms = credit(answer, result, key, public(key))
    assert all(not a.assessed_feature_names for a in atoms if a.outcome == 'failure')
    assert not any('person' in a.assessed_feature_names or 'tense' in a.assessed_feature_names for a in atoms)


def test_variant_same_assessed_tuple_allowed_and_all_variants_semantic_path():
    expected = Morph(pos='VERB', person=1, number='Sing', tense='Past', mood='Ind', verb_form='Fin')
    cells = [cell('de:VERB:backen', s, expected, str(i)) for i, s in enumerate(('buk', 'backte'))]
    c = Constraint(constraint_id='baking-preterite', skill='praeteritum_strong', kind='paradigm_cell',
                   target_lemma_id='de:VERB:backen', lookup_lemma_ids=['de:VERB:backen'],
                   assessed_feature_names=['tense', 'person', 'number'], expected_cells=[x.cell_id for x in cells],
                   expected_morph=expected, fixed_context_spans=[], construction='preterite', evidence_sources=[SOURCE])
    key, lexicon = task(cells, c.expected_cells, c, complete=False)
    for surface in ('buk', 'backte'):
        assert diagnose_text(key, surface, lexicon).outcome == 'correct'
    bad = cell('de:VERB:backen', 'falscheform', Morph(pos='VERB', tense='Pres'), 'bad')
    with pytest.raises(ValueError, match='license|tuple'):
        task([cells[0], bad], [cells[0].cell_id, bad.cell_id],
             Constraint.model_validate({**c.model_dump(), 'expected_cells': [cells[0].cell_id, bad.cell_id]}))


def test_variable_assessed_auxiliary_item_excluded_and_no_cartesian_product_license():
    key, lexicon, *_ = TASKS['perfekt_aux'][0]
    c = key.tested_constraints[0]
    wrong = next(x for x in lexicon.cells(c.lookup_lemma_ids) if x.surface == 'habe')
    c = Constraint.model_validate({**c.model_dump(), 'expected_cells': c.expected_cells + [wrong.cell_id]})
    with pytest.raises(ValueError, match='license'):
        task(lexicon.cells(c.lookup_lemma_ids), c.expected_cells, c)
    with pytest.raises(ValueError):
        SlotLicense.model_validate({**lexicon.license(key.tested_constraints[0]).model_dump(),
                                    'expected_morph': {'pos': 'AUX', 'auxiliary': ['haben', 'sein']}})


def test_explicit_policy_applies_to_all_lookup_surfaces_not_just_exact_keys():
    key, lexicon = custom_same_skill([{'person': 3, 'number': 'Sing', 'tense': 'Pres'}])
    c = key.tested_constraints[0]
    cells = [x.model_copy(update={'surface': 'test  form'}) if x.surface == 'testform' else x for x in lexicon.cells(c.lookup_lemma_ids)]
    lexicon = resource(cells, c)
    policy = NormalizationPolicy(policy_id='licensed-spaces-and-case-v1', collapse_internal_space=True,
                                 surface_aliases={'Testet': 'testet'})
    key = reseal(key, dictionary_manifest_sha256=lexicon.manifest_sha256,
                 normalization_policy=policy.model_dump(), normalization_policy_id=policy.policy_id,
                 normalization_policy_sha256=policy.sha256)
    result = diagnose_text(key, ' test \t form ', lexicon)
    assert result.normalized_answer == 'test form' and result.evidence_kind == 'licensed_variant'
    assert result.outcome == 'correct'
    assert diagnose_text(key, 'Testet', lexicon).outcome == 'correct'
    assert diagnose_text(key, 'TESTET', lexicon).outcome == 'unknown'


def test_licensed_variant_not_listed_surface_is_still_correct():
    key, lexicon = custom_same_skill([{'person': 3, 'number': 'Sing', 'tense': 'Pres'}], complete=False)
    result = diagnose_text(key, 'testform', lexicon)
    assert result.outcome == 'correct' and result.evidence_kind == 'licensed_variant'
