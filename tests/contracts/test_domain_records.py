"""Handcrafted contract examples; never fetched linguistic or learner data."""
import json
from copy import deepcopy

import pytest
from pydantic import ValidationError

from delearn.domain.boundaries import contract_hash, validate_lexicon, validate_pair
from delearn.domain.contracts import (AnswerKey, Diagnosis, EvidenceAtom, Exercise, FormCell, LearnerAnswer,
                                      LearningEvent, LLMCallRecord, ModelState, Morph, SKILLS, Span, TaskBankItem,
                                      TokenUsage, UnitState, SkillState, Constraint)
from delearn.domain.evidence import credit
from delearn.domain.replay import event_hash
from delearn.domain.schemas import REQUIRED, SUPPORTING, export, inspect_public_schema, schema_for
from delearn.domain.supporting import TextRequest, BudgetReservation
from delearn.repro import load_json
from delearn.storage.probes import example, FIXTURE_HASH

pytestmark = pytest.mark.unit


def examples():
    item, exercise, presentation, decision, answer, diagnosis = example()
    event = LearningEvent(event_id='event', sequence=1, occurred_at_ms=2000, recorded_at_ms=2001, kind='answer_scored',
                          answer_id=answer.answer_id, diagnosis_id=diagnosis.diagnosis_id, item_id=item.item_id, item_revision=item.revision,
                          format=exercise.format, atoms=credit(answer, diagnosis, item.answer_key, exercise), exposure_unit_ids=[item.answer_key.target_units[0].unit_id],
                          supersedes_event_id=None, model_policy_version='authored-v1', previous_event_sha256=None, event_sha256='0' * 64)
    event = LearningEvent.model_validate({**event.model_dump(), 'event_sha256': event_hash(event)})
    state = ModelState(state_revision=1, last_event_sequence=1, model_artifact_sha256=FIXTURE_HASH, feature_schema_sha256=FIXTURE_HASH,
                       event_prefix_sha256=event.event_sha256, units=[], aggregate_history=[], pending_feedback_answer_ids=[answer.answer_id],
                       skills=[SkillState(skill=skill, success_mass=0.0, failure_mass=0.0, mass_as_of_ms=0, beta=0.4054651081,
                                          gamma=0.3, rho=-0.5, lambda_per_day=0.023104906018664842, parameter_status='prior') for skill in SKILLS])
    call = LLMCallRecord(call_id='call', logical_request_id='request', attempt_number=1, component='probe', run_id=None, item_id=None,
                         route_alias='compatible', provider='fixture', requested_model='text-model', returned_model=None, model_fingerprint=None,
                         prompt_version='fixture-v1', input_sha256=FIXTURE_HASH, response_sha256=None, capability_sha256=FIXTURE_HASH,
                         effective_parameters_sha256=FIXTURE_HASH, started_at_ms=1000, first_byte_ms=None, first_text_ms=None, total_ms=100,
                         outcome='incomplete', usage=TokenUsage(input_total=None, input_cached=None, input_uncached=None, output_total=None, output_reasoning=None, source='unknown'),
                         cost={'billing_kind': 'included_plan', 'price_snapshot_id': None, 'accrued_usd': None, 'estimated_upper_usd': None, 'api_equivalent_usd': None, 'estimate_method': None},
                         http_status=200, provider_request_id=None, error_code='stream_interrupted', retry_of_call_id=None, replay_of_call_id=None)
    return (exercise, item.answer_key, answer, diagnosis, event, state, item, call)


@pytest.mark.parametrize('index', range(8))
def test_required_record_roundtrip_and_extra_rejection(index):
    record = examples()[index]
    assert type(record) is REQUIRED[index]
    assert type(record).model_validate_json(record.model_dump_json()) == record
    with pytest.raises(ValidationError, match='Extra inputs'):
        type(record).model_validate({**record.model_dump(), 'unexpected': 'rejected'})


def test_schema_exports_and_references(tmp_path):
    names = export(tmp_path)
    assert len(names) == len(REQUIRED + SUPPORTING)
    for model in REQUIRED + SUPPORTING:
        schema = load_json(tmp_path / (model.__name__ + '.schema.json'))
        assert schema == schema_for(model)
        assert schema['$schema'].endswith('/2020-12/schema')
        assert schema['additionalProperties'] is False
        def check(node):
            if isinstance(node, dict):
                if '$ref' in node:
                    assert node['$ref'].startswith('#/$defs/')
                    assert node['$ref'].split('/')[-1] in schema['$defs']
                for value in node.values():
                    check(value)
            elif isinstance(node, list):
                for value in node:
                    check(value)
        check(schema)


def test_public_schema_has_no_reachable_secret_fields():
    schema = schema_for(Exercise)
    properties = inspect_public_schema(schema)
    assert not properties & {'answer_key', 'correct_choice_id', 'canonical_answer', 'accepted_answers', 'distractors', 'certificate_sha256', 'tested_constraints', 'target_units'}
    # Mutation guard: a reachable hidden field or arbitrary nested metadata fails.
    leaked = deepcopy(schema)
    leaked['$defs']['Choice']['properties']['correct_choice_id'] = {'type': 'string'}
    with pytest.raises(ValueError, match='properties changed'):
        inspect_public_schema(leaked)
    leaked = deepcopy(schema)
    leaked['$defs']['Choice']['additionalProperties'] = True
    with pytest.raises(ValueError, match='arbitrary properties'):
        inspect_public_schema(leaked)


@pytest.mark.parametrize('changes', [
    {'sentence_with_marker': 'No slot'}, {'sentence_with_marker': '{gap} and {gap}'},
    {'format': 'multiple_choice', 'choices': []},
    {'format': 'type_form', 'choices': [{'choice_id': 'one', 'text': 'eins'}]},
    {'format': 'multiple_choice', 'choices': [{'choice_id': 'one', 'text': 'eins'}, {'choice_id': 'one', 'text': 'zwei'}]},
    {'format': 'multiple_choice', 'choices': [{'choice_id': 'one', 'text': 'eins'}, {'choice_id': 'two', 'text': 'eins'}]},
    {'answer_key': {}}, {'estimated_seconds': float('nan')}, {'estimated_seconds': -1.0}, {'revision': True},
])
def test_exercise_rejects_bad_public_contract(changes):
    exercise = examples()[0]
    with pytest.raises(ValidationError):
        Exercise.model_validate({**exercise.model_dump(), **changes})


@pytest.mark.parametrize('kind,text,choice', [('text', None, None), ('text', 'ok', 'x'), ('choice', None, None), ('dont_know', 'x', None), ('dont_know', None, 'x'), ('text', 'x' * 257, None)])
def test_answer_payload_constraints(kind, text, choice):
    answer = examples()[2]
    with pytest.raises(ValidationError):
        LearnerAnswer.model_validate({**answer.model_dump(), 'kind': kind, 'raw_text': text, 'choice_id': choice})


def test_nested_extras_span_identity_and_known_features():
    with pytest.raises(ValidationError):
        Span(start=4, end=4)
    key = examples()[1]
    data = key.model_dump()
    data['target_units'][0]['unit_id'] = 'wrong'
    with pytest.raises(ValidationError, match='Unit ID'):
        AnswerKey.model_validate(data)
    data = key.model_dump()
    data['tested_constraints'][0]['expected_morph']['untrusted'] = 'value'
    with pytest.raises(ValidationError, match='Extra inputs'):
        AnswerKey.model_validate(data)
    constraint = key.tested_constraints[0]
    with pytest.raises(ValidationError, match='known'):
        Constraint.model_validate({**constraint.model_dump(), 'assessed_feature_names': ['person']})
    with pytest.raises(ValidationError, match='Government license'):
        Constraint.model_validate({**constraint.model_dump(), 'kind': 'governed_case', 'skill': 'prep_case'})
    with pytest.raises(ValidationError, match='auxiliary license'):
        Constraint.model_validate({**constraint.model_dump(), 'kind': 'perfect_auxiliary', 'skill': 'perfekt_aux'})


def test_key_mask_and_lexicon_boundary():
    item, exercise, *_ = example()
    validate_pair(exercise, item)
    c = item.answer_key.tested_constraints[0]
    cell = FormCell(cell_id=c.expected_cells[0], lemma_id=c.lookup_lemma_ids[0], surface='Der', morph=c.expected_morph, sources=[], coverage='enumerated')
    validate_lexicon(item.answer_key, {cell.cell_id: cell}, FIXTURE_HASH, lambda surface, key: surface == key.canonical_answer)
    with pytest.raises(ValueError, match='absent'):
        validate_lexicon(item.answer_key, {}, FIXTURE_HASH, lambda *_: True)
    with pytest.raises(ValueError, match='contextual license'):
        validate_lexicon(item.answer_key, {cell.cell_id: cell}, FIXTURE_HASH, lambda *_: False)
    with pytest.raises(ValueError, match='Gap differs'):
        AnswerKey.model_validate({**item.answer_key.model_dump(), 'canonical_answer': 'Die'})
    with pytest.raises(ValueError, match='mask|Mask'):
        validate_pair(Exercise.model_validate({**exercise.model_dump(), 'sentence_with_marker': '{gap} passt nicht.'}), item)


@pytest.mark.parametrize('outcome', ['unknown', 'ambiguous', 'invalid_item'])
def test_unresolved_diagnoses_never_score(outcome):
    diagnosis = examples()[3]
    with pytest.raises(ValidationError):
        Diagnosis.model_validate({**diagnosis.model_dump(), 'outcome': outcome})


def test_skill_signs_and_complete_state():
    state = examples()[5]
    data = state.model_dump()
    data['skills'].pop()
    with pytest.raises(ValidationError, match='seven'):
        ModelState.model_validate(data)
    data = state.model_dump()
    data['skills'][0]['rho'] = 0.1
    with pytest.raises(ValidationError):
        ModelState.model_validate(data)
    with pytest.raises(ValidationError):
        UnitState(unit_id='u', weighted_successes=0.0, weighted_failures=0.0, last_exposure_at_ms=None, introduced=False, half_life_days=0.0, feature_vector_sha256=FIXTURE_HASH)


@pytest.mark.parametrize('field,value', [('input_cached', 11), ('output_reasoning', 11), ('input_uncached', 11)])
def test_token_subset_bounds(field, value):
    usage = dict(input_total=10, input_cached=None, input_uncached=None, output_total=10, output_reasoning=None, source='provider')
    with pytest.raises(ValidationError):
        TokenUsage(**{**usage, field: value})


def test_unknown_usage_is_null_and_text_only_endpoint_rejects_tools():
    call = examples()[7]
    assert call.usage.input_total is None
    with pytest.raises(ValidationError):
        TokenUsage.model_validate({**call.usage.model_dump(), 'output_total': 0})
    with pytest.raises(ValidationError):
        TextRequest(model='text-model', messages=[{'role': 'user', 'content': [{'type': 'image_url', 'url': 'no'}]}], max_tokens=10)
    with pytest.raises(ValidationError):
        TextRequest(model='text-model', messages=[{'role': 'user', 'content': 'text'}], max_tokens=10, tools=[])


def test_event_feedback_does_not_add_counts_and_atom_identity_unique():
    event = examples()[4]
    with pytest.raises(ValidationError, match='cannot add'):
        LearningEvent.model_validate({**event.model_dump(), 'kind': 'feedback_received'})
    with pytest.raises(ValidationError, match='Duplicate atom'):
        LearningEvent.model_validate({**event.model_dump(), 'atoms': event.atoms + event.atoms})


def test_ready_item_requires_all_four_checks():
    item = examples()[6]
    data = item.model_dump()
    data['validation'][3]['result'] = 'not_run'
    with pytest.raises(ValidationError, match='ordered passing checks'):
        TaskBankItem.model_validate(data)
