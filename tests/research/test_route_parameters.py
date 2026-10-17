"""Frozen endpoint options and shared pilot-cap carry-over; no live calls."""
from decimal import Decimal

import pytest
from pydantic import ValidationError

from delearn.evaluation.transport import Budget, EvaluationClient, prompt, tree_commitment
from delearn.generation.llm import Route
from delearn.repro import digest
from tests.research.test_evaluation_transport import item, route


def test_typed_json_and_thinking_options_reach_actual_payload():
    old=route()
    new=Route.model_validate({**old.model_dump(mode='json'),
        'thinking':{'type':'disabled'},'response_format':{'type':'json_object'}})
    text,_=prompt('diagnosis_baseline',item())
    payload=new.payload(text)
    assert payload['thinking']=={'type':'disabled'}
    assert payload['response_format']=={'type':'json_object'}
    assert payload['max_tokens']==new.max_output_tokens
    assert payload['model']==new.alias and payload['stream'] is False
    assert 'thinking' not in old.payload(text) and 'response_format' not in old.payload(text)
    assert digest(new.model_dump(mode='json'))!=digest(old.model_dump(mode='json'))
    assert new.maximum==old.maximum


@pytest.mark.parametrize('option,value',[
    ('thinking',{'type':'disabled','max_tokens':1}),
    ('thinking',{'type':'maybe'}),
    ('response_format',{'type':'json_schema'}),
    ('response_format',{'type':'json_object','model':'override'}),
])
def test_route_options_cannot_override_identity_or_unvalidated_schema(option,value):
    with pytest.raises(ValidationError):
        Route.model_validate({**route().model_dump(mode='json'),option:value})


def test_pilot_remaining_cap_includes_prior_charges_and_unresolved_children(tmp_path):
    budget=Budget(tmp_path/'shared.sqlite','40')
    budget.reserve_panel('old',{},100_000,cohort='development_pilot',cohort_cap_usd='3')
    call=budget.allocate('old',50_000,{})
    budget.settle(call,{'accrued_usd':'.046046'},Decimal('.046046'))
    other=budget.allocate('old',50_000,{})
    budget.close_panel('old')
    snapshot=budget.available(cohort='development_pilot',cohort_cap_usd='3')
    assert snapshot=={'global_remaining_micro_usd':39_903_954,'cohort_remaining_micro_usd':2_903_954}
    assert not budget.reserve_panel('over-remaining',{},2_903_955,cohort='development_pilot',cohort_cap_usd='3')
    budget.settle(other,{'accrued_usd':'0'},Decimal(0))
    assert budget.available(cohort='development_pilot',cohort_cap_usd='3')['cohort_remaining_micro_usd']==2_953_954


def test_evaluation_attempt_records_effective_options_and_does_not_change_prompt(tmp_path):
    r=Route.model_validate({**route().model_dump(mode='json'),
        'thinking':{'type':'disabled'},'response_format':{'type':'json_object'}})
    budget=Budget(tmp_path/'budget.sqlite','40')
    assert budget.reserve_panel('run',{},tree_commitment(r,1))
    observed=[]
    def transport(payload):
        observed.append(payload)
        return {'model':r.actual_model,'choices':[{'finish_reason':'stop','message':{'content':
            '{"outcome":"unknown","violated_skills":[],"task_compatibility":"undetermined","grammaticality":"undetermined","reason":"insufficient_context"}'}}],
            'usage':{'prompt_tokens':100,'prompt_cache_hit_tokens':0,'completion_tokens':30}}
    result,_=EvaluationClient(budget,'run',transport=transport,live=True).complete(item(),'diagnosis_baseline',r)
    assert result.outcome=='unknown'
    assert observed[0]==r.payload(prompt('diagnosis_baseline',item())[0])
    record=budget.report('run')['records'][0]
    assert record['effective_parameters']['thinking']=={'type':'disabled'}
    assert record['input_sha256']==digest(observed[0])
