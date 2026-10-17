"""Physical-attempt trees, frozen panels, billing and interruption controls."""
import json
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import urllib.error

import pytest

from delearn.domain.contracts import SKILLS
from delearn.evaluation.panels import choose_panel, execution_order, verify_panel
from delearn.evaluation.transport import Budget, EvaluationClient, tree_commitment, prompt, projection
from delearn.generation.llm import Route
from delearn.generation.ledger import Tariff
from delearn.evaluation_data.records import ModelInput
from delearn.domain.contracts import Morph, Span
from delearn.repro import digest


def item():
    return ModelInput(example_id='blind',canonical_sentence='Du fährst heute mit dem Zug nach Berlin.',
        candidate_sentence='Du fahrst heute mit dem Zug nach Berlin.',key_span=Span(start=3,end=9),candidate_span=Span(start=3,end=9),
        key_surface='fährst',candidate_surface='fahrst',lemma_id='de:VERB:fahren',required_construction='present',
        expected_form=Morph(pos='VERB',person=2,number='Sing',tense='Pres',verb_form='Fin',mood='Ind'),fixed_context_facts=[])


def route():
    return Route(alias='fixture',actual_model='fixture-model',family='fixture-family',tariff=Tariff(snapshot_id='authored-tariff',
        rates={'input_uncached':'.3','input_cache_read':'.006','output_total':'1.2'}),max_input_tokens=16000,max_output_tokens=512,hard_output_limit=True)


def response(content=None,usage=True):
    return {'model':'fixture-model','choices':[{'finish_reason':'stop','message':{'content':json.dumps(content or dict(outcome='unknown',violated_skills=[],task_compatibility='undetermined',grammaticality='undetermined',reason='fixture'))}}],
            'usage':{'prompt_tokens':100,'prompt_cache_hit_tokens':20,'prompt_cache_miss_tokens':80,'completion_tokens':20,'completion_tokens_details':{'reasoning_tokens':10}} if usage else None}


def test_panel_reservation_before_dispatch_and_terminal_failure_kept(tmp_path):
    budget=Budget(tmp_path/'budget.sqlite','3')
    called=[]
    client=EvaluationClient(budget,'unreserved',transport=lambda payload:called.append(payload))
    with pytest.raises(ValueError,match='reserved'): client.complete(item(),'diagnosis_baseline',route())
    assert not called


def test_atomic_reservation_parent_child_and_idempotent_reconciliation(tmp_path):
    budget=Budget(tmp_path/'budget.sqlite','.010')
    def reserve(i): return budget.reserve_panel(str(i),{'ids':['a']},3000)
    with ThreadPoolExecutor(max_workers=10) as pool: results=list(pool.map(reserve,range(10)))
    assert sum(results)==3 and budget.report()['liability_micro_usd']==9000
    panel=str(results.index(True))
    call=budget.allocate(panel,1000,{'example_id':'a'})
    assert budget.report()['liability_micro_usd']==9000
    record={'call_id':call,'accrued_usd':'.0003'}
    budget.settle(call,record,Decimal('.0003')); budget.settle(call,record,Decimal('.0003'))
    assert budget.report()['liability_micro_usd']==8000
    assert budget.report()['accrued_micro_usd']==300
    with pytest.raises(ValueError,match='differs'): budget.settle(call,{'call_id':call,'accrued_usd':'.0004'},Decimal('.0004'))


def test_missing_usage_unresolved_not_zero_and_unknown_tariff_rejected(tmp_path):
    budget=Budget(tmp_path/'budget.sqlite','3')
    r=route(); assert budget.reserve_panel('panel',{},tree_commitment(r,1))
    client=EvaluationClient(budget,'panel',transport=lambda payload:response(usage=False),live=True)
    client.complete(item(),'diagnosis_baseline',r)
    budget.close_panel('panel')
    report=budget.report()
    assert report['accrued_micro_usd']==0 and report['liability_micro_usd']==r.maximum and report['unresolved_attempts']==1
    assert report['records'][0]['accrued_usd'] is None and report['records'][0]['raw_provider_usage'] is None
    with pytest.raises(ValueError): Tariff(snapshot_id='unknown',rates={'input_uncached':'1','output_total':'1','unknown_fee':'2'})


def test_baseline_prompt_exposes_cross_field_validator_contract():
    from delearn.evaluation.transport import BASELINE_TASK
    assert 'correct => task_compatibility=compatible and violated_skills=[]' in BASELINE_TASK
    assert 'incorrect => task_compatibility=incompatible and nonempty supported violated_skills' in BASELINE_TASK
    assert 'unknown or ambiguous => task_compatibility=undetermined and violated_skills=[]' in BASELINE_TASK
    assert '240 characters' in BASELINE_TASK


def test_transport_retries_three_initial_plus_three_repair_no_nested_loop(tmp_path):
    budget=Budget(tmp_path/'budget.sqlite','3'); budget.reserve_panel('panel',{},0)
    calls=[]
    def transport(payload):
        calls.append(payload)
        if len(calls) in {1,2,4,5}: raise urllib.error.URLError('fixture')
        return response({'bad':'shape'})
    client=EvaluationClient(budget,'panel',transport=transport)
    with pytest.raises(ValueError,match='one_repair'): client.complete(item(),'diagnosis_baseline',route())
    records=budget.report()['records']
    assert len(calls)==len(records)==6
    assert [r['physical_attempt'] for r in records]==[1,2,3,1,2,3]
    assert sum(r['repair_of'] is not None for r in records)==3
    assert len({r['call_id'] for r in records})==6


def test_usage_typed_cache_partition_and_reasoning_subset(tmp_path):
    budget=Budget(tmp_path/'budget.sqlite','3'); budget.reserve_panel('panel',{},0)
    client=EvaluationClient(budget,'panel',transport=lambda payload:response())
    parsed,call=client.complete(item(),'diagnosis_baseline',route())
    r=budget.report()['records'][0]
    assert r['usage']['input_total']==100 and r['usage']['input_cached']==20 and r['usage']['output_total']==20
    assert r['usage']['output_reasoning']==10
    assert sum(c['token_quantity'] for c in r['billed_components'] if c['category'].startswith('input_'))==100
    assert r['accrued_usd']=='0' and r['fixture_equivalent_usd'] is not None
    assert r['source']=='fixture' and r['call_id']==call


def test_included_plan_known_usage_has_null_marginal_cash_not_zero(tmp_path):
    budget=Budget(tmp_path/'budget.sqlite','3'); budget.reserve_panel('panel',{},0)
    r=route(); r=r.model_copy(update={'tariff':r.tariff.model_copy(update={'billing_kind':'included_plan'})})
    client=EvaluationClient(budget,'panel',transport=lambda payload:response(),live=True)
    client.complete(item(),'diagnosis_baseline',r)
    budget.close_panel('panel')
    report=budget.report('panel')
    assert report['unresolved_attempts']==0 and report['liability_micro_usd']==0
    assert report['records'][0]['accrued_usd'] is None
    assert report['records'][0]['usage']['input_total']==100


def test_cost_report_filters_frozen_target_cohort_not_other_panels(tmp_path):
    budget=Budget(tmp_path/'budget.sqlite','3')
    for name in ('first','second'):
        budget.reserve_panel(name,{},0)
        client=EvaluationClient(budget,name,transport=lambda payload:response())
        client.complete(item(),'diagnosis_baseline',route())
        budget.close_panel(name)
    assert len(budget.report()['records'])==2
    assert len(budget.report('first')['records'])==len(budget.report('second')['records'])==1


def test_interrupted_attempt_keeps_liability_and_terminal_record(tmp_path):
    budget=Budget(tmp_path/'budget.sqlite','3'); budget.reserve_panel('panel',{},2000)
    call=budget.allocate('panel',1000,{'example_id':'a'})
    budget.close_panel('panel')
    assert budget.report()['liability_micro_usd']==1000
    assert budget.report()['records'][0]['outcome']=='interrupted_unknown_usage'
    assert budget.report()['records'][0]['call_id']==call


def selection(n):
    return [{'example_id':f'{skill}-{i}-{v}','pair_id':f'{skill}-{i}','skill':skill,'variant':v,'cluster':f'{skill}-{i}'}
            for skill in SKILLS for i in range(n) for v in ('clean','corrupted')]


def test_panel_stratified_700_and_repeat_70_frozen_before_outputs():
    p=choose_panel(selection(50),{'route':route()},cap_micro_usd=100_000_000)
    verify_panel(p)
    assert len(p['example_ids'])==700 and len(p['repeat_ids'])==70
    assert p['maximum_physical_attempts']==840*6
    assert choose_panel(list(reversed(selection(50))),{'route':route()},cap_micro_usd=100_000_000)==p
    order=execution_order(p,['a','b'])
    assert len(order)==840*2 and len(set(order))==len(order)


def test_realized_passive_is_descriptive_and_budget_block_does_not_shrink_design():
    rows=[r for r in selection(50) if r['skill']!='passive_aux'] + [r for r in selection(1) if r['skill']=='passive_aux']
    p=choose_panel(rows,{'route':route()},cap_micro_usd=100_000_000)
    assert p['status']=='frozen' and p['required_inputs']==602 and len(p['example_ids'])==602
    assert p['counts']['passive_aux']['required_pairs'] is None
    assert 'passive_aux' not in p['confirmatory_skills']
    verify_panel(p)
    short=choose_panel(selection(1),{'route':route()},cap_micro_usd=100_000_000)
    with pytest.raises(ValueError,match='blocked'): verify_panel(short)
    costly=choose_panel(selection(50),{'route':route()},cap_micro_usd=3_000_000)
    assert costly['status']=='blocked' and len(costly['example_ids'])==700


def test_difficult_responses_never_change_attempted_panel_or_prompts():
    p=choose_panel(selection(50),{'route':route()},cap_micro_usd=100_000_000)
    before=digest(p)
    assert p['confirmatory_family']==['dictionary_minus_spacy_six_skill','dictionary_minus_frozen_llm_six_skill']
    assert before==digest(p)
    text,_=prompt('diagnosis_baseline',item())
    assert 'gold_outcome' not in text and 'pair_id' not in text and 'corruption' not in text
    judge,_=prompt('judge',item())
    assert item().candidate_sentence in judge and 'prior_verdict' not in judge


def test_price_projection_is_not_pilot_or_reservation_mean():
    p=projection(608,61)
    assert p['kind']=='projection_not_measured'
    d=p['components']['diagnosis_baseline']; j=p['components']['judge']
    assert Decimal(d['projected_first_pass_usd'])==Decimal('.343830')
    assert Decimal(j['projected_first_pass_usd'])==Decimal('.493722')
    assert d['bounded_8000_input_512_output_micro_usd']==13_205_700
    assert d['logical_requests']==730 and j['logical_requests']==1338
