"""Development amendments, immutable rescoring, and hard pilot liability caps."""
import json
from decimal import Decimal
from pathlib import Path

import polars as pl
import pytest

from delearn.evaluation.development import pilot_estimate, run_pilot, rescore, measured_projection
from delearn.evaluation.panels import choose_panel, verify_panel
from delearn.evaluation.io import read_inputs, Artifacts, verify_artifacts
from delearn.evaluation.records import Prediction
from delearn.evaluation.runner import summarize_e2, PROTOCOL
from delearn.evaluation.transport import Budget
from delearn.repro import save_json, sha256
from tests.integration.test_diagnosis_validation_runner import development_fixture, save_gold
from tests.research.test_evaluation_transport import route, selection


def source(tmp_path):
    items,gold,_=development_fixture()
    data=tmp_path/'data'; (data/'inputs').mkdir(parents=True)
    (data/'inputs/development.jsonl').write_text(''.join(i.model_dump_json()+'\n' for i in items),encoding='utf8')
    save_json(data/'development_manifest.json',{'split':'development','example_ids':[i.example_id for i in items]})
    save_json(data/'sealed_manifest.json',{'reviewer_status':'pending_independent_review','source_commit':'authored',
        'artifacts':[{'name':p.relative_to(data).as_posix(),'bytes':p.stat().st_size,'sha256':sha256(p)} for p in (data/'inputs/development.jsonl',data/'development_manifest.json')]})
    rows=[{'example_id':i.example_id,'pair_id':g.cluster,'skill':g.cluster,'variant':g.variant,'cluster':g.cluster} for i,g in zip(items,gold)]
    return data,items,gold,rows


def test_realized_panel_608_stratified_61_repeats_and_merlin_realized_only():
    rows=[r for r in selection(50) if r['skill']!='passive_aux']+[r for r in selection(4) if r['skill']=='passive_aux']
    p=choose_panel(rows,{'primary':route()},cap_micro_usd=40_000_000)
    verify_panel(p)
    assert p['realized_inputs']==608 and len(p['repeat_ids'])==61
    assert p==choose_panel(list(reversed(rows)),{'primary':route()},cap_micro_usd=40_000_000)
    assert p['counts']['passive_aux']['inference']=='descriptive_only'
    assert len(p['confirmatory_skills'])==6 and p['confirmatory_required_inputs']==600
    merlin=[{**r,'skill':'verb_form'} for r in selection(2) if r['skill']=='praesens_form']
    m=choose_panel(merlin,{},cap_micro_usd=0,dataset='merlin')
    verify_panel(m)
    assert m['realized_inputs']==4 and m['confirmatory_family']==[]
    assert m['counts']['article_case']['selected_pairs']==0


def test_development_rejects_test_gold_before_open(tmp_path,monkeypatch):
    from delearn.evaluation.io import read_gold
    def forbidden(*a,**k): raise AssertionError('Test gold opened')
    monkeypatch.setattr(Path,'read_text',forbidden)
    with pytest.raises(ValueError,match='test-named'): read_gold(tmp_path/'test.jsonl',['not-opened'])
    def forbidden_hash(*a,**k): raise AssertionError('Forbidden artifact hashed before path check')
    monkeypatch.setattr('delearn.evaluation.development.sha256',forbidden_hash)
    with pytest.raises(ValueError,match='test-named'):
        rescore(tmp_path/'missing-run',tmp_path/'data',tmp_path/'test.jsonl',tmp_path/'scored')
    with pytest.raises(ValueError,match='mixed-split'):
        rescore(tmp_path/'missing-run',tmp_path/'data',tmp_path/'labels.jsonl',tmp_path/'scored')


def test_panel_rejects_duplicate_and_incomplete_pair():
    rows=selection(1)
    with pytest.raises(ValueError,match='Duplicate'): choose_panel(rows+[rows[0]],{},cap_micro_usd=0)
    with pytest.raises(ValueError,match='Incomplete'): choose_panel(rows[:-1],{},cap_micro_usd=0)


def test_atomic_pilot_cohort_cap_is_shared_across_panels_and_keeps_unknown_liability(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    budget=Budget(tmp_path/'budget.sqlite','40')
    def reserve(n): return budget.reserve_panel(str(n),{},1_000_000,cohort='development_pilot',cohort_cap_usd='3')
    with ThreadPoolExecutor(max_workers=8) as pool: accepted=list(pool.map(reserve,range(8)))
    assert sum(accepted)==3
    chosen=str(accepted.index(True)); call=budget.allocate(chosen,1_000_000,{'evaluation_mode':'development_pilot'})
    budget.close_panel(chosen)
    assert not reserve(99)
    assert budget.report()['liability_micro_usd']==3_000_000
    record={'call_id':call,'accrued_usd':'.01'}
    budget.settle(call,record,Decimal('.01'))
    assert budget.reserve_panel('released-room',{},990_000,cohort='development_pilot',cohort_cap_usd='3')
    assert budget.report()['cohort_budgets']==[{'id':'development_pilot','cap':3_000_000,'accrued':10_000}]


def test_pilot_estimate_does_not_use_means_and_refuses_larger_cap():
    assert pilot_estimate(route(),28)['fits']
    assert not pilot_estimate(route(),100000)['fits']
    with pytest.raises(ValueError,match='at most'): pilot_estimate(route(),1,'4')


def test_pilot_budget_rejection_before_any_transport_or_test_gold_open(tmp_path,monkeypatch,capsys):
    data,_,_,rows=source(tmp_path)
    def forbidden(*a,**k): raise AssertionError('Transport constructed before estimate passed')
    monkeypatch.setattr('delearn.evaluation.development.EvaluationClient',forbidden)
    with pytest.raises(ValueError,match='Projected pilot'):
        run_pilot(data,rows,tmp_path/'pilot',route(),tmp_path/'budget.sqlite',pilot_cap='.000001')
    assert 'pre_dispatch_estimate' in capsys.readouterr().out
    assert not (tmp_path/'budget.sqlite').exists()


def test_recorded_live_boundary_pilot_and_projection_no_gold_access(tmp_path,monkeypatch):
    data,_,_,rows=source(tmp_path)
    read_text=Path.read_text
    def guarded(path,*a,**k):
        assert not ('gold' in path.parts or path.name.startswith('test'))
        return read_text(path,*a,**k)
    monkeypatch.setattr(Path,'read_text',guarded)
    def transport(payload):
        text=payload['messages'][0]['content']
        body=({'outcome':'unknown','violated_skills':[],'task_compatibility':'undetermined','grammaticality':'undetermined','reason':'control'} if 'violated_skills' in text else
              {'grammaticality':'unknown','task_fit':'unknown','key_unique':'unknown','reason_codes':['insufficient_context'],'note':'control'})
        return {'model':'fixture-model','choices':[{'finish_reason':'stop','message':{'content':json.dumps(body)}}],
                'usage':{'prompt_tokens':100,'prompt_cache_hit_tokens':0,'completion_tokens':20}}
    monkeypatch.setattr('delearn.evaluation.transport.HTTPTransport',lambda:transport)
    r=route().model_copy(update={'capability_snapshot':{'text_chat':True},'max_input_tokens':8000})
    out=tmp_path/'pilot'
    s=run_pilot(data,rows,out,r,tmp_path/'budget.sqlite')
    assert s['physical_attempts']==28 and s['output_outcomes']=={'completed':28}
    assert s['known_actual_usd']==str(Decimal('.000054')*28)
    assert verify_artifacts(out)['status']=='completed'
    assert pl.read_parquet(out/'llm_calls.parquet')['source'].to_list()==['live']*28
    p=measured_projection(out,r,608,61)
    assert p['components']['diagnosis_baseline']['logical_requests']==730
    assert p['components']['judge']['logical_requests']==1338
    assert p['fits_total_cap']
    assert Budget(tmp_path/'budget.sqlite','40').report()['liability_micro_usd']==0


def test_rescore_reuses_saved_decisions_and_keeps_passive_outside_six_skill_scope(tmp_path,monkeypatch):
    data,items,gold,_=source(tmp_path)
    _,identity=read_inputs(data)
    old=tmp_path/'blind'; artifacts=Artifacts(old,'e2',identity,{'mode':'off'},PROTOCOL)
    predictions={'dictionary':[Prediction(example_id=g.example_id,method='dictionary',outcome=g.outcome,labels=g.labels) for g in gold]}
    summarize_e2(artifacts,items,predictions,[],draws=20)
    index=sha256(old/'artifact_index.json'); gold_path=tmp_path/'development-gold.jsonl'; save_gold(gold_path,gold)
    def forbidden(*a,**k): raise AssertionError('Saved scoring cannot dispatch inference')
    monkeypatch.setattr('delearn.evaluation.transport.HTTPTransport',forbidden)
    result=rescore(old,data,gold_path,tmp_path/'scored')
    assert sha256(old/'artifact_index.json')==index
    assert result['full']['methods']['dictionary']['attempted']==14
    assert result['six_skill_scope']['methods']['dictionary']['attempted']==12
    assert len(result['six_skill_scope']['methods']['dictionary']['classes'])==6
    assert result['passive_descriptive']['methods']['dictionary']['attempted']==2
    assert result['passive_descriptive']['inference']=='development_descriptive'
