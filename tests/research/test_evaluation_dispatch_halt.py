"""A broken frozen model bound blocks the batch, not just one prediction."""
import json
import sqlite3

import pytest

import delearn.evaluation.cli as cli
from delearn.evaluation.adapters import SpacyBaseline
from delearn.evaluation.runner import e2_predictions, e3_stages
from delearn.evaluation.transport import Budget, DispatchHalted, EvaluationClient, FixtureTransport
from delearn.generation.models import CheckResult
from tests.integration.test_diagnosis_validation_runner import development_fixture
from tests.research.test_evaluation_resume import authored_item, authored_route, reserve, response, slot, valid_baseline, valid_judge
from tests.research.test_evaluation_batch import _batch_args, _cohorts, _forbid_live_transport, _write_plan
from tests.research.test_evaluation_transport import route as fixture_route


@pytest.mark.parametrize('experiment',['e2','e3'])
def test_unexpected_model_stops_runner_before_another_logical_claim(tmp_path,experiment):
    items,_,resources=development_fixture(); items=items[:2]
    route=authored_route(); budget=Budget(tmp_path/'budget.sqlite','1')
    component='diagnosis_baseline' if experiment=='e2' else 'judge'
    modes=('diagnosis',) if experiment=='e2' else ('normal','shadow')
    reserve(budget,'panel',route,[slot(i.example_id,component,0,m) for i in items for m in modes])
    calls=[]
    def transport(payload):
        calls.append(payload)
        body=response(valid_baseline() if experiment=='e2' else valid_judge())
        body['model']='unexpected-authored-model'
        return body
    client=EvaluationClient(budget,'panel',live=True,journal=True,transport=transport)
    class PassingCheck:
        def evaluate(self,*args,**kwargs): return CheckResult(result='pass',reason_codes=[])
    with pytest.raises(DispatchHalted,match='dispatch halted'):
        if experiment=='e2': e2_predictions(items,resources,SpacyBaseline(),client=client,route=route)
        else: e3_stages(items,resources,PassingCheck(),PassingCheck(),client,route)
    report=budget.report('panel')
    assert len(calls)==1 and report['dispatch_halted']
    assert report['records'][0]['accrued_usd'] is None
    assert report['unresolved_attempts']==1
    with sqlite3.connect(budget.path) as db:
        assert db.execute('SELECT COUNT(*) FROM logical_outcomes').fetchone()[0]==1
    restarted=Budget(budget.path,'1')
    with pytest.raises(DispatchHalted): restarted.ensure_dispatch_open()
    assert len(calls)==1


def test_missing_usage_with_the_same_bounded_model_preserves_liability_without_halt(tmp_path):
    route=authored_route(); budget=Budget(tmp_path/'budget.sqlite','1')
    items=[authored_item('first'),authored_item('second')]
    reserve(budget,'panel',route,[slot(i.example_id) for i in items])
    calls=[]
    client=EvaluationClient(budget,'panel',live=True,journal=True,
        transport=lambda payload:calls.append(payload) or response(valid_baseline(),usage=False))
    for item in items: client.complete(item,'diagnosis_baseline',route)
    report=budget.report('panel')
    assert len(calls)==2 and not report['dispatch_halted']
    assert report['unresolved_attempts']==2
    assert all(r['accrued_usd'] is None for r in report['records'])
    assert report['liability_micro_usd']>=2*route.maximum


def test_model_drift_blocks_batch_publication_and_keeps_the_raw_response(tmp_path,monkeypatch):
    _forbid_live_transport(monkeypatch)
    cohorts=_cohorts(tmp_path); route=fixture_route()
    plan,_=_write_plan(tmp_path,'e2',cohorts,route)
    calls=[]
    def transport(self,payload):
        calls.append(payload); body=response(valid_baseline()); body['model']='unexpected-authored-model'; return body
    monkeypatch.setattr(FixtureTransport,'__call__',transport)
    out=tmp_path/'batch'
    with pytest.raises(DispatchHalted): cli.execute(_batch_args('e2',plan,out))
    assert len(calls)==1
    assert not (out/'batch-completed.json').exists()
    assert not (out/'e2-alpha/completion.json').exists()
    assert not (out/'e2-beta').exists()
    assert json.loads((out/'e2-alpha/manifest.json').read_text())['status']=='blocked'
    raw=json.loads((out/'e2-alpha/raw_responses.json').read_text())
    assert len(raw)==1 and next(iter(raw.values()))['model']=='unexpected-authored-model'
