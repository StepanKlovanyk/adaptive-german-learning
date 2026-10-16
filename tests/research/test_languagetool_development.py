"""Real-endpoint capture is explicit; policy replay is saved-only and split-bound."""
import json
from pathlib import Path

import polars as pl
import pytest

from delearn.evaluation.languagetool_development import run
from delearn.evaluation.io import verify_artifacts
from delearn.repro import save_json
from tests.research.test_development_protocol import source
from tests.integration.test_diagnosis_validation_runner import development_fixture, save_gold


def test_local_lt_capture_and_policy_replay_keep_all_development_ids(tmp_path,monkeypatch):
    data,items,gold,_=source(tmp_path)
    _,_,resources=development_fixture()
    resource_path=tmp_path/'resources.json'; save_json(resource_path,resources.model_dump(mode='json'))
    gold_path=tmp_path/'development-gold.jsonl'; save_gold(gold_path,gold)
    policy=tmp_path/'policy.json'
    save_json(policy,{'blocking_rules':['GRAMMAR_RULE'],'blocking_categories':[],
        'nonblocking_rules':[],'nonblocking_categories':['STYLE'],'server_version':'6.6'})
    calls=[]
    def request(self,text):
        if self.transport:
            return self.transport({'text':text,'language':'de-DE','enabledOnly':'false'})
        calls.append(text)
        return {'software':{'version':'6.6'},'language':{'code':'de-DE'},'matches':[
            {'rule':{'id':'STYLE_RULE','category':{'id':'STYLE'}},'offset':0,'length':1}]}
    monkeypatch.setattr('delearn.generation.checks.LanguageToolCheck._request',request)
    original=tmp_path/'capture'
    report=run(data,resource_path,policy,gold_path,original,base_url='http://127.0.0.1:8081',draws=20)
    assert len(calls)==len(items)==14 and report['outcomes']=={'pass':14}
    assert verify_artifacts(original)['status']=='completed'
    assert pl.read_parquet(original/'stage_results.parquet').height==14
    def forbidden(self,text):
        if self.transport:
            return self.transport({'text':text,'language':'de-DE','enabledOnly':'false'})
        raise AssertionError('Replay attempted a server call')
    monkeypatch.setattr('delearn.generation.checks.LanguageToolCheck._request',forbidden)
    save_json(policy,{'blocking_rules':['STYLE_RULE'],'blocking_categories':[],
        'nonblocking_rules':[],'nonblocking_categories':[],'server_version':'6.6'})
    replay=tmp_path/'replay'
    changed=run(data,resource_path,policy,gold_path,replay,from_run=original,draws=20)
    assert changed['outcomes']=={'fail':14}
    assert changed['attempted']==report['attempted']
    assert all(r['source']=='replay' for r in json.loads((replay/'requests.json').read_text()))
    assert json.loads((original/'responses.json').read_text())==json.loads((replay/'responses.json').read_text())


@pytest.mark.parametrize('category,expected', [('GRAMMAR','fail'),('TYPOS','fail'),('CASING','fail'),
    ('STYLE','pass'),('TYPOGRAPHY','pass'),('EMPFOHLENE_RECHTSCHREIBUNG','pass'),('UNSEEN_CATEGORY','abstain')])
def test_repository_lt_policy_freeze_and_unclassified_match(category,expected):
    from delearn.generation.checks import LanguageToolCheck, RulePolicy
    from delearn.evaluation.adapters import prepare
    items,_,resources=development_fixture()
    item=items[0]
    key,_,target=prepare(item,resources)
    config=json.loads(Path('configs/languagetool-6.6.json').read_text())
    policy=RulePolicy(**{k:frozenset(v) if k!='server_version' else v for k,v in config.items()})
    checker=LanguageToolCheck(policy,transport=lambda fields: {'software':{'version':'6.6'},
        'language':{'code':'de-DE'},'matches':[{'rule':{'id':'RULE','category':{'id':category}},'offset':0,'length':1}]})
    result=checker.evaluate(target,key,candidate_sentence=item.candidate_sentence,candidate_span=item.candidate_span)
    assert result.result==expected


def test_lt_study_rejects_forbidden_gold_before_hashing_or_endpoint(tmp_path,monkeypatch):
    def forbidden(*a,**k): raise AssertionError('Forbidden path accessed')
    monkeypatch.setattr(Path,'read_text',forbidden)
    with pytest.raises(ValueError,match='test-named'):
        run(tmp_path,tmp_path/'resources',tmp_path/'policy',tmp_path/'test.jsonl',tmp_path/'out',base_url='http://127.0.0.1:8081')
