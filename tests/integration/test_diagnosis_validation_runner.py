"""Real diagnosis and cascade adapters, with handcrafted transport boundaries."""
import json
from pathlib import Path

import numpy as np
import pytest

from delearn.domain.contracts import Morph, Span
from delearn.diagnosis.resources import FrozenLexicon, EnumerationCertificate
from delearn.evaluation.adapters import Resources, SpacyBaseline
from delearn.evaluation.records import Gold
from delearn.evaluation.io import Artifacts, read_inputs, read_gold, verify_artifacts
from delearn.evaluation.runner import PROTOCOL, e2_predictions, summarize_e2, e3_stages, summarize_e3
from delearn.evaluation.independent import recompute
from delearn.evaluation_data.records import ModelInput, Fact
from delearn.evaluation.transport import Budget, EvaluationClient
from delearn.generation.checks import SpacyAnalyzer, LanguageToolCheck, RulePolicy
from delearn.repro import digest, sha256, save_json
from tests.diagnosis_cases import all_tasks
from tests.research.test_evaluation_transport import route, response


def development_fixture():
    cases=all_tasks()
    all_cells={}
    for rows in cases.values():
        for key,lexicon,*_ in rows:
            for c in lexicon._cells.values():
                assert c.cell_id not in all_cells or c==all_cells[c.cell_id]
                all_cells[c.cell_id]=c
    cells=list(all_cells.values()); manifest=digest([c.model_dump(mode='json') for c in cells])
    partial=FrozenLexicon(cells,manifest)
    enum={}
    items=[]; gold=[]
    for skill,rows in cases.items():
        key,lexicon,good,bad=rows[0]
        constraint=key.tested_constraints[0]
        scope=constraint.lookup_lemma_ids
        name=(tuple(scope),constraint.construction)
        enum[name]=EnumerationCertificate(scope_lemma_ids=scope,construction=constraint.construction,
            resource_manifest_sha256=manifest,cells_sha256=partial.inventory_hash(scope),sources=constraint.evidence_sources,
            rationale='Authored miniature test inventory only, not dictionary completeness')
        # Keep pairs together; append an identical context tail for long preflight.
        canonical=key.canonical_sentence[:-1]+' und ich bleibe heute sicher zu Hause.'
        for variant,surface,outcome,labels in [('clean',good,'correct',[]),('corrupted',bad,'incorrect',[skill])]:
            i=f'{skill}-{variant}'; start=key.gap_span.start
            candidate=canonical[:start]+surface+canonical[key.gap_span.end:]
            facts=[]
            if constraint.government_rule_id: facts.append(Fact(name='preposition',value='für',source='authored'))
            if constraint.expected_morph.auxiliary: facts.append(Fact(name='perfect_auxiliary',value=constraint.expected_morph.auxiliary,source='authored'))
            items.append(ModelInput(example_id=i,canonical_sentence=canonical,candidate_sentence=candidate,
                key_span=Span(start=start,end=start+len(good)),candidate_span=Span(start=start,end=start+len(surface)),
                key_surface=good,candidate_surface=surface,lemma_id=constraint.target_lemma_id,required_construction=constraint.construction,
                expected_form=constraint.expected_morph,fixed_context_facts=facts))
            gold.append(Gold(example_id=i,cluster=skill,dataset='synthetic',outcome=outcome,labels=labels,variant=variant,
                task_validity='valid' if outcome=='correct' else 'invalid',grammaticality='unknown',grammar_strength='unknown'))
    return items,gold,Resources(manifest_sha256=manifest,cells=cells,enumeration=list(enum.values()),note='Authored development fixture; not scientific evidence')


def save_gold(path,gold):
    path.write_text(''.join(json.dumps({'split':'development',**g.model_dump(mode='json')})+'\n' for g in gold),encoding='utf8')


def artifacts(out,kind):
    return Artifacts(out,kind,{'split':'development','seal_sha256':digest('authored_fixture')},{'mode':'fixtures'},PROTOCOL)


def test_real_diagnosis_and_tag_baseline_clustered_tables_exact_independent_recomputation(tmp_path):
    items,gold,resources=development_fixture()
    predictions,raw=e2_predictions(items,resources,SpacyBaseline())
    assert all(len(rows)==len(items) for rows in predictions.values())
    assert not any(p.outcome=='invalid_output' for p in predictions['dictionary'])
    path=tmp_path/'development-gold.jsonl'; save_gold(path,gold)
    out=tmp_path/'diagnosis'
    result=summarize_e2(artifacts(out,'e2'),items,predictions,raw,gold_path=path)
    assert result['full']['methods']['task_label_copy']['exact_accuracy']['value']<=.5
    assert result['full']['methods']['dictionary']['exact_accuracy']['value']>.5
    assert (out/'bootstrap.npz').is_file()
    assert np.load(out/'bootstrap.npz')['full_cluster_weights'].shape==(5000,7)
    assert recompute(out)['status']=='exact_agreement'
    assert verify_artifacts(out)['status']=='completed'


def test_evaluator_missing_and_invalid_outputs_remain_in_attempted_denominators(tmp_path):
    items,gold,resources=development_fixture()
    predictions,raw=e2_predictions(items,resources,SpacyBaseline())
    predictions['spacy']=predictions['spacy'][:-2]
    path=tmp_path/'development-gold.jsonl'; save_gold(path,gold)
    result=summarize_e2(artifacts(tmp_path/'failure','e2'),items,predictions,raw,gold_path=path,draws=20)
    assert result['full']['methods']['spacy']['attempted']==14
    assert result['full']['methods']['spacy']['invalid_output']==2


def test_real_normal_shadow_actual_candidates_and_axis_specific_judge(tmp_path):
    items,gold,resources=development_fixture()
    seen=[]
    def judge_transport(payload):
        text=payload['messages'][0]['content']; seen.append(text)
        return {'model':'fixture-model','choices':[{'finish_reason':'stop','message':{'content':json.dumps(dict(
            grammaticality='valid',task_fit='invalid',key_unique='yes',reason_codes=['construction'],note='Authored fixed transport, not a linguistic judge'))}}],
            'usage':{'prompt_tokens':30,'prompt_cache_hit_tokens':0,'completion_tokens':20}}
    budget=Budget(tmp_path/'budget.sqlite','3'); budget.reserve_panel('development',{},0)
    client=EvaluationClient(budget,'development',transport=judge_transport)
    lt_seen=[]
    def lt_transport(fields):
        lt_seen.append(fields['text'])
        return {'language':{'code':'de-DE'},'software':{'version':'6.6'},'matches':[]}
    lt=LanguageToolCheck(RulePolicy(frozenset({'AUTHORED_BLOCK'}),frozenset(),frozenset(),frozenset()),transport=lt_transport)
    stages=e3_stages(items,resources,SpacyAnalyzer(),lt,client,route())
    budget.close_panel('development')
    assert len(stages)==len(items)*7
    assert any(s.verdict=='not_run' for s in stages if s.mode=='normal')
    assert all(s.executed for s in stages if s.mode=='shadow')
    assert {i.candidate_sentence for i in items} <= set(lt_seen)
    for s in stages:
        if s.stage=='judge' and s.executed:
            assert s.task_verdict=='fail' and s.grammar_verdict=='pass'
    assert all('prior_verdict' not in t and 'gold_skills' not in t for t in seen)
    path=tmp_path/'development-gold.jsonl'; save_gold(path,gold)
    result=summarize_e3(artifacts(tmp_path/'validation','e3'),items,stages,gold_path=path,budget_report=budget.report())
    assert len(result['stages'])>0 and len(result['residual'])==14
    shadow_grammar=[r for r in result['stages'] if r['mode']=='shadow' and r['stage']=='judge' and r['axis']=='grammaticality']
    assert shadow_grammar[0]['metrics']['result_by_gold']['unknown']['pass']==len(items)
    assert verify_artifacts(tmp_path/'validation')['status']=='completed'


def test_llm_baseline_saved_before_gold_join_and_independent_cost_audit(tmp_path,monkeypatch):
    items,gold,resources=development_fixture()
    budget=Budget(tmp_path/'budget.sqlite','3'); budget.reserve_panel('baseline',{},0)
    client=EvaluationClient(budget,'baseline',transport=lambda payload:response())
    predictions,raw=e2_predictions(items,resources,SpacyBaseline(),client=client,route=route())
    budget.close_panel('baseline')
    assert len(predictions['llm'])==14 and all(p.outcome=='unknown' for p in predictions['llm'])
    path=tmp_path/'development-gold.jsonl'; save_gold(path,gold)
    out=tmp_path/'baseline'
    import delearn.evaluation.runner as runner
    original=runner.read_gold
    def checked(*args,**kwargs):
        assert (out/'predictions.parquet').is_file()
        return original(*args,**kwargs)
    monkeypatch.setattr(runner,'read_gold',checked)
    summarize_e2(artifacts(out,'e2'),items,predictions,raw,gold_path=path,budget_report=budget.report(),draws=40)
    result=recompute(out)
    assert result['status']=='exact_agreement' and result['cost']['status']=='exact_agreement'
    assert result['cost']['known_metered_usd']=='0'


def test_missing_shadow_results_are_errors_not_imputed_detections(tmp_path):
    items,gold,resources=development_fixture()
    path=tmp_path/'development-gold.jsonl'; save_gold(path,gold)
    result=summarize_e3(artifacts(tmp_path/'missing','e3'),items,[],gold_path=path,draws=20)
    row=next(r for r in result['stages'] if r['mode']=='shadow' and r['stage']=='judge' and r['axis']=='task_validity')
    assert row['arrivals']==14 and row['executed']==0
    assert row['metrics']['detection_recall']['value']==0
    assert row['metrics']['technical_failure_rate']['value']==1


def test_development_reader_never_opens_or_hashes_other_split_files(tmp_path,monkeypatch):
    items,_,_=development_fixture()
    data=tmp_path/'data'; (data/'inputs').mkdir(parents=True)
    path=data/'inputs/development.jsonl'; path.write_text('\n'.join(i.model_dump_json() for i in items),encoding='utf8')
    save_json(data/'development_manifest.json',{'split':'development','example_ids':[i.example_id for i in items]})
    save_json(data/'sealed_manifest.json',{'reviewer_status':'pending_independent_review','source_commit':'authored',
        'artifacts':[{'name':p.relative_to(data).as_posix(),'bytes':p.stat().st_size,'sha256':sha256(p)} for p in [path,data/'development_manifest.json']]})
    original=Path.open; opened=[]
    def guarded(self,*args,**kwargs):
        opened.append(self.as_posix()); assert 'test.jsonl' not in self.name and self.name!='labels.jsonl'
        return original(self,*args,**kwargs)
    monkeypatch.setattr(Path,'open',guarded)
    assert len(read_inputs(data)[0])==14
    with pytest.raises(ValueError,match='authorization'): read_inputs(data,'test')
    with pytest.raises(ValueError,match='mixed-split'): read_gold(data/'gold/labels.jsonl',[])


def test_gold_superset_is_only_permitted_for_explicitly_frozen_subset(tmp_path):
    items,gold,_=development_fixture()
    path=tmp_path/'development-gold.jsonl'; save_gold(path,gold)
    with pytest.raises(ValueError,match='join'): read_gold(path,[items[0].example_id])
    assert len(read_gold(path,[items[0].example_id],frozen_subset=True))==1


def test_approval_gate_rejects_before_opening_test_inputs(tmp_path):
    from delearn.evaluation.cli import authorize
    with pytest.raises(ValueError,match='approval'): authorize(tmp_path,'test',None)
    assert authorize(tmp_path,'development',None) is False


def test_source_missing_key_is_terminal_for_every_requested_id(tmp_path):
    items,_,resources=development_fixture()
    resources=resources.model_copy(update={'cells':[],'enumeration':[]})
    predictions,_=e2_predictions(items,resources,SpacyBaseline())
    assert len(predictions['dictionary'])==14
    assert all(p.outcome=='invalid_output' for p in predictions['dictionary'])
