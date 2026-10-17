"""Row-first execution; scorers see gold only after predictions are persisted."""
from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
import numpy as np

from delearn.domain.contracts import require
from delearn.generation.models import Candidate, CheckResult, construct
from delearn.generation.shadow import shadow_checks
from delearn.repro import digest, save_json
from .adapters import prepare, dictionary_prediction, copy_heuristic
from .records import Prediction, Stage, terminal, retain_attempted
from .io import read_gold
from .metrics import diagnosis_metrics, diagnosis_bootstrap, stage_metrics, acceptance_bootstrap, precision_gate
from .transport import failure_name

STAGES = ('preflight','analyzer','languagetool','judge')
PROTOCOL = {'version':'diagnosis-validation-v2', 'bootstrap_draws':5000, 'bootstrap_seed':424242,
            'diagnosis_primary_metric':'fixed_six_skill_macro_f1_passive_descriptive',
            'diagnosis_family':['dictionary_minus_spacy_six_skill','dictionary_minus_frozen_llm_six_skill'],
            'descriptive_strata':['passive_aux','all_merlin'],
            'panel_registration':'six_times_50_pairs_plus_all_realized_passive_pairs',
            'repeat_registration':'nearest_ten_percent_hamilton_stratified_hash_ties',
            'ordinary_quantiles':[.025,.975], 'family_quantiles':[.0125,.9875],
            'validation_inference':'descriptive_estimation_only',
            'low_support':'descriptive_no_confirmatory_claim', 'gold_join':'after_prediction_finalization',
            'precision_gate':'post_selection_not_independent_certification',
            'bootstrap_qualification':'conditional_on_fit_panel_clusters_and_empirical_support_not_exact_coverage'}


def e2_predictions(items, resources, spacy_baseline, *, client=None, route=None, allowed_llm_ids=None):
    ids=[i.example_id for i in items]
    methods=['dictionary','spacy','task_label_copy'] + (['llm'] if client else [])
    output={m:[] for m in methods}; raw=[]
    for item in items:
        for method in methods:
            if method=='llm' and allowed_llm_ids is not None and item.example_id not in allowed_llm_ids: continue
            checkpoint='prediction:'+method+':'+item.example_id
            journal=getattr(client,'journal',False)
            cached=client.budget.checkpoint(client.panel_id,checkpoint) if journal else None
            if cached is not None:
                output[method].append(Prediction.model_validate(cached['prediction']))
                if cached['raw'] is not None: raw.append(cached['raw'])
                continue
            started=time.perf_counter_ns(); body=None; observed=None
            try:
                if method=='dictionary': p,body=dictionary_prediction(item,resources)
                elif method=='spacy': p,body=spacy_baseline(item)
                elif method=='task_label_copy': p=copy_heuristic(item); body=p.model_dump(mode='json')
                elif allowed_llm_ids is not None and item.example_id not in allowed_llm_ids:
                    # The LLM comparison has its own attempted common panel, not
                    # artificial failures for IDs outside its frozen design.
                    continue
                else:
                    result,call=client.complete(item,'diagnosis_baseline',route)
                    p=Prediction(example_id=item.example_id,method=method,outcome=result.outcome,labels=result.violated_skills,
                                 call_id=call,actual_model=route.actual_model,raw_output_ref=call)
                    body=result.model_dump(mode='json')
                recovered=getattr(client,'recovered_latency_ms',None) if method=='llm' else None
                output[method].append(p.model_copy(update={'latency_ms':recovered if recovered is not None else (time.perf_counter_ns()-started)/1e6}))
                observed={'example_id':item.example_id,'method':method,'payload':body}
                if recovered is not None: observed['latency_source']='sum_saved_physical_attempts_after_interrupted_row_write'
                raw.append(observed)
            except Exception as exc:
                if getattr(client,'budget',None) is not None: client.budget.ensure_dispatch_open()
                output[method].append(terminal(item.example_id,method,failure_name(exc)))
            if journal:
                client.budget.checkpoint(client.panel_id,checkpoint,{'prediction':output[method][-1].model_dump(mode='json'),'raw':observed})
    for method in methods:
        attempted=[i for i in ids if method!='llm' or allowed_llm_ids is None or i in allowed_llm_ids]
        output[method]=retain_attempted(attempted,output[method],method)
    return output,raw


def summarize_e2(artifacts, items, by_method, raw, *, gold_path=None, draws=5000, budget_report=None, panel_hash=None, llm_attempted_ids=None):
    requested=[i.example_id for i in items]
    by_method={m:retain_attempted(requested if m!='llm' else (llm_attempted_ids if llm_attempted_ids is not None else requested),rows,m) for m,rows in by_method.items()}
    artifacts.rows('predictions.parquet',[p for rows in by_method.values() for p in rows])
    save_json(artifacts.path/'raw_diagnoses.json',raw)
    if budget_report:
        artifacts.rows('llm_calls.parquet',budget_report['records']) if budget_report['records'] else None
        save_json(artifacts.path/'cost.json',{k:v for k,v in budget_report.items() if k!='records'})
    audit={'attempted_ids':len(items),'prediction_counts':{m:len(r) for m,r in by_method.items()},
           'development_only':artifacts.source['split']=='development', 'scientific_evidence':False,
           'limitations':['No primitive-feature gold inferred from expected morphology.',
                          'Development is reused engineering data, not independent deployment certification.',
                          'Low-support classes remain descriptive. A complete supported family is required for a confirmatory claim.']}
    if gold_path is None:
        audit['limitations'].append('No split-scoped independent gold supplied; blind run is not scored.')
        artifacts.finish({},audit,status='blind_unscored'); return {}
    require(artifacts.predictions_finalized,'Persist predictions before gold access')
    gold=read_gold(gold_path,[i.example_id for i in items],split=artifacts.source['split'])
    metrics={}; arrays={}; paired=[]; table=[]; scored=[]
    from .panels import CONFIRMATORY_SKILLS
    common=[p.example_id for p in by_method.get('llm',[])]
    cluster_labels={g.cluster:set() for g in gold}
    for g in gold:
        if g.variant=='corrupted': cluster_labels[g.cluster].update(g.labels)
    cluster_focus={c:next(iter(labels)) for c,labels in cluster_labels.items() if len(labels)==1}
    core=[g.example_id for g in gold if g.dataset=='synthetic' and g.variant in {'clean','corrupted'} and
          (g.focus_skill or cluster_focus.get(g.cluster)) in CONFIRMATORY_SKILLS]
    passive=[g.example_id for g in gold if g.dataset=='synthetic' and g.variant in {'clean','corrupted'} and
             (g.focus_skill or cluster_focus.get(g.cluster))=='passive_aux']
    panels=[('full',[g.example_id for g in gold]),('llm_common',common),('six_skill_scope',core),
            ('six_skill_llm_common',[i for i in core if i in set(common)]),('passive_descriptive',passive)]
    for panel_name,ids in panels:
        if not ids: continue
        subset=[g for g in gold if g.example_id in set(ids)]
        methods={m:[p for p in rows if p.example_id in set(ids)] for m,rows in by_method.items() if set(ids)<={p.example_id for p in rows}}
        fixed=CONFIRMATORY_SKILLS if panel_name.startswith('six_skill') else ('passive_aux',) if panel_name=='passive_descriptive' else None
        report,distributions,weights=diagnosis_bootstrap(subset,methods,draws=draws,fixed_classes=fixed)
        arrays[panel_name+'_cluster_weights']=weights
        panel={'bootstrap':report,'methods':{},'inference':'development_descriptive' if artifacts.source['split']=='development' else 'registered_six_skill_scope' if panel_name.startswith('six_skill') else 'descriptive_only',
               'fixed_classes':list(fixed) if fixed is not None else None}
        for method,rows in methods.items():
            result=diagnosis_metrics(subset,rows,method,fixed_classes=fixed)
            panel['methods'][method]=result
            for metric,values in distributions[method].items(): arrays[panel_name+'_'+method+'_'+metric]=values
            for name,values in result['classes'].items():
                table.append({'method':method,'panel':panel_name,'dataset':subset[0].dataset,'class':name,**values,
                              'exact_accuracy':result['exact_accuracy'],'outcome_accuracy':result['outcome_accuracy'],
                              'coverage':result['decisive_coverage'],'selective_accuracy':result['selective_accuracy'],
                              'explained_away':result['explained_away_rate'],'invalid_output':result['invalid_output'],
                              'ci':report['methods'][method]['f1_'+name]})
            matched=round(result['selective_accuracy']['numerator'])
            panel['methods'][method]['development_gate']=precision_gate(matched,result['decisive_coverage']['numerator']-matched)
            if panel_name=='full':
                by_id={p.example_id:p for p in rows}
                scored.extend({'example_id':g.example_id,'method':method,'gold':g.model_dump(mode='json'),'prediction':by_id[g.example_id].model_dump(mode='json')} for g in subset)
        for row in report['contrasts']:
            row.update(panel=panel_name,panel_sha256=digest(ids),registered_panel_sha256=panel_hash)
            a=panel['methods'][row['method_a']]; b=panel['methods'][row['method_b']]
            name=row['metric']
            row['difference']=(a[name] if name=='macro_f1' else a[name]['value'])-(b[name] if name=='macro_f1' else b[name]['value'])
            paired.append(row)
        metrics[panel_name]=panel
    # Preserve blind LLM rows even when it ran only the frozen common subset.
    # This changes saved-row completeness, not any panel metric or denominator.
    written={(r['example_id'],r['method']) for r in scored}; by_gold={g.example_id:g for g in gold}
    for method,rows in by_method.items():
        for prediction in rows:
            if (prediction.example_id,method) not in written:
                scored.append({'example_id':prediction.example_id,'method':method,'gold':by_gold[prediction.example_id].model_dump(mode='json'),
                               'prediction':prediction.model_dump(mode='json')})
    artifacts.rows('scored.parquet',scored)
    metrics['family_status']={'confirmatory_claim':'not_made','reason':'registered_estimates_only_no_positive_claim' if getattr(artifacts,'resolved',{}).get('accepted_split_authorization') else 'development_or_unaccepted_test_panel',
                              'registered_contrasts':PROTOCOL['diagnosis_family'], 'llm_comparison':'not_run' if not by_method.get('llm') else 'attempted'}
    artifacts.table('diagnosis',table)
    artifacts.table('diagnosis_paired',paired)
    data_counts=Counter((g.dataset,g.variant,tuple(g.labels)) for g in gold)
    artifacts.table('diagnosis_data',[{'dataset':d,'variant':v,'labels':list(k),'n':n,'clusters':len({g.cluster for g in gold})} for (d,v,k),n in sorted(data_counts.items())])
    articles=[]
    for panel,p in metrics.items():
        if not isinstance(p,dict) or 'methods' not in p: continue
        for method,result in p['methods'].items():
            articles.extend({'panel':panel,'method':method,'group':k,**v} for k,v in result['article_split'].items())
    artifacts.table('article_split',articles)
    artifacts.finish(metrics,audit,arrays=arrays)
    return metrics


class JudgeBridge:
    revision='evaluation-portable-judge-v1'
    def __init__(self,item,client,route):
        self.item,self.client,self.route=item,client,route
        self.mode='normal'
    def evaluate(self,target,key,job_id,owner,candidate_number,**options):
        require(options['candidate_sentence']==self.item.candidate_sentence and options['candidate_span']==self.item.candidate_span,'Actual judge candidate changed')
        result,call_id=self.client.complete(self.item,'judge',self.route,evaluation_mode=self.mode)
        invalid=result.grammaticality=='invalid' or result.task_fit=='invalid' or result.key_unique=='no'
        passed=result.grammaticality=='valid' and result.task_fit=='valid' and result.key_unique=='yes'
        return CheckResult(result='pass' if passed else 'fail' if invalid else 'abstain',reason_codes=result.reason_codes,
                           evidence=result.model_dump(mode='json'),call_id=call_id,model_identity=self.route.actual_model)


def stage_row(item,mode,name,result,latency,*,executed=True):
    overall=result.result
    if name=='judge' and overall!='error':
        mapping={'valid':'pass','invalid':'fail','unknown':'abstain'}
        task=mapping[result.evidence['task_fit']]; grammar=mapping[result.evidence['grammaticality']]
    elif name=='preflight':
        task=overall; grammar='error' if overall=='error' else 'abstain'
    else:
        # These are observed gate decisions evaluated against two independent
        # gold axes, not certificates that the stage tests both kinds of truth.
        # Never manufacture an axis abstention from an actual pass/fail.
        task=grammar=overall
    return Stage(example_id=item.example_id,mode=mode,stage=name,arrived=True,executed=executed,verdict=overall,
                 task_verdict=task,grammar_verdict=grammar,reason=result.reason_codes,latency_ms=latency,call_id=result.call_id,evidence=result.evidence)


def skipped(item,mode,name):
    return Stage(example_id=item.example_id,mode=mode,stage=name,arrived=False,executed=False,verdict='not_run',
                 task_verdict='not_run',grammar_verdict='not_run',reason=['short_circuit'],latency_ms=0)


def e3_stages(items,resources,analyzer,languagetool,client,route):
    output=[]
    def observed(item,mode,name,action):
        checkpoint='check:'+item.example_id+':'+mode+':'+name
        journal=getattr(client,'journal',False)
        cached=client.budget.checkpoint(client.panel_id,checkpoint) if journal else None
        if cached is not None: return CheckResult.model_validate(cached['result']),cached['latency_ms']
        started=time.perf_counter_ns()
        try: result=CheckResult.model_validate_json(action().model_dump_json())
        except Exception as exc:
            if getattr(client,'budget',None) is not None: client.budget.ensure_dispatch_open()
            result=CheckResult(result='error',reason_codes=['technical_'+failure_name(exc)])
        recovered=getattr(client,'recovered_latency_ms',None) if name=='judge' and result.call_id else None
        latency=recovered if recovered is not None else (time.perf_counter_ns()-started)/1e6
        if journal: client.budget.checkpoint(client.panel_id,checkpoint,{'result':result.model_dump(mode='json'),'latency_ms':latency,
            'latency_source':'sum_saved_physical_attempts_after_interrupted_row_write' if recovered is not None else 'original_stage_wall_time'})
        return result,latency
    for item in items:
        try: key,lexicon,target=prepare(item,resources)
        except Exception as exc:
            output.append(stage_row(item,'normal','preflight',CheckResult(result='error',reason_codes=['input_contract_'+type(exc).__name__]),0,executed=False))
            output.extend(skipped(item,'normal',name) for name in STAGES[1:])
            output.extend(stage_row(item,'shadow',name,CheckResult(result='error',reason_codes=['input_contract_'+type(exc).__name__]),0,executed=False) for name in STAGES[1:])
            continue
        judge=JudgeBridge(item,client,route)
        # Production preflight construction on the actual candidate; the original
        # authoritative key remains unchanged for all linguistic shadow checks.
        def preflight():
            try:
                candidate=Candidate(sentence=item.candidate_sentence,source_kind='curated_fixture',sources=target.cells[0].sources,cluster_id='evaluation')
                built,_=construct(target,candidate,item.example_id,0)
                require(built.answer_key.gap_span==item.candidate_span,'Preflight found another occurrence')
                return CheckResult(result='pass',reason_codes=[])
            except ValueError: return CheckResult(result='fail',reason_codes=['contract_preflight_failed'])
        result,latency=observed(item,'normal','preflight',preflight)
        output.append(stage_row(item,'normal','preflight',result,latency))
        active=result.result=='pass'
        options={'candidate_sentence':item.candidate_sentence,'candidate_span':item.candidate_span}
        for name,checker in [('analyzer',analyzer),('languagetool',languagetool),('judge',judge)]:
            if not active: output.append(skipped(item,'normal',name)); continue
            result,latency=observed(item,'normal',name,lambda:checker.evaluate(target,key,'evaluation','evaluation',1,**options) if name=='judge' else checker.evaluate(target,key,**options))
            output.append(stage_row(item,'normal',name,result,latency))
            active=result.result=='pass'
        # Use the production read-only shadow adapter, including its error policy.
        judge.mode='shadow'
        measured={}
        class Timed:
            def __init__(self,name,checker): self.name,self.checker=name,checker
            def evaluate(self,*args,**kwargs):
                result,latency=observed(item,'shadow',self.name,lambda:self.checker.evaluate(*args,**kwargs))
                measured[self.name]=latency
                return result
        results=shadow_checks(target,key,item.candidate_sentence,item.candidate_span,
            Timed('analyzer',analyzer),Timed('languagetool',languagetool),Timed('judge',judge),
            job_id='evaluation',owner='evaluation',candidate_number=1)
        output.extend(stage_row(item,'shadow',name,result,measured.get(name,0)) for name,result in results.items())
    return output


def summarize_e3(artifacts,items,stages,*,gold_path=None,draws=5000,budget_report=None):
    expected={(i.example_id,mode,name) for i in items for mode in ('normal','shadow') for name in (STAGES if mode=='normal' else STAGES[1:])}
    found={(s.example_id,s.mode,s.stage):s for s in stages}
    require(len(found)==len(stages) and set(found)<=expected,'Duplicate or unexpected stage result')
    for example_id,mode,name in sorted(expected-set(found)):
        found[(example_id,mode,name)]=Stage(example_id=example_id,mode=mode,stage=name,arrived=True,executed=False,
            verdict='error',task_verdict='error',grammar_verdict='error',reason=['missing_planned_stage_result'],latency_ms=0)
    stages=list(found.values())
    artifacts.rows('stage_results.parquet',stages)
    audit={'attempted_ids':len(items),'stage_rows':len(stages),'scientific_evidence':False,
           'limitations':['No admission publication: read-only evaluation.',
             'Preflight is separate from the adapter-only three-linguistic-stage shadow result.',
             'Analyzer and LanguageTool gate verdicts are scored against each gold axis, not promoted to gold certificates; judge output axes are separate.',
             'Corpus-silver is not independent grammatical-valid gold.',
             'No binomial certification from correlated variants or unknown gold.',
             'All comparisons are exploratory; percentile intervals are approximate and support-conditional.']}
    if budget_report:
        if budget_report['records']: artifacts.rows('llm_calls.parquet',budget_report['records'])
        save_json(artifacts.path/'cost.json',{k:v for k,v in budget_report.items() if k!='records'})
    if gold_path is None:
        audit['limitations'].append('Missing split-scoped gold; blind execution only.')
        artifacts.finish({},audit,status='blind_unscored'); return {}
    gold=read_gold(gold_path,[i.example_id for i in items],split=artifacts.source['split'],frozen_subset=artifacts.resolved.get('panel_sha256') is not None)
    by_key={(s.example_id,s.mode,s.stage):s for s in stages}
    require(len(by_key)==len(stages),'Duplicate stage result')
    gold_by_id={g.example_id:g.model_dump(mode='json') for g in gold}
    artifacts.rows('scored_stages.parquet',[{'example_id':s.example_id,'stage_result':s.model_dump(mode='json'),
        'gold':gold_by_id[s.example_id]} for s in stages])
    from .metrics import cluster_weights
    _,weights=cluster_weights(gold,draws)
    table=[]; residual=[]; metrics={}; arrays={'cluster_weights':weights}; acceptance={}
    for mode in ('normal','shadow'):
        names=STAGES if mode=='normal' else STAGES[1:]
        for name in names:
            rows=[by_key[(g.example_id,mode,name)] for g in gold]
            arrival=[i for i,s in enumerate(rows) if s.arrived]
            for axis in ('task_validity','grammaticality'):
                strata=sorted({g.grammar_strength for g in gold}) if axis=='grammaticality' else ['local_task_constraint']
                for strength in strata:
                    ix=[i for i in arrival if axis=='task_validity' or gold[i].grammar_strength==strength]
                    labels=[getattr(gold[i],axis) for i in ix]
                    verdicts=[rows[i].task_verdict if axis=='task_validity' else rows[i].grammar_verdict for i in ix]
                    # Corpus-silver remains explicitly separate, never pooled below.
                    result=stage_metrics(labels,verdicts,[rows[i].verdict=='pass' for i in ix])
                    from .uncertainty import stage_intervals
                    result['uncertainty']=stage_intervals(gold,rows,axis,strength,draws=draws)
                    table.append({'mode':mode,'stage':name,'view':'conditional_arrivals' if mode=='normal' else 'standalone',
                                  'axis':axis,'strength':strength,'arrivals':len(arrival),'executed':sum(rows[i].executed for i in ix),
                                  'not_run':sum(s.verdict=='not_run' for s in rows),'metrics':result})
        # Prefix cumulative admissions use the original attempted denominator.
        for end,name in enumerate(names):
            accepted=[all(by_key[(g.example_id,mode,n)].verdict=='pass' for n in names[:end+1]) for g in gold]
            label=mode+'_'+name
            acceptance[label]=accepted
            for axis in ('task_validity','grammaticality'):
                labels=[getattr(g,axis) if axis!='grammaticality' or g.grammar_strength!='corpus_silver' else 'unknown' for g in gold]
                # Cumulative linguistic detection is not "not admitted": only an
                # actual axis fail at a reached stage asserts an error.
                verdicts=[]
                for g in gold:
                    prefix=[by_key[(g.example_id,mode,n)] for n in names[:end+1]]
                    vals=[s.task_verdict if axis=='task_validity' else s.grammar_verdict for s in prefix if s.arrived and not (axis=='grammaticality' and s.stage=='preflight')]
                    verdicts.append('fail' if 'fail' in vals else 'error' if 'error' in vals else 'pass' if vals and all(v=='pass' for v in vals) else 'abstain')
                result=stage_metrics(labels,verdicts,accepted)
                residual.append({'profile':label,'axis':axis,'strength':'independent_known_plus_unknown',**result})
    for axis in ('task_validity','grammaticality'):
        report,dist=acceptance_bootstrap(gold,acceptance,axis,draws=draws)
        metrics[axis]=report
        for method,values in dist.items():
            for name,v in values.items(): arrays[axis+'_'+method+'_'+name]=v
    metrics.update(stages=table,residual=residual)
    artifacts.table('validation_stages',table)
    artifacts.table('validation_residual',residual)
    calls=budget_report['records'] if budget_report else []
    from decimal import Decimal
    cost_rows=[]
    for mode in ('normal','shadow'):
        records=[c for c in calls if c.get('evaluation_mode')==mode]
        unknown=sum(c.get('accrued_usd') is None for c in records)
        cost=sum((Decimal(c['accrued_usd']) for c in records if c.get('accrued_usd') is not None),Decimal(0))
        accepted=sum(acceptance[mode+'_judge'])
        elapsed=[s.latency_ms for s in stages if s.mode==mode and s.executed]
        token_totals={}
        for name in ('input_total','output_total','output_reasoning'):
            known=[c.get('usage',{}).get(name) for c in records if c.get('usage') is not None]
            token_totals[name]={'known_sum':sum(v for v in known if v is not None),'unknown_calls':len(records)-sum(v is not None for v in known)}
        cost_rows.append({'population':'all_attempted_candidates_including_failed_targets','candidates':len(items),'mode':mode,
            'stage_arrivals':{n:sum(s.arrived for s in stages if s.mode==mode and s.stage==n) for n in STAGES},
            'accepted_candidates':accepted,'attempts':len(records),'known_cash_usd':str(cost),'unresolved_attempts':unknown,
            'tokens':token_totals,'cost_per_admitted_candidate_usd':str(cost/accepted) if accepted and not unknown else None,
            'cost_per_admitted_reason':None if accepted and not unknown else 'no_admissions_or_unresolved_usage',
            'latency_p50_ms':float(np.quantile(elapsed,.5)) if elapsed else None,'latency_p95_ms':float(np.quantile(elapsed,.95)) if elapsed else None,
            'cost_per_ready':None,'cost_per_ready_reason':'evaluation_does_not_publish_ready_revisions'})
    metrics['cost']=cost_rows
    artifacts.table('validation_cost',cost_rows)
    artifacts.finish(metrics,audit,arrays=arrays)
    return metrics
