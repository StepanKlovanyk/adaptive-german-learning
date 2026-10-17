"""Development-only rescoring and bounded route pilots; never infer test access."""
from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
import json
import numpy as np
import polars as pl

from delearn.domain.contracts import require
from delearn.generation.ledger import money
from delearn.generation.llm import Route
from delearn.repro import digest, save_json, sha256
from .io import Artifacts, check_gold_path, read_inputs, verify_artifacts
from .records import Prediction, Stage
from .runner import PROTOCOL, summarize_e2, summarize_e3
from .transport import Budget, EvaluationClient, prompt, tree_commitment


def decode_rows(path, model):
    result=[]
    for row in pl.read_parquet(path).to_dicts():
        body={k:v for k,v in row.items() if k in model.model_fields}
        for key in ('labels','features','reason','evidence'):
            if isinstance(body.get(key),str): body[key]=json.loads(body[key])
        result.append(model.model_validate(body))
    return result


def rescore(source_run: Path, data: Path, gold: Path, out: Path):
    """Read immutable saved decisions; gold cannot change predictions or calls."""
    check_gold_path(gold)
    source=verify_artifacts(source_run)
    require(source['split']=='development', 'Rescoring command is development only')
    items,identity=read_inputs(data)
    require(identity==source['source'], 'Scoring inputs differ from original predictions')
    kind=source['experiment']; require(kind in {'e2','e3'}, 'Unsupported saved experiment')
    import yaml
    previous=yaml.safe_load((source_run/'config.resolved.yaml').read_text(encoding='utf8'))
    resolved={'operation':'rescore_development','gold_sha256':sha256(gold),'panel_sha256':previous.get('panel_sha256'),
              'prediction_run_index_sha256':sha256(source_run/'artifact_index.json'),
              'prediction_code_commit':source['code_commit'],'draws':5000,'seed':424242}
    artifacts=Artifacts(out,kind,identity,resolved,PROTOCOL)
    report=None
    if (source_run/'llm_calls.parquet').exists():
        report=json.loads((source_run/'cost.json').read_text(encoding='utf8'))
        report['records']=pl.read_parquet(source_run/'llm_calls.parquet').to_dicts()
        for row in report['records']:
            for k in ('usage','raw_provider_usage','billed_components'):
                if isinstance(row.get(k),str): row[k]=json.loads(row[k])
    if kind=='e2':
        methods=defaultdict(list)
        for row in decode_rows(source_run/'predictions.parquet',Prediction): methods[row.method].append(row)
        return summarize_e2(artifacts,items,methods,json.loads((source_run/'raw_diagnoses.json').read_text(encoding='utf8')),gold_path=gold,budget_report=report,
                            panel_hash=previous.get('panel_sha256'),llm_attempted_ids=[p.example_id for p in methods.get('llm',[])])
    return summarize_e3(artifacts,items,decode_rows(source_run/'stage_results.parquet',Stage),gold_path=gold,budget_report=report)


def selection_metadata(data, gold_path, *, split='development', allow_test=False):
    """Pairing metadata only; held-out access needs an explicit caller grant."""
    from delearn.evaluation_data.records import Label
    from .io import read_gold
    items,_=read_inputs(data,split,allow_test=allow_test)
    read_gold(gold_path,[i.example_id for i in items],split=split)
    groups=defaultdict(dict)
    for line in gold_path.read_text(encoding='utf8').splitlines():
        label=Label.model_validate_json(line)
        require(label.split==split,'Selection labels differ from requested split')
        if label.variant not in {'clean','corrupted'}: continue
        require(label.variant not in groups[label.pair_id],'Duplicate selection variant')
        groups[label.pair_id][label.variant]=label
    rows=[]
    for pair_id,pair in sorted(groups.items()):
        require(set(pair)=={'clean','corrupted'},'Incomplete development pair')
        bad=pair['corrupted']
        skill=bad.merlin_broad_group if bad.source_dataset=='merlin' else bad.gold_skills[0]
        for variant in ('clean','corrupted'):
            g=pair[variant]
            rows.append({'example_id':g.example_id,'pair_id':pair_id,'skill':skill,'variant':variant,'cluster':g.source_cluster_id})
    return rows


def development_selection(data, gold_path):
    return selection_metadata(data,gold_path)


def pilot_items(items, selection, pairs_per_stratum=1):
    """Pre-output hash selection of complete development pairs, no labels/prompts."""
    require(type(pairs_per_stratum) is int and pairs_per_stratum>0, 'Positive pilot pair count')
    allowed={i.example_id:i for i in items}; pairs=defaultdict(dict)
    for row in selection:
        require(set(row)=={'example_id','pair_id','skill','variant','cluster'}, 'Unexpected selection metadata')
        require(row['example_id'] in allowed and row['variant'] in {'clean','corrupted'}, 'Pilot metadata outside development inputs')
        key=(row['skill'],row['pair_id'])
        require(row['variant'] not in pairs[key], 'Duplicate pilot variant')
        pairs[key][row['variant']]=row
    selected=[]
    for skill in sorted({s for s,_ in pairs}):
        complete=[p for (s,_),p in pairs.items() if s==skill and set(p)=={'clean','corrupted'}]
        complete.sort(key=lambda p:digest([424242,'development-pilot',skill,p['clean']['pair_id']]))
        require(bool(complete), 'Pilot stratum has no matched pairs')
        for pair in complete[:pairs_per_stratum]:
            selected.extend(allowed[pair[v]['example_id']] for v in ('clean','corrupted'))
    require(selected and len(selected)==len({i.example_id for i in selected}), 'Empty or duplicate pilot IDs')
    return selected


def distribution(values):
    values=[float(v) for v in values if v is not None]
    return {'known':len(values),'min':min(values) if values else None,'max':max(values) if values else None,
            'mean':float(np.mean(values)) if values else None,
            **{name:float(np.quantile(values,q)) if values else None for name,q in [('p50',.5),('p95',.95),('p99',.99)]}}


def pilot_estimate(route, logical_requests, cap_usd='3'):
    bound=tree_commitment(route,logical_requests)
    require(Decimal(cap_usd)<=Decimal('3') and Decimal(cap_usd)>0, 'Development pilot cap is at most USD 3')
    return {'development_only':True,'logical_requests':logical_requests,'maximum_physical_attempts':logical_requests*6,
            'full_tree_micro_usd':bound,'cap_micro_usd':money(cap_usd),'fits':bound<=money(cap_usd),
            'estimate_kind':'conservative_configured_bounds_not_measured_means'}


def run_pilot(data,selection,out,route,budget_db,*,pilot_cap='3',total_cap='40',pairs_per_stratum=1,
              spend_scope=None,spend_cap_usd=None):
    require(Decimal(total_cap)==Decimal('40'), 'Total evaluation cap must be USD 40')
    items,source=read_inputs(data)  # No split argument: this entry point cannot read tests.
    selected=pilot_items(items,selection,pairs_per_stratum)
    estimate=pilot_estimate(route,2*len(selected),pilot_cap)
    # Must be visible before any network transport is constructed or called.
    print(json.dumps({'pre_dispatch_estimate':estimate},sort_keys=True),flush=True)
    require(estimate['fits'], 'Projected pilot tree exceeds hard pilot cap; no dispatch')
    require(route.endpoint_max_attempts==1 and route.hard_output_limit and bool(route.capability_snapshot), 'Pilot needs frozen bounded single-attempt endpoint')
    artifacts=Artifacts(out,'evaluation_pilot',source,{'route':route.model_dump(mode='json'),'estimate':estimate,
        'selection_sha256':digest(selection),'selected_ids':[i.example_id for i in selected],
        'components':['diagnosis_baseline','judge'],'total_cap_usd':total_cap,
        'spend_scope':spend_scope,'spend_cap_usd':spend_cap_usd},PROTOCOL)
    plan={'ids':[i.example_id for i in selected],'route':route.model_dump(mode='json'),'estimate':estimate,
          'prompt_hashes':{i.example_id:{c:digest(prompt(c,i)[0]) for c in ('diagnosis_baseline','judge')} for i in selected}}
    save_json(out/'attempted_panel.json',plan)
    budget=Budget(budget_db,total_cap,spend_scope=spend_scope,spend_cap_usd=spend_cap_usd)
    available=budget.available(cohort='development_pilot',cohort_cap_usd=pilot_cap)
    print(json.dumps({'remaining_before_dispatch':available},sort_keys=True),flush=True)
    require(estimate['full_tree_micro_usd']<=min(available.values()), 'Pilot exceeds remaining shared budget; no dispatch')
    require(budget.reserve_panel(out.name,plan,estimate['full_tree_micro_usd'],cohort='development_pilot',cohort_cap_usd=pilot_cap), 'Total evaluation cap cannot fund pilot; no dispatch')
    client=None; terminal=[]
    try:
        client=EvaluationClient(budget,out.name,live=True)
        for item in selected:
            for component in ('diagnosis_baseline','judge'):
                try:
                    result,call_id=client.complete(item,component,route,evaluation_mode='development_pilot')
                    terminal.append({'example_id':item.example_id,'component':component,'call_id':call_id,'outcome':'completed','output':result.model_dump(mode='json')})
                except Exception as exc:
                    terminal.append({'example_id':item.example_id,'component':component,'outcome':'terminal_error','reason':type(exc).__name__})
                save_json(out/'terminal_results.json',terminal)
                save_json(out/'raw_responses.json',client.raw)
                # Unknown usage or identity drift is not an invitation to continue spending.
                current=budget.report(out.name)
                if current['unresolved_attempts'] or any(r.get('returned_model') not in {None,route.actual_model} for r in current['records']):
                    raise RuntimeError('Pilot stopped: unresolved usage or model drift')
    finally:
        budget.close_panel(out.name)
        report=budget.report(out.name); rows=report.pop('records')
        if rows: artifacts.rows('llm_calls.parquet',rows)
        save_json(out/'cost.json',report)
        summary={'scientific_evidence':False,'development_only':True,'estimate':estimate,'items':len(selected),
                 'logical_requests':2*len(selected),'terminal_results':len(terminal),'physical_attempts':len(rows),
                 'known_actual_usd':str(sum((Decimal(r['accrued_usd']) for r in rows if r.get('accrued_usd') is not None),Decimal(0))),
                 'unresolved_attempts':report['unresolved_attempts'],'global_accrued_micro_usd':report['accrued_micro_usd'],
                 'identity_counts':dict(Counter(r.get('returned_model') or '<missing>' for r in rows)),
                 'output_outcomes':dict(Counter(r['outcome'] for r in rows)),'components':{}}
        for c in ('diagnosis_baseline','judge'):
            group=[r for r in rows if r['component']==c]
            initial=[r for r in group if r['physical_attempt']==1 and r.get('repair_of') is None]
            summary['components'][c]={'physical_attempts':len(group),'logical_requests':len(selected),
                'initial_attempt_tokens':{k:distribution((r.get('usage') or {}).get(k) for r in initial) for k in ('input_total','output_total')},
                'completed_logical_requests':sum(r['outcome']=='completed' and r['component']==c for r in terminal),
                'outcomes':dict(Counter(r['outcome'] for r in group)),
                'latency_ms':distribution(r['latency_ms'] for r in group),
                **{k:distribution((r.get('usage') or {}).get(k) for r in group) for k in ('input_total','input_cached','input_uncached','output_total','output_reasoning')}}
        completed=sum(r['outcome']=='completed' for r in terminal)
        planned=2*len(selected)
        summary['logical_output_validity']={'numerator':completed,'denominator':planned,'value':completed/planned}
        summary['initial_output_validity']={'numerator':sum(r['outcome']=='completed' and r['physical_attempt']==1 and r.get('repair_of') is None for r in rows),'denominator':planned}
        summary['target_schema_validity']=.9
        summary['meets_schema_validity_target']=completed/planned>=.9
        summary['all_logical_outputs_valid']=len(terminal)==planned and completed==planned
        success=len(terminal)==2*len(selected) and not report['unresolved_attempts'] and all(r.get('returned_model')==route.actual_model for r in rows)
        save_json(out/'pilot-summary.json',summary)
        artifacts.finish({'pilot':summary},{'scientific_evidence':False,'scope':'development_route_engineering_only','no_gold_read':True},status='completed' if success else 'blocked')
    return summary


def measured_projection(pilot_run,route,panel_items,repeat_items,*,total_cap_usd='40',merlin_pilot_run=None,merlin_items=None,merlin_repeat_items=None):
    verify_artifacts(pilot_run)
    require(panel_items>0 and repeat_items>=0, 'Positive projected panel required')
    pilot=json.loads((pilot_run/'pilot-summary.json').read_text(encoding='utf8'))
    import yaml
    config=yaml.safe_load((pilot_run/'config.resolved.yaml').read_text(encoding='utf8'))
    require(Route.model_validate(config['route'])==route, 'Projection route differs from measured pilot')
    result={'kind':'development_measured_projection_not_test_selection','panel_items_assumption':panel_items,
            'repeat_items_assumption':repeat_items,'route_sha256':digest(route.model_dump(mode='json')),
            'pilot_index_sha256':sha256(pilot_run/'artifact_index.json'),'total_cap_usd':total_cap_usd,'components':{}}
    total=Decimal(0); reserve=0
    for c,requests in [('diagnosis_baseline',panel_items+2*repeat_items),('judge',2*panel_items+2*repeat_items)]:
        d=pilot['components'][c]; initial=d.get('initial_attempt_tokens',d)
        i=initial['input_total']['mean']; o=initial['output_total']['mean']
        require(i is not None and o is not None, 'Missing measured token support')
        mean=(Decimal(str(i))*Decimal(route.tariff.rates['input_uncached'])+Decimal(str(o))*Decimal(route.tariff.rates['output_total']))/1_000_000
        bound=tree_commitment(route,requests)
        result['components'][c]={'logical_requests':requests,'measured_initial_input_mean':i,'measured_initial_output_mean':o,
            'uncached_first_pass_proxy_usd':str(mean*requests),'six_attempt_mean_token_proxy_usd':str(mean*requests*6),
            'full_tree_micro_usd':bound,'maximum_physical_attempts':requests*6}
        total+=mean*requests; reserve+=bound
    remaining=money(total_cap_usd)-pilot['global_accrued_micro_usd']
    result.update(uncached_first_pass_proxy_usd=str(total),full_tree_micro_usd=reserve,
                  prior_global_accrued_micro_usd=pilot['global_accrued_micro_usd'],remaining_micro_usd=remaining,
                  fits_total_cap=reserve<=remaining,
                  caveat='Measured initial-attempt means are planning proxies, not enforceable bounds or expected retry-inclusive logical-call costs; both judge populations reserved, no cache discount assumed. Test panel counts remain unselected assumptions.')
    result['scope']='synthetic_only'
    if merlin_pilot_run is not None:
        require(merlin_items is not None and merlin_repeat_items is not None, 'Explicit MERLIN count assumptions required')
        other=measured_projection(merlin_pilot_run,route,merlin_items,merlin_repeat_items,total_cap_usd=total_cap_usd)
        result['descriptive_merlin']=other
        prior=max(result['prior_global_accrued_micro_usd'],other['prior_global_accrued_micro_usd'])
        result.update(scope='synthetic_plus_descriptive_merlin',
                      whole_first_pass_proxy_usd=str(Decimal(result['uncached_first_pass_proxy_usd'])+Decimal(other['uncached_first_pass_proxy_usd'])),
                      whole_full_tree_micro_usd=result['full_tree_micro_usd']+other['full_tree_micro_usd'],
                      prior_global_accrued_micro_usd=prior,remaining_micro_usd=money(total_cap_usd)-prior)
        result['fits_total_cap']=result['whole_full_tree_micro_usd']<=result['remaining_micro_usd']
    return result
