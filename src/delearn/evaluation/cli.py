"""Explicit development/authorized-test commands. No implicit acquisition or LLM use."""
from __future__ import annotations

import argparse
import json
from decimal import Decimal
from pathlib import Path

from delearn.domain.contracts import require
from delearn.generation.checks import SpacyAnalyzer, LanguageToolCheck, RulePolicy
from delearn.generation.llm import Route
from delearn.repro import sha256, digest, save_json
from .adapters import Resources, SpacyBaseline, import_cells
from .io import read_inputs, Artifacts, check_gold_path, verify_artifacts, publish_json
from .panels import choose_panel, verify_panel
from .transport import Budget, EvaluationClient, FixtureTransport, tree_commitment, projection, prompt, failure_name
from .runner import PROTOCOL, e2_predictions, summarize_e2, e3_stages, summarize_e3


def register(sub):
    for name in ('e2','e3'):
        commands=sub.add_parser(name).add_subparsers(dest='operation',required=True)
        run=commands.add_parser('run')
        run.add_argument('--data',type=Path,required=True)
        run.add_argument('--resources',type=Path,required=True)
        run.add_argument('--gold',type=Path)
        run.add_argument('--out',type=Path,required=True)
        run.add_argument('--split',choices=['development','test','lemma_template_stress'],default='development')
        run.add_argument('--approval',type=Path)
        run.add_argument('--config',type=Path)
        run.add_argument('--panel',type=Path)
        run.add_argument('--mode',choices=['off','fixtures','live'],default='off')
        run.add_argument('--fixture-dir',type=Path)
        run.add_argument('--languagetool-fixtures',type=Path)
        run.add_argument('--budget-db',type=Path)
        if name=='e3': run.add_argument('--languagetool-live',action='store_true',help='Explicit local server use, including with fixture LLM responses')
        batch=commands.add_parser('batch',help='One frozen multi-cohort command with ledger-only technical resume')
        batch.add_argument('--plan',type=Path,required=True)
        batch.add_argument('--out',type=Path,required=True)
        batch.add_argument('--resume',action='store_true')
        batch.add_argument('--estimate-only',action='store_true')
        for action in ('verify','recompute','figures'):
            command=commands.add_parser(action); command.add_argument('--out',type=Path,required=True)
    commands=sub.add_parser('evaluation').add_subparsers(dest='operation',required=True)
    for action in ('figures','audit-calls'):
        command=commands.add_parser(action); command.add_argument('--out',type=Path,required=True)
    fp=commands.add_parser('false-positives',help='Post-hoc descriptive diagnostics from verified saved E2 rows; no inference')
    fp.add_argument('--out',type=Path,required=True,help='Existing E2 run directory (read only)')
    fp.add_argument('--scope',choices=['full','llm_common','six_skill_llm_common'],default='full')
    hybrid=commands.add_parser('hybrid',help='Secondary dictionary-first analysis of verified saved E2 rows; no inference')
    hybrid.add_argument('--out',type=Path,required=True,help='Existing E2 run directory (read only); JSON goes to stdout')
    hybrid.add_argument('--scope',choices=['full','llm_common','six_skill_llm_common','six_skill_scope'],default='full')
    anchor=commands.add_parser('ledger-anchor',help='Bind a frozen batch to existing physical-attempt history')
    anchor.add_argument('--budget-db',type=Path,required=True)
    anchor.add_argument('--out',type=Path,required=True)
    lt=commands.add_parser('languagetool-development')
    for name in ('data','resources','policy','gold','out'):
        lt.add_argument('--'+name,type=Path,required=True)
    source=lt.add_mutually_exclusive_group(required=True)
    source.add_argument('--url',help='Real local LanguageTool base URL')
    source.add_argument('--from-run',type=Path,help='Verified saved real-response development run')
    resources=commands.add_parser('resources')
    resources.add_argument('--data',type=Path,required=True)
    resources.add_argument('--kaikki',type=Path,required=True)
    resources.add_argument('--out',type=Path,required=True)
    resources.add_argument('--split',choices=['development','test','lemma_template_stress'],default='development')
    resources.add_argument('--approval',type=Path)
    panel=commands.add_parser('choose-panel')
    panel.add_argument('--selection',type=Path,required=True)
    panel.add_argument('--config',type=Path,required=True)
    panel.add_argument('--out',type=Path,required=True)
    panel.add_argument('--dataset',choices=['synthetic','merlin'],default='synthetic')
    selection=commands.add_parser('development-selection')
    selection.add_argument('--data',type=Path,required=True)
    selection.add_argument('--gold',type=Path,required=True)
    selection.add_argument('--out',type=Path,required=True)
    selection=commands.add_parser('selection')
    selection.add_argument('--data',type=Path,required=True)
    selection.add_argument('--gold',type=Path,required=True)
    selection.add_argument('--out',type=Path,required=True)
    selection.add_argument('--split',choices=['development','test'],default='development')
    selection.add_argument('--approval',type=Path)
    pilot=commands.add_parser('pilot')
    pilot.add_argument('--data',type=Path,required=True)
    pilot.add_argument('--selection',type=Path,required=True)
    pilot.add_argument('--config',type=Path,required=True)
    pilot.add_argument('--budget-db',type=Path,required=True)
    pilot.add_argument('--out',type=Path,required=True)
    pilot.add_argument('--pilot-cap-usd',default='3')
    pilot.add_argument('--spend-scope',help='Shared physical-spend scope for this bounded pilot round')
    pilot.add_argument('--spend-cap-usd',help='Atomic physical-spend ceiling, including unresolved liabilities')
    pilot.add_argument('--pairs-per-stratum',type=int,default=1)
    rescore=commands.add_parser('score-development')
    rescore.add_argument('--from-run',type=Path,required=True)
    rescore.add_argument('--data',type=Path,required=True)
    rescore.add_argument('--gold',type=Path,required=True)
    rescore.add_argument('--out',type=Path,required=True)
    projection_parser=commands.add_parser('cost-projection')
    projection_parser.add_argument('--out',type=Path,required=True)
    projection_parser.add_argument('--pilot-run',type=Path)
    projection_parser.add_argument('--config',type=Path)
    projection_parser.add_argument('--panel-items',type=int,required=True)
    projection_parser.add_argument('--repeat-items',type=int,required=True)
    projection_parser.add_argument('--merlin-pilot-run',type=Path)
    projection_parser.add_argument('--merlin-items',type=int)
    projection_parser.add_argument('--merlin-repeat-items',type=int)


def load(path): return json.loads(path.read_text(encoding='utf8'))


def authorize(data,split,approval_path):
    if split=='development': return False
    require(approval_path is not None,'Test access requires an explicit independent-review approval artifact')
    approval=load(approval_path)
    evidence=approval.get('review_evidence_sha256','')
    require(approval.get('accepted') is True and approval.get('split')==split and
            approval.get('seal_sha256')==sha256(data/'sealed_manifest.json') and len(evidence)==64 and
            all(c in '0123456789abcdef' for c in evidence),'Approval does not bind this accepted split/seal')
    return True


def execution_plan(args, items, source, cfg, route, panel, inventory, commit):
    allowed=set(panel['example_ids']) if panel else None
    ids=[i.example_id for i in items if args.command=='e3' or allowed is None or i.example_id in allowed]
    repeats=panel['repeat_ids'] if panel else []
    component='judge' if args.command=='e3' else 'diagnosis_baseline'
    modes=('normal','shadow') if args.command=='e3' else ('diagnosis',)
    slots=[{'example_id':i,'component':component,'replicate':0,'evaluation_mode':m} for i in ids for m in modes]
    slots.extend({'example_id':i,'component':component,'replicate':r,'evaluation_mode':'diagnosis'} for r in (1,2) for i in repeats)
    amount=tree_commitment(route,len(slots),live=args.mode=='live')
    return {'experiment':args.command,'ids':ids,'route':route.model_dump(mode='json'),'requests':len(slots),'maximum_physical_attempts':6*len(slots),
            'prompt_hashes':{i.example_id:digest(prompt(component,i)[0]) for i in items if i.example_id in set(ids)},
            'repeat_ids':repeats,'logical_slots':slots,'commitment_micro_usd':amount,
            'per_logical_commitment_micro_usd':tree_commitment(route,1,live=args.mode=='live'),
            'source':source,'resources_sha256':sha256(args.resources),'gold_sha256':sha256(args.gold) if args.gold else None,
            'approval_sha256':sha256(args.approval) if args.approval else None,
            'configuration_sha256':digest(cfg),'protocol_sha256':digest(PROTOCOL),'source_inventory_sha256':digest(inventory),
            'code_commit':commit,'transport_source':args.mode}


def execute(args):
    if args.command in {'e2','e3'} and args.operation=='batch':
        from .batch import run
        return run(args)
    if args.command=='evaluation':
        if args.operation=='ledger-anchor':
            from .batch import make_ledger_anchor
            require(args.budget_db.is_file() and args.budget_db.stat().st_size>0,'Existing shared ledger required')
            require(not args.out.exists(),'Frozen ledger anchor cannot be overwritten')
            save_json(args.out,make_ledger_anchor(Budget(args.budget_db,'40')))
        elif args.operation=='languagetool-development':
            from .languagetool_development import run
            run(args.data,args.resources,args.policy,args.gold,args.out,base_url=args.url,from_run=args.from_run)
        elif args.operation=='figures':
            from .figures import render
            render(args.out)
        elif args.operation=='audit-calls':
            from .independent import recompute_cost
            verify_artifacts(args.out)
            print(json.dumps(recompute_cost(args.out),sort_keys=True))
        elif args.operation=='false-positives':
            from .false_positives import summarize
            print(json.dumps(summarize(args.out,scope=args.scope),sort_keys=True))
        elif args.operation=='hybrid':
            from .hybrid import summarize
            print(json.dumps(summarize(args.out,scope=args.scope),sort_keys=True,allow_nan=False))
        elif args.operation=='resources':
            allowed=authorize(args.data,args.split,args.approval)
            items,_=read_inputs(args.data,args.split,allow_test=allowed)
            import_cells(args.kaikki,items,args.out)
        elif args.operation=='choose-panel':
            from delearn.generation.ledger import money
            cfg=load(args.config)
            routes={k:Route.model_validate(v) for k,v in cfg['compared_routes'].items()}
            require(not args.out.exists(),'Frozen panel cannot be overwritten')
            save_json(args.out,choose_panel(load(args.selection),routes,cap_micro_usd=money(cfg['cap_usd']),dataset=args.dataset))
        elif args.operation=='development-selection':
            from .development import development_selection
            require(not args.out.exists(),'Selection export cannot be overwritten')
            save_json(args.out,development_selection(args.data,args.gold))
        elif args.operation=='selection':
            from .development import selection_metadata
            allowed=authorize(args.data,args.split,args.approval)
            require(not args.out.exists(),'Selection export cannot be overwritten')
            save_json(args.out,selection_metadata(args.data,args.gold,split=args.split,allow_test=allowed))
        elif args.operation=='score-development':
            from .development import rescore
            rescore(args.from_run,args.data,args.gold,args.out)
        elif args.operation=='pilot':
            from .development import run_pilot
            cfg=load(args.config)
            require(cfg.get('endpoint_retries_disabled') is True,'Pilot requires endpoint retries disabled')
            require(Decimal(str(cfg.get('cap_usd','40')))==Decimal('40'),'Total evaluation budget must be USD 40')
            run_pilot(args.data,load(args.selection),args.out,Route.model_validate(cfg['route']),args.budget_db,
                      pilot_cap=args.pilot_cap_usd,total_cap='40',pairs_per_stratum=args.pairs_per_stratum,
                      spend_scope=args.spend_scope,spend_cap_usd=args.spend_cap_usd)
        elif args.pilot_run:
            from .development import measured_projection
            require(args.config is not None,'Measured projection requires frozen route config')
            save_json(args.out,measured_projection(args.pilot_run,Route.model_validate(load(args.config)['route']),args.panel_items,args.repeat_items,
                      merlin_pilot_run=args.merlin_pilot_run,merlin_items=args.merlin_items,merlin_repeat_items=args.merlin_repeat_items))
        else: save_json(args.out,projection(args.panel_items,args.repeat_items))
        return
    if args.operation=='verify':
        print(json.dumps(verify_artifacts(args.out),sort_keys=True)); return
    if args.operation=='recompute':
        from .independent import recompute
        print(json.dumps(recompute(args.out),sort_keys=True)); return
    if args.operation=='figures':
        from .figures import render
        render(args.out); return
    allow_test=authorize(args.data,args.split,args.approval)
    if args.gold is not None: check_gold_path(args.gold,split=args.split)
    if allow_test: require(args.gold is not None,'Scientific test requires separately exported split-scoped gold')
    items,source=read_inputs(args.data,args.split,allow_test=allow_test)
    resources=Resources.model_validate(load(args.resources))
    cfg=load(args.config) if args.config else {}
    route=Route.model_validate(cfg['route']) if 'route' in cfg else None
    if route:
        require(not route.actual_model.startswith('configure-') and route.tariff.snapshot_id!='illustrative-not-a-provider-quote','Replace route/tariff placeholders')
    panel=load(args.panel) if args.panel else None
    allowed=None
    if panel:
        verify_panel(panel); allowed=set(panel['example_ids'])
        require(allowed <= {i.example_id for i in items},'Panel outside requested split')
        require(route is not None and route.model_dump(mode='json') in panel['route_snapshots'].values(),'Route differs from frozen panel')
    if args.mode=='live':
        require(Decimal(str(cfg.get('cap_usd','40')))<=Decimal('40'),'Total evaluation cap cannot exceed USD 40')
        require(route is not None and panel is not None,'Live evaluation requires a frozen full panel and route')
        require(len(panel['route_snapshots'])==1,'This command runs one frozen primary route; multi-route dispatch is not required by this protocol')
        require(args.budget_db is not None,'All live components must share one explicit budget database')
        # Freeze prompt bytes, tariff, repeat subset and route snapshots before calls.
        require(bool(route.capability_snapshot),'Live route requires frozen endpoint capabilities')
        require(cfg.get('endpoint_retries_disabled') is True,'Endpoint physical retries must be disabled')
    if args.command=='e3':
        require((args.languagetool_fixtures is not None)!=bool(args.languagetool_live),'Choose exactly one explicit LanguageTool source')
    if args.command=='e3' and panel: items=[i for i in items if i.example_id in allowed]
    resolved={'mode':args.mode,'split':args.split,'draws':5000,'seed':424242,
              'resources_sha256':sha256(args.resources),'configuration':cfg,
              'panel_sha256':panel['panel_sha256'] if panel else None,
              'gold_sha256':sha256(args.gold) if args.gold else None,
              'accepted_split_authorization':allow_test,'approval_sha256':sha256(args.approval) if args.approval else None}
    artifacts=Artifacts(args.out,args.command,source,resolved,PROTOCOL)
    client=budget=None
    panel_id=getattr(args,'ledger_panel_id',args.out.name)
    if args.mode!='off':
        require(route is not None,'Route configuration required')
        require(args.mode!='fixtures' or args.fixture_dir is not None,'Exact transport fixtures required')
        budget=Budget(args.budget_db or args.out/'budget.sqlite',cfg.get('cap_usd','40.00'))
        frozen=execution_plan(args,items,source,cfg,route,panel,artifacts.inventory,artifacts.commit)
        ids=frozen['ids']; commitment=frozen['commitment_micro_usd']
        save_json(args.out/'attempted_panel.json',frozen)
        funded=budget.verify_reserved(panel_id,frozen) if getattr(args,'pre_funded',False) else budget.reserve_panel(panel_id,frozen,commitment)
        if not funded:
            save_json(args.out/'terminal_results.json',[{'example_id':i,'terminal_error':'full_attempt_tree_exceeds_remaining_cap'} for i in ids])
            artifacts.finish({}, {'blocked':'full_attempt_tree_exceeds_remaining_cap','incomplete_ids':ids},status='blocked')
            raise RuntimeError('Full panel reservation failed; no dispatch occurred')
        try:
            client=EvaluationClient(budget,panel_id,live=args.mode=='live',journal=args.mode=='live' or getattr(args,'journal',False),transport=FixtureTransport(args.fixture_dir) if args.mode=='fixtures' else None)
        except Exception as exc:
            budget.close_panel(panel_id)
            save_json(args.out/'terminal_results.json',[{'example_id':i,'terminal_error':'transport_configuration_'+type(exc).__name__} for i in ids])
            artifacts.finish({}, {'blocked':'transport_configuration_'+type(exc).__name__, 'incomplete_ids':ids},status='blocked')
            raise
    try:
        if args.command=='e2':
            predictions,raw=e2_predictions(items,resources,SpacyBaseline(),client=client,route=route,allowed_llm_ids=allowed)
            # Repeats are never substituted into primary predictions.
            repeats=[]
            if panel and client:
                by_id={i.example_id:i for i in items}
                for replicate in (1,2):
                    for example_id in panel['repeat_ids']:
                        try:
                            result,call_id=client.complete(by_id[example_id],'diagnosis_baseline',route,replicate)
                            repeats.append({'example_id':example_id,'replicate':replicate,'call_id':call_id,'result':result.model_dump(mode='json')})
                        except Exception as exc:
                            budget.ensure_dispatch_open()
                            repeats.append({'example_id':example_id,'replicate':replicate,'terminal_error':failure_name(exc)})
            save_json(args.out/'repeats.json',repeats)
            if budget: budget.close_panel(panel_id)
            summarize_e2(artifacts,items,predictions,raw,gold_path=args.gold,budget_report=budget.report(panel_id) if budget else None,panel_hash=panel['panel_sha256'] if panel else None,
                         llm_attempted_ids=[i.example_id for i in items if allowed is None or i.example_id in allowed])
        else:
            require(client is not None,'Content-validation evaluation needs explicit fixture/live judge mode')
            require(route.family!=cfg.get('generator_family',route.family),'Judge and generator must have different frozen families')
            policy=RulePolicy(**{k:frozenset(v) if k!='server_version' else v for k,v in cfg['languagetool_policy'].items()})
            fixture=load(args.languagetool_fixtures) if args.languagetool_fixtures else None
            def lt_transport(fields):
                body=fixture[digest(fields)]
                require(body['input_sha256']==digest(fields),'LanguageTool recording mismatch')
                return body['response']
            require(not (fixture is not None and args.languagetool_live),'Choose LanguageTool recordings or explicit local server, not both')
            require(args.mode!='fixtures' or fixture is not None or args.languagetool_live,'Offline cascade needs LanguageTool recordings or explicit local server opt-in')
            if args.languagetool_live: require('languagetool_url' in cfg,'Explicit local LanguageTool URL required')
            lt=LanguageToolCheck(policy,cfg.get('languagetool_url','http://127.0.0.1:8081'),transport=lt_transport if fixture is not None else None)
            stages=e3_stages(items,resources,SpacyAnalyzer(),lt,client,route)
            repeats=[]
            if panel:
                by_id={i.example_id:i for i in items}
                for replicate in (1,2):
                    for example_id in panel['repeat_ids']:
                        try:
                            result,call_id=client.complete(by_id[example_id],'judge',route,replicate)
                            repeats.append({'example_id':example_id,'replicate':replicate,'call_id':call_id,'result':result.model_dump(mode='json')})
                        except Exception as exc:
                            budget.ensure_dispatch_open()
                            repeats.append({'example_id':example_id,'replicate':replicate,'terminal_error':failure_name(exc)})
            save_json(args.out/'repeats.json',repeats)
            budget.close_panel(panel_id)
            summarize_e3(artifacts,items,stages,gold_path=args.gold,budget_report=budget.report(panel_id))
        if client: save_json(args.out/'raw_responses.json',client.raw)
        # Include final raw outputs in the immutable index without changing metrics.
        index=load(args.out/'artifact_index.json')
        for p in args.out.iterdir():
            if p.is_file() and p.name!='artifact_index.json': index['files'][p.name]={'sha256':sha256(p),'bytes':p.stat().st_size}
        save_json(args.out/'artifact_index.json',index)
        # Publication is complete only after raw responses and the final index.
        publish_json(args.out/'completion.json',{'artifact_index_sha256':sha256(args.out/'artifact_index.json'),
            'attempted_panel_sha256':sha256(args.out/'attempted_panel.json') if (args.out/'attempted_panel.json').exists() else None})
    except BaseException as exc:
        if budget:
            budget.close_panel(panel_id)
            records=budget.report(panel_id)['records']
            if records: artifacts.rows('llm_calls.parquet',records)
        if client: save_json(args.out/'raw_responses.json',client.raw)
        save_json(args.out/'terminal_results.json',[{'example_id':i.example_id,'terminal_error':'interrupted_or_unfinished_'+type(exc).__name__} for i in items])
        artifacts.finish({}, {'blocked':'execution_'+type(exc).__name__, 'incomplete_ids':[i.example_id for i in items],
                             'comparison':'incomplete_not_completed_case_ranking'},status='blocked')
        raise
    finally:
        if budget: budget.close_panel(panel_id)


def main():
    parser=argparse.ArgumentParser(prog='python -m delearn.evaluation')
    register(parser.add_subparsers(dest='command',required=True))
    execute(parser.parse_args())
