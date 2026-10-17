"""Frozen multi-cohort execution with an exclusive owner and ledger-only recovery."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import sqlite3
import subprocess

from delearn.domain.contracts import require
from delearn.generation.checks import RulePolicy
from delearn.generation.llm import Route
from delearn.repro import digest, save_json, sha256, source_inventory
from .adapters import Resources
from .io import check_gold_path, read_inputs, verify_artifacts, publish_json
from .panels import verify_panel
from .transport import Budget


@contextmanager
def owner_lock(root):
    """OS lock releases on process death; the lock file is not a completion flag."""
    path=root/'.owner.lock'
    with path.open('a+b') as stream:
        stream.seek(0); stream.write(b'0'); stream.flush(); stream.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError('Another process owns this batch') from exc
        try: yield
        finally:
            stream.seek(0)
            if os.name=='nt': msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else: fcntl.flock(stream.fileno(),fcntl.LOCK_UN)


def make_ledger_anchor(budget):
    report=budget.report(); records=sorted(report['records'],key=lambda r:r['call_id'])
    return {'attempt_ids':[r['call_id'] for r in records],'records_sha256':digest(records),
            'minimum_accrued_micro_usd':report['accrued_micro_usd']}


def ledger_anchor(budget, anchor):
    require(isinstance(anchor,dict) and set(anchor)=={'attempt_ids','records_sha256','minimum_accrued_micro_usd'},'Live batch requires an existing-ledger anchor')
    ids=anchor['attempt_ids']; require(len(ids)==len(set(ids)),'Duplicate anchor attempt')
    report=budget.report(); selected=sorted((r for r in report['records'] if r['call_id'] in set(ids)),key=lambda r:r['call_id'])
    require(len(selected)==len(ids) and digest(selected)==anchor['records_sha256'] and
            report['accrued_micro_usd']>=anchor['minimum_accrued_micro_usd'],'Prior spend/attempt history differs from anchored ledger')


def prepare(args):
    from .cli import authorize, execution_plan, load
    spec=load(args.plan)
    require(set(spec)<={'mode','split','config','budget_db','datasets','ledger_anchor'},'Unknown batch option')
    require(spec['mode'] in {'live','fixtures'} and spec['split'] in {'development','test'},'Unsupported batch mode/split')
    require(bool(spec['datasets']) and len({d['name'] for d in spec['datasets']})==len(spec['datasets']),'Unique named cohorts required')
    cfg=load(Path(spec['config'])); route=Route.model_validate(cfg['route'])
    db_path=Path(spec['budget_db'])
    if spec['mode']=='live':
        require(db_path.is_file() and db_path.stat().st_size>0,'Use the existing shared ledger, not a new budget')
        # Verify before Budget can initialize tables in an accidentally empty file.
        with sqlite3.connect(db_path) as db:
            require(db.execute('SELECT cap FROM budget').fetchone()==(40_000_000,),'Existing USD 40 ledger required')
        require(str(cfg['cap_usd']) in {'40','40.0','40.00'} and cfg.get('endpoint_retries_disabled') is True,'Immutable global cap and disabled endpoint retries required')
        require(route.endpoint_max_attempts==1 and route.hard_output_limit and bool(route.capability_snapshot),'Frozen enforced physical bounds required')
    budget=Budget(db_path,cfg.get('cap_usd','40'))
    if spec['mode']=='live': ledger_anchor(budget,spec.get('ledger_anchor'))
    inventory=source_inventory(); commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    jobs=[]; entries=[]
    for data in spec['datasets']:
        require(set(data)<={'name','data','resources','gold','approval','panel','fixture_dir','languagetool_fixtures'},'Unknown cohort option')
        require(isinstance(data['name'],str) and data['name'] and all(c.isalnum() or c in '-_' for c in data['name']),'Unsafe cohort name')
        job=argparse.Namespace(command=args.command,operation='run',data=Path(data['data']),resources=Path(data['resources']),
            gold=Path(data['gold']),approval=Path(data['approval']) if data.get('approval') else None,
            panel=Path(data['panel']) if data.get('panel') else None,config=Path(spec['config']),split=spec['split'],mode=spec['mode'],
            budget_db=db_path,fixture_dir=Path(data['fixture_dir']) if data.get('fixture_dir') else None,
            languagetool_fixtures=Path(data['languagetool_fixtures']) if data.get('languagetool_fixtures') else None,
            languagetool_live=args.command=='e3' and not data.get('languagetool_fixtures'),journal=True,pre_funded=True)
        allowed=authorize(job.data,job.split,job.approval); check_gold_path(job.gold,split=job.split)
        items,source=read_inputs(job.data,job.split,allow_test=allowed)
        Resources.model_validate_json(job.resources.read_text(encoding='utf8'))
        panel=load(job.panel) if job.panel else None
        if panel is not None:
            verify_panel(panel)
            require(set(panel['example_ids'])<={i.example_id for i in items},'Panel outside cohort split')
            require(len(panel['route_snapshots'])==1 and route.model_dump(mode='json') in panel['route_snapshots'].values(),'Route differs from frozen panel')
        if spec['mode']=='live': require(panel is not None,'Live batch requires frozen panels')
        if spec['mode']=='fixtures': require(job.fixture_dir is not None,'Exact fixture transport required')
        if args.command=='e3':
            require(route.family!=cfg.get('generator_family',route.family),'Judge and generator family differ')
            RulePolicy(**{k:frozenset(v) if k!='server_version' else v for k,v in cfg['languagetool_policy'].items()})
            require(job.languagetool_fixtures is not None or 'languagetool_url' in cfg,'Explicit LanguageTool source required')
            if panel: items=[i for i in items if i.example_id in set(panel['example_ids'])]
        frozen=execution_plan(job,items,source,cfg,route,panel,inventory,commit)
        jobs.append((data['name'],job,frozen))
    fingerprint={'experiment':args.command,'spec':spec,'source_inventory_sha256':digest(inventory),'code_commit':commit,
                 'plans':{name:frozen for name,_,frozen in jobs}}
    if spec['mode']=='live': require(len({f['source']['seal_sha256'] for _,_,f in jobs})==len(jobs),'A sealed cohort cannot be dispatched twice')
    for name,job,frozen in jobs:
        # Identity does not contain route, prompt, paths or output directories:
        # changing a fingerprint must be rejected, not become a new paid cache key.
        job.ledger_panel_id=args.command+':'+frozen['source']['seal_sha256']+':'+job.split+(':'+name if spec['mode']=='fixtures' else '')
        job.out=args.out/(args.command+'-'+name)
        entries.append({'id':job.ledger_panel_id,'plan':frozen,'amount':frozen['commitment_micro_usd']})
    report=budget.report()
    estimate={'experiment':args.command,'cohorts':{name:{'logical_requests':frozen['requests'],
        'maximum_physical_attempts':frozen['maximum_physical_attempts'],'full_tree_micro_usd':frozen['commitment_micro_usd']} for name,_,frozen in jobs},
        'full_tree_micro_usd':sum(e['amount'] for e in entries),'prior_accrued_micro_usd':report['accrued_micro_usd'],
        'existing_liability_micro_usd':report['liability_micro_usd'],'cap_micro_usd':report['cap_micro_usd'],
        'resume':args.resume,'funding_gate':'atomic all-cohort reserve before first dispatch; completed/failed/uncertain logical claims never redispatch'}
    return fingerprint,budget,jobs,entries,estimate


def completed(path, frozen):
    if not (path/'completion.json').is_file(): return False
    manifest=verify_artifacts(path)
    require(manifest['status']=='completed' and manifest['experiment']==frozen['experiment'] and manifest['source']==frozen['source'] and
            manifest['code_commit']==frozen['code_commit'] and manifest['source_inventory_hash']==frozen['source_inventory_sha256'],
            'Completed cohort provenance differs')
    require(json.loads((path/'attempted_panel.json').read_text(encoding='utf8'))==frozen,'Completed worklist differs')
    return True


def run(args):
    from .cli import execute
    fingerprint,budget,jobs,entries,estimate=prepare(args)
    print(json.dumps(estimate,sort_keys=True),flush=True)
    if args.estimate_only: return estimate
    if args.resume: require((args.out/'batch-frozen.json').is_file(),'Resume needs the original batch directory')
    else: require(not args.out.exists(),'Batch exists; only explicit technical --resume is allowed')
    # The same paid panel cannot acquire another owner through a copied or
    # differently named output directory, or a partially overlapping batch.
    lock_base=budget.path.resolve().parent/'.evaluation-owners'
    lock_roots=[lock_base/digest(entry['id']) for entry in sorted(entries,key=lambda e:e['id'])]
    for lock_root in lock_roots: lock_root.mkdir(parents=True,exist_ok=True)
    with ExitStack() as ownership:
        for lock_root in lock_roots: ownership.enter_context(owner_lock(lock_root))
        args.out.mkdir(parents=True,exist_ok=args.resume)
        ownership.enter_context(owner_lock(args.out))
        frozen_path=args.out/'batch-frozen.json'
        if args.resume:
            require(json.loads(frozen_path.read_text(encoding='utf8'))==fingerprint,'Resume source/config/worklist drift')
        else: publish_json(frozen_path,fingerprint)
        finished={name:completed(job.out,frozen) for name,job,frozen in jobs}
        pending=[entry for (name,_,_),entry in zip(jobs,entries,strict=True) if not finished[name]]
        save_json(args.out/'pre-dispatch-estimate.json',estimate)
        if pending: require(budget.reserve_batch(pending,resume=args.resume),'Combined full-tree funding exceeds remaining global budget; no dispatch')
        for name,job,frozen in jobs:
            if finished[name]: continue
            if job.out.exists():
                archive=args.out/'interrupted-artifacts'; archive.mkdir(exist_ok=True)
                count=1
                while (archive/(job.out.name+'-'+str(count))).exists(): count+=1
                job.out.rename(archive/(job.out.name+'-'+str(count)))
            execute(job)
            require(completed(job.out,frozen),'Cohort publication incomplete')
        result={'status':'completed','experiment':args.command,'batch_freeze_sha256':sha256(frozen_path),
                'cohorts':{name:{'artifact_index_sha256':sha256(job.out/'artifact_index.json'),'completion_sha256':sha256(job.out/'completion.json')} for name,job,_ in jobs},
                'budget':{k:v for k,v in budget.report().items() if k!='records'}}
        publish_json(args.out/'batch-completed.json',result)
        print(json.dumps(result,sort_keys=True),flush=True)
        return result
