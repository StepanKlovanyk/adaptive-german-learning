"""Explicit local index/build/report operations. Inference is disabled by default."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from delearn.domain.contracts import TaskBankItem, Exercise, require
from delearn.domain.boundaries import validate_pair
from delearn.generation.models import Target
from delearn.generation.corpus import TatoebaIndex
from delearn.generation.checks import SpacyAnalyzer, LanguageToolCheck, RulePolicy
from delearn.generation.ledger import Ledger
from delearn.generation.llm import PortableClient, Route, ReplayCache
from delearn.generation.service import GenerationService
from delearn.storage.database import migrate
from delearn.storage.repository import Store
from delearn.repro import digest


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def verify(store: Store, cohort: str) -> dict:
    report = Ledger(store).report(cohort)
    with store.connection() as db:
        require(db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok', 'Database integrity check failed')
        require(db.execute('PRAGMA foreign_key_check').fetchone() is None, 'Database foreign key check failed')
        for row in db.execute("SELECT DISTINCT i.body,i.exercise FROM items i JOIN generation_jobs j ON j.result_item_id=i.item_id AND j.result_item_revision=i.revision WHERE j.cohort=? AND j.status='ready' AND j.reason IS NULL", (cohort,)):
            item = TaskBankItem.model_validate_json(row[0])
            validate_pair(Exercise.model_validate_json(row[1]), item)
            require(item.status == 'ready' and item.judge_model_identity is not None, 'Unvalidated ready job')
            for stage in item.validation:
                evidence = [json.loads(e[0]) for e in db.execute('SELECT body FROM generation_evidence WHERE job_id IN (SELECT job_id FROM generation_jobs WHERE result_item_id=?)', (item.item_id,))]
                require(any(digest(e) == stage.evidence_artifact_sha256 for e in evidence), 'Missing stage evidence')
                if stage.stage == 'judge':
                    call = db.execute('SELECT record_json FROM generation_calls WHERE call_id=?', (stage.llm_call_id,)).fetchone()
                    require(call is not None and call[0] is not None, 'Missing judge call ledger record')
                    record = json.loads(call[0])
                    require(record['outcome'] == 'completed' and record['returned_model'] == item.judge_model_identity, 'Judge identity/evidence mismatch')
        require(not db.execute("SELECT 1 FROM generation_jobs WHERE cohort=? AND status='ready' AND result_item_id IS NULL", (cohort,)).fetchone(), 'Ready job has no item')
    report['integrity'] = 'passed'
    return report


def main():
    parser = argparse.ArgumentParser(prog='python -m delearn.generation')
    sub = parser.add_subparsers(dest='command', required=True)
    index = sub.add_parser('corpus-index')
    for name in ('out', 'detailed', 'cc0', 'detailed-sha256', 'cc0-sha256', 'release', 'reserved-ids'):
        index.add_argument('--' + name, required=True)
    build = sub.add_parser('build')
    build.add_argument('--db', required=True, type=Path)
    build.add_argument('--corpus', required=True, type=Path)
    build.add_argument('--targets', required=True, type=Path)
    build.add_argument('--config', required=True, type=Path)
    build.add_argument('--cohort', required=True)
    build.add_argument('--reserved-ids', required=True, type=Path)
    build.add_argument('--mode', choices=['off', 'live', 'record', 'replay_only'], default='off')
    build.add_argument('--cache', type=Path)
    for command in ('report', 'verify', 'recover'):
        command_parser = sub.add_parser(command)
        command_parser.add_argument('--db', required=True, type=Path)
        if command != 'recover':
            command_parser.add_argument('--cohort', required=True)
    args = parser.parse_args()
    if args.command == 'corpus-index':
        report = TatoebaIndex.build(Path(args.out), Path(args.detailed), Path(args.cc0),
            detailed_sha256=args.detailed_sha256, cc0_sha256=args.cc0_sha256, release=args.release,
            reserved_ids=set(read_json(args.reserved_ids)))
    else:
        migrate(args.db)
        store = Store(args.db)
        ledger = Ledger(store)
        if args.command == 'recover':
            report = {'expired_jobs': ledger.recover(time.time_ns() // 1_000_000)}
        elif args.command in {'report', 'verify'}:
            report = verify(store, args.cohort) if args.command == 'verify' else ledger.report(args.cohort)
        else:
            config = read_json(args.config)
            ledger.configure(config['cap_usd'])
            raw_policy = config['languagetool_policy']
            policy = RulePolicy(**{k: frozenset(v) if k != 'server_version' else v for k, v in raw_policy.items()})
            client = PortableClient(ledger, mode=args.mode, cache=ReplayCache(args.cache) if args.cache else None)
            service = GenerationService(store, TatoebaIndex(args.corpus), SpacyAnalyzer(),
                LanguageToolCheck(policy, config.get('languagetool_url', 'http://127.0.0.1:8081')), client,
                Route.model_validate(config['generator']), Route.model_validate(config['judge']),
                reserved_ids=set(read_json(args.reserved_ids)))
            targets = [Target.model_validate_json(json.dumps(t, ensure_ascii=False)) for t in read_json(args.targets)]
            require(len({t.target_id for t in targets}) == len(targets), 'Duplicate target IDs')
            for target in targets:
                job_id = digest({'cohort': args.cohort, 'target': target.identity})
                ledger.enqueue(job_id, args.cohort, target)
                service.run(job_id)
            report = ledger.report(args.cohort)
    report['code_commit'] = subprocess.run(['git', 'rev-parse', 'HEAD'], check=True, capture_output=True, text=True).stdout.strip()
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
