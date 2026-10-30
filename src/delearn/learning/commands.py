"""Offline reproducibility commands for state and scheduling controls."""
from __future__ import annotations

from delearn.repro import Run, load_json, save_json, verify_run


def add_parsers(subparsers) -> None:
    state = subparsers.add_parser('state').add_subparsers(dest='operation', required=True)
    replay = state.add_parser('replay-check')
    replay.add_argument('--events', type=int, default=10000)
    replay.add_argument('--seed', type=int, default=2718)
    replay.add_argument('--run', required=True)
    scheduler = subparsers.add_parser('scheduler').add_subparsers(dest='operation', required=True)
    oracle = scheduler.add_parser('oracle-check')
    oracle.add_argument('--max-units', type=int, default=8)
    oracle.add_argument('--planner', choices=('v1', 'v2'), default='v1')
    oracle.add_argument('--run', required=True)
    sessions = scheduler.add_parser('constraint-check')
    sessions.add_argument('--sessions', type=int, default=1000)
    sessions.add_argument('--seed', type=int, default=2718)
    sessions.add_argument('--run', required=True)


def execute(args) -> None:
    from delearn.learning.probes import oracle_check, oracle_check_v2, randomized_sessions, replay_check
    if args.command == 'verify':
        for name in args.run.split(','):
            # verify_run authenticates source/environment and every saved byte.
            from delearn.experiments.features import checked_run_id
            path = checked_run_id(name)
            manifest = verify_run(path)
            if manifest.experiment not in {'learning-replay-check', 'learning-oracle-check', 'learning-constraint-check'}:
                raise ValueError('Not a learning control run')
            result = load_json(path / 'checks.json')
            if not result['passed']:
                raise ValueError('Learning control did not pass')
            print(f'{name}: authenticated {manifest.experiment}; passed')
        return
    command = ['dlab', args.command, args.operation, '--run', args.run]
    planner_v2 = args.operation == 'oracle-check' and args.planner == 'v2'
    if args.operation == 'replay-check':
        command += ['--events', str(args.events), '--seed', str(args.seed)]
    elif args.operation == 'oracle-check':
        command += ['--max-units', str(args.max_units)] + (['--planner', 'v2'] if planner_v2 else [])
    else:
        command += ['--sessions', str(args.sessions), '--seed', str(args.seed)]
    with Run(args.run, 'learning-' + args.operation, command) as run:
        if args.operation == 'replay-check':
            report = replay_check(args.events, args.seed)
        elif args.operation == 'oracle-check':
            report = (oracle_check_v2 if planner_v2 else oracle_check)(args.max_units)
        else:
            report = randomized_sessions(args.sessions, args.seed)
        # Persist the exact command-specific seeds/config; the generic run's
        # experiment registry belongs to recall prediction, not these controls.
        save_json(run.path / 'learning_protocol.json', {'command': command, 'inputs': 'authored mathematical fixtures',
                                                       'forecast_kernel': 'binary_recall_v2' if planner_v2 else 'binary_recall_v1',
                                                       'greedy_policy': 'direct_gain_v2' if planner_v2 else 'direct_gain_v1'})
        save_json(run.path / 'checks.json', {'passed': True, **report})
        run.log(str(report))
