"""Standalone offline experiment commands; generated artifacts stay untracked."""
from __future__ import annotations
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(prog='python -m delearn.simulation')
    sub = parser.add_subparsers(dest='operation', required=True)
    fit = sub.add_parser('fit')
    fit.add_argument('--data-dir', type=Path, required=True)
    fit.add_argument('--run', required=True)
    monotone = sub.add_parser('fit-monotone', help='exploratory: refit the scheduler model so that success history never shortens and failure history never lengthens the half-life')
    monotone.add_argument('--fit-dir', type=Path, required=True)
    monotone.add_argument('--run', required=True)
    catalog = sub.add_parser('catalog')
    catalog.add_argument('--fit-dir', type=Path, required=True)
    catalog.add_argument('--run', required=True)
    panel = sub.add_parser('panel')
    panel.add_argument('--fit-dir', type=Path, required=True)
    panel.add_argument('--catalog-dir', type=Path, required=True)
    panel.add_argument('--scenario', default='primary_nested_family')
    panel.add_argument('--learners', type=int, required=True)
    panel.add_argument('--first-learner', type=int, default=0)
    panel.add_argument('--days', type=int, default=3)
    panel.add_argument('--interval', type=float, default=3.)
    panel.add_argument('--policies', default='proposed,leitner,fixed')
    panel.add_argument('--run', required=True)
    panel.add_argument('--workers', type=int, default=1)
    panel.add_argument('--scheduler-fit-dir', type=Path, help='exploratory: take the scheduler model from this sign-bounded fit instead of --fit-dir')
    stacked = sub.add_parser('stacked', help='exploratory: planner v2 with and without two-slot composite actions')
    stacked.add_argument('--fit-dir', type=Path, required=True)
    stacked.add_argument('--catalog-dir', type=Path, required=True)
    stacked.add_argument('--learners', type=int, required=True)
    stacked.add_argument('--first-learner', type=int, default=0)
    stacked.add_argument('--days', type=int, required=True)
    stacked.add_argument('--alphas', default='.25,.5,.75,1', help='attached-slot cost fractions, comma-separated')
    stacked.add_argument('--run', required=True)
    stacked.add_argument('--workers', type=int, default=1)
    stacked.add_argument('--scheduler-fit-dir', type=Path, help='exploratory: take the scheduler model from this sign-bounded fit instead of --fit-dir')
    for name in ('pilot', 'run', 'sensitivity'):
        command = sub.add_parser(name)
        command.add_argument('--fit-dir', type=Path, required=True)
        command.add_argument('--catalog-dir', type=Path, required=True)
        if name != 'pilot':
            command.add_argument('--pilot-dir', type=Path, required=True)
        command.add_argument('--run', required=True)
        command.add_argument('--workers', type=int, default=1)
    rerun = sub.add_parser('rerun')
    rerun.add_argument('--source', type=Path, required=True)
    rerun.add_argument('--fit-dir', type=Path, required=True)
    rerun.add_argument('--catalog-dir', type=Path, required=True)
    rerun.add_argument('--learners', required=True, help='Comma-separated saved learner IDs')
    rerun.add_argument('--run', required=True)
    rerun.add_argument('--workers', type=int, default=1)
    check = sub.add_parser('verify')
    check.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    from delearn.simulation.artifacts import create, development_scenario
    if args.operation == 'fit':
        from delearn.simulation.fitting import fit_models
        fit_models(create(args.run, args.operation), args.data_dir)
    elif args.operation == 'fit-monotone':
        from delearn.simulation.fitting import fit_monotone
        fit_monotone(create(args.run, args.operation), args.fit_dir)
    elif args.operation == 'catalog':
        from delearn.simulation.catalog import build_catalog
        build_catalog(create(args.run, args.operation), args.fit_dir)
    elif args.operation == 'pilot':
        from delearn.simulation.workflow import pilot
        pilot(create(args.run, args.operation), args.fit_dir, args.catalog_dir, workers=args.workers)
    elif args.operation in {'run', 'sensitivity'}:
        from delearn.simulation.workflow import registered
        registered(create(args.run, args.operation), args.fit_dir, args.catalog_dir, args.pilot_dir,
                   sensitivity=args.operation == 'sensitivity', workers=args.workers)
    elif args.operation == 'rerun':
        from delearn.simulation.workflow import compare_rerun
        from delearn.simulation.runner import run_panel
        from delearn.simulation.artifacts import finish
        from delearn.repro import load_json, save_json
        source = load_json(args.source/'resolved.json')
        learners = [int(x) for x in args.learners.split(',')]
        path = create(args.run, args.operation)
        run_panel(path, args.fit_dir, args.catalog_dir, source['scenario'], learners,
                  interval=source['fixed_interval'], policies=source['policies'], days=source['days'], finalize=False, workers=args.workers)
        save_json(path/'reproduction_check.json', compare_rerun(args.source, path, learners))
        finish(path, byte_identical=True, reproduced_learners=learners)
    elif args.operation == 'verify':
        from delearn.simulation.artifacts import verify
        from delearn.simulation.validation import validate_saved
        verify(args.source)
        print(validate_saved(args.source))
    elif args.operation == 'stacked':
        from delearn.simulation.stacked import run_stacked
        run_stacked(create(args.run, args.operation), args.fit_dir, args.catalog_dir,
                    list(range(args.first_learner, args.first_learner+args.learners)), days=args.days,
                    alphas=[float(x) for x in args.alphas.split(',')], workers=args.workers,
                    scheduler_fit_dir=args.scheduler_fit_dir)
    elif args.operation == 'panel':
        from delearn.simulation.runner import run_panel
        scenario = development_scenario(args.scenario)
        # A panel on the monotone scheduler is exploratory and marked so; only it may run the full horizon.
        if args.learners < 1 or not 1 <= args.days <= (90 if args.scheduler_fit_dir else 7):
            parser.error('Engineering panels require positive learners and 1..7 days; use pilot-gated commands for full endpoints')
        run_panel(create(args.run, 'development_panel'), args.fit_dir, args.catalog_dir, scenario,
                  list(range(args.first_learner, args.first_learner+args.learners)), interval=args.interval,
                  policies=args.policies.split(','), days=args.days, workers=args.workers,
                  scheduler_fit_dir=args.scheduler_fit_dir)


if __name__ == '__main__':
    main()
