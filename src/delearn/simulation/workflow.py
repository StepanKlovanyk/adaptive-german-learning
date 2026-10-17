"""Registered pilot gate and full panels; never silently reduce sample sizes."""
from __future__ import annotations

from pathlib import Path

import polars as pl

from delearn.repro import load_json, save_json, sha256
from delearn.simulation.artifacts import finish, registration, require_registration, verify
from delearn.simulation.inference import power_report, secondary_probes, select_interval, summarize, table
from delearn.simulation.runner import run_panel


def pilot(path: Path, fit_dir: Path, catalog_dir: Path, *, workers: int = 1):
    protocol = registration()
    for dependency in (fit_dir, catalog_dir):
        verify(dependency)
        require_registration(dependency)
    scenario = {**protocol['scenarios'][0], 'name': 'independent_pilot', 'seed': protocol['pilot_seed']}
    learners = list(range(protocol['pilot_learners']))
    endpoint_by_interval, candidates = {}, []
    for interval in protocol['fixed_candidates_days']:
        child = path / f'fixed-{interval}'
        child.mkdir()
        # Child panels are authenticated by the enclosing immutable pilot run.
        endpoints = run_panel(child, fit_dir, catalog_dir, scenario, learners,
                              interval=float(interval), policies=['fixed'], finalize=False, workers=workers)
        endpoint_by_interval[float(interval)] = pl.DataFrame(endpoints).sort('learner')
        candidates.append(dict(interval_days=float(interval), mean_retained=float(endpoint_by_interval[float(interval)]['retained'].mean())))
    chosen = select_interval({c['interval_days']: c['mean_retained'] for c in candidates})
    save_json(path / 'pilot_choice.json', {'candidates': candidates, 'chosen_interval_days': chosen,
        'seed': protocol['pilot_seed'], 'learners': protocol['pilot_learners'], 'days': protocol['days'],
        'tie_rule': 'Exact ties choose the shorter interval.', 'before_main_output_access': True})
    controls = path / 'comparators'
    controls.mkdir()
    endpoints = run_panel(controls, fit_dir, catalog_dir, scenario, learners,
                          interval=chosen, policies=['proposed', 'leitner'], finalize=False, workers=workers)
    frame = pl.DataFrame(endpoints)
    proposed = frame.filter(pl.col('policy') == 'proposed').sort('learner')['retained'].to_numpy()
    leitner = frame.filter(pl.col('policy') == 'leitner').sort('learner')['retained'].to_numpy()
    fixed = endpoint_by_interval[chosen]['retained'].to_numpy()
    report = power_report(proposed, leitner, fixed)
    save_json(path / 'power_report.json', report)
    table(path, 'pilot_candidates', candidates)
    table(path, 'pilot_power', [dict(contrast=k, **v) for k, v in report['contrasts'].items()])
    finish(path, pilot_choice_sha256=sha256(path/'pilot_choice.json'), power_report_sha256=sha256(path/'power_report.json'))


def registered(path: Path, fit_dir: Path, catalog_dir: Path, pilot_dir: Path, *, sensitivity: bool, workers: int = 1):
    verify(pilot_dir)
    for dependency in (fit_dir, catalog_dir, pilot_dir):
        verify(dependency)
        require_registration(dependency)
    expected_fit = sha256(fit_dir/'manifest.json')
    expected_catalog = sha256(catalog_dir/'manifest.json')
    panels = ['comparators', *(f'fixed-{i}' for i in registration()['fixed_candidates_days'])]
    for name in panels:
        resolved = load_json(pilot_dir/name/'resolved.json')
        if (resolved['fit_manifest_sha256'] != expected_fit or resolved['catalog_manifest_sha256'] != expected_catalog
                or resolved['days'] != 90 or resolved['learners'] != list(range(registration()['pilot_learners']))
                or resolved['scenario']['seed'] != registration()['pilot_seed']):
            raise ValueError('Pilot used different frozen artifacts, seed or learner panel')
    pilot_choice = load_json(pilot_dir/'pilot_choice.json')
    power = load_json(pilot_dir/'power_report.json')
    if not power['before_main_output_access'] or pilot_choice['learners'] != registration()['pilot_learners']:
        raise ValueError('Completed independent pilot and paired power report required before main outputs')
    # This gate is saved before creating any main trajectory output.
    save_json(path/'pilot_gate.json', dict(pilot_manifest_sha256=sha256(pilot_dir/'manifest.json'),
              choice_sha256=sha256(pilot_dir/'pilot_choice.json'), power_sha256=sha256(pilot_dir/'power_report.json')))
    scenarios = registration()['scenarios'][1:] if sensitivity else registration()['scenarios'][:1]
    n = registration()['sensitivity_learners'] if sensitivity else registration()['primary_learners']
    for scenario in scenarios:
        child = path/scenario['name']
        child.mkdir()
        endpoints = run_panel(child, fit_dir, catalog_dir, scenario, list(range(n)),
                              interval=pilot_choice['chosen_interval_days'], finalize=False, workers=workers)
        summarize(child, pl.DataFrame(endpoints))
        secondary_probes(child)
        from delearn.simulation.plots import figures
        figures(child)
    if sensitivity:
        from delearn.simulation.plots import sensitivity_figure
        sensitivity_figure(path)
    finish(path, registered_learners_per_scenario=n, days=90,
           scenarios=[s['name'] for s in scenarios],
           limitations=registration()['inference_limitations'])


def compare_rerun(original: Path, repeated: Path, learners: list[int]) -> dict:
    """Compare evidence bytes, excluding explicitly nonsemantic resource timing."""
    checked = []
    for learner in learners:
        base = Path('trajectories')/f'learner-{learner:04d}'
        expected = sorted(p.relative_to(original) for p in (original/base).rglob('*') if p.is_file())
        if not expected:
            raise ValueError('Missing trajectory to reproduce')
        actual = sorted(p.relative_to(repeated) for p in (repeated/base).rglob('*') if p.is_file())
        if expected != actual:
            raise ValueError('Reproduced trajectory inventory differs')
        for name in expected:
            if sha256(original/name) != sha256(repeated/name):
                raise ValueError('Reproduced trajectory bytes differ: '+name.as_posix())
            checked.append(name.as_posix())
    result = dict(byte_identical=True, learners=learners, checked_files=checked,
                  resource_timing_excluded=True, comparison='exact SHA-256 of all per-learner observations, actions, probes, daily ledgers, endpoints and final checkpoints')
    return result
