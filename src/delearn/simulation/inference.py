"""Paired learner-cluster inference and independent-pilot precision planning."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import norm

from delearn.repro import load_json, save_json
from delearn.simulation.artifacts import registration


def resamples(n: int) -> np.ndarray:
    if n < 2:
        raise ValueError('At least two paired learners required for uncertainty')
    protocol = registration()
    return np.random.default_rng(protocol['bootstrap_seed']).integers(0, n, size=(protocol['bootstrap_draws'], n))


def correlation(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def paired(a, b, indices: np.ndarray) -> tuple[dict, np.ndarray]:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) < 2 or indices.shape[1] != len(a) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Paired inference requires aligned finite complete learner arrays')
    differences = a-b
    means = differences[indices].mean(axis=1)
    medians = np.median(differences[indices], axis=1)
    lo, hi = np.quantile(means, [.025, .975])
    adjusted_lo, adjusted_hi = np.quantile(means, [.0125, .9875])
    mean = float(differences.mean())
    absolute = np.abs(differences)
    leave_one = np.abs((differences.sum()-differences)/(len(a)-1)-mean)
    top = max(1, math.ceil(.01*len(a)))
    result = dict(learners=len(a), mean_difference=mean, median_difference=float(np.median(differences)),
                  ci95_low=float(lo), ci95_high=float(hi), family_ci97_5_low=float(adjusted_lo), family_ci97_5_high=float(adjusted_hi),
                  median_ci95=list(np.quantile(medians, [.025, .975])),
                  paired_sd=float(np.std(differences, ddof=1)), difference_variance=float(np.var(differences, ddof=1)),
                  outcome_covariance=float(np.cov(a, b, ddof=1)[0, 1]), outcome_correlation=correlation(a, b),
                  relative_gain=mean/float(b.mean()) if b.mean() else None,
                  descriptive_result='better' if lo > 0 else 'worse' if hi < 0 else 'null',
                  adjusted_directional_improvement=bool(adjusted_lo > 0),
                  difference_min=float(differences.min()), difference_max=float(differences.max()),
                  difference_quantiles=list(np.quantile(differences, [0, .01, .05, .25, .5, .75, .95, .99, 1])),
                  zero_difference_fraction=float(np.mean(differences == 0)),
                  largest_absolute_leave_one_out_mean_change=float(leave_one.max()),
                  top_one_percent_absolute_difference_share=float(np.sort(absolute)[-top:].sum()/absolute.sum()) if absolute.sum() else 0.,
                  bootstrap_draws=len(indices), uncertainty_unit='virtual_learner',
                  limitations='Approximate percentile intervals conditional on the frozen nested-family simulator, fit, catalog and empirical support; not evidence of human learning efficacy.')
    return result, means


def power_report(proposed, leitner, fixed, *, main_n: int = 500) -> dict:
    proposed, leitner, fixed = [np.asarray(x, dtype=float) for x in (proposed, leitner, fixed)]
    if proposed.shape != leitner.shape or proposed.shape != fixed.shape or len(proposed) < 2:
        raise ValueError('Power planning requires independent paired pilot trajectories')
    indices = resamples(len(proposed))
    z = float(norm.ppf(.9875))
    results = {}
    for name, baseline in (('leitner', leitner), ('fixed', fixed)):
        difference = proposed-baseline
        sd = float(np.std(difference, ddof=1))
        sds = np.std(difference[indices], axis=1, ddof=1)
        if sd == 0:
            # A degenerate empirical pilot cannot certify a population variance.
            approximate_power = None
            width = None
            detectable = None
        else:
            width = 2*z*sd/math.sqrt(main_n)
            approximate_power = float(norm.sf(z-math.sqrt(main_n)/sd))
            detectable = (z+float(norm.ppf(.8)))*sd/math.sqrt(main_n)
        corrs = [correlation(proposed[i], baseline[i]) for i in indices]
        finite_corrs = [c for c in corrs if c is not None]
        results['proposed-minus-'+name] = dict(pilot_learners=len(proposed), planned_main_learners=main_n,
            pilot_paired_sd=sd, pilot_outcome_correlation=correlation(proposed, baseline),
            bootstrap_pilot_sd_range=list(np.quantile(sds, [.025, .975])),
            bootstrap_pilot_correlation_range=list(np.quantile(finite_corrs, [.025, .975])) if finite_corrs else None,
            correlation_undefined_draws=len(corrs)-len(finite_corrs),
            family_normal_critical_quantile=z, approximate_full_ci_width=width,
            bootstrap_pilot_full_width_range=list(np.quantile(2*z*sds/math.sqrt(main_n), [.025, .975])),
            approximate_directional_power_one_item=approximate_power, approximate_80_percent_detectable_items=detectable)
    return dict(reference_retained_items=1., contrasts=results,
        before_main_output_access=True,
        limitations='Normal approximation and empirical pilot bootstrap, not a power guarantee. Pilot has only 50 learners and uses interval selection; fixed comparator variance is selection-conditional. Representativeness of adaptive future outcomes and rare tails is limited. One item is a planning reference, not a new success criterion.')


def select_interval(means: dict[float, float]) -> float:
    if set(means) != {1., 3., 7., 14.} or not all(math.isfinite(x) for x in means.values()):
        raise ValueError('Complete frozen fixed-interval pilot candidates required')
    return min(means, key=lambda interval: (-means[interval], interval))


def table(path: Path, name: str, rows: list[dict]):
    # Nested diagnostics live in metrics JSON; tabular cells are canonical strings.
    flat = [{k: (str(v) if isinstance(v, (list, dict)) else v) for k, v in row.items()} for row in rows]
    frame = pl.DataFrame(flat, infer_schema_length=None)
    frame.write_csv(path / (name + '.csv'), float_precision=12)
    columns = frame.columns
    text = ['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join(['---']*len(columns)) + ' |']
    for row in frame.iter_rows(named=True):
        text.append('| ' + ' | '.join('NA' if row[c] is None else str(row[c]).replace('|', '/') for c in columns) + ' |')
    (path / (name + '.md')).write_text('\n'.join(text)+'\n', encoding='utf-8')


def summarize(path: Path, endpoints: pl.DataFrame) -> dict:
    if endpoints['day'].unique().to_list() != [90] or endpoints.select('learner', 'policy').n_unique() != endpoints.height:
        raise ValueError('Scientific endpoint reporting requires complete unique day-90 observations')
    policies = registration()['policies']
    if set(endpoints['policy']) != set(policies) or endpoints['scenario'].n_unique() != 1:
        raise ValueError('Endpoint report requires the complete three-policy common scenario')
    ordered = {p: endpoints.filter(pl.col('policy') == p).sort('learner') for p in policies}
    if any(ordered[p]['learner'].to_list() != ordered[policies[0]]['learner'].to_list() for p in policies):
        raise ValueError('Missing paired trajectory')
    indices = resamples(ordered['proposed'].height)
    point_rows, contrasts, arrays = [], [], {}
    resolved = load_json(path/'resolved.json')
    for policy, frame in ordered.items():
        values = frame['retained'].to_numpy()
        low, high = np.quantile(values[indices].mean(axis=1), [.025, .975])
        row = dict(policy=policy, scenario=endpoints['scenario'][0],
                   simulator_artifact=resolved['simulator_model_sha256'], policy_artifact=resolved['scheduler_model_sha256'],
                   model_relation=resolved['model_relation'], calibration=resolved['scheduler_calibration'],
                   learners=len(values), day=90, retained_mean=float(values.mean()),
                   retained_median=float(np.median(values)), ci95_low=float(low), ci95_high=float(high))
        for key in ('introduced', 'above_target', 'total_failures', 'backlog', 'total_used', 'total_unused', 'review_seconds', 'new_seconds', 'actions'):
            row[key] = float(frame[key].mean())
        row.update(time_violations=int(frame['time_violations'].sum()), anti_loop_violations=int(frame['anti_loop_violations'].sum()))
        point_rows.append(row)
    for proposed, baseline in (('proposed', 'leitner'), ('proposed', 'fixed'), ('leitner', 'fixed')):
        result, draws = paired(ordered[proposed]['retained'].to_numpy(), ordered[baseline]['retained'].to_numpy(), indices)
        result['achieved_ci95_width'] = result['ci95_high']-result['ci95_low']
        result['achieved_family_ci97_5_width'] = result['family_ci97_5_high']-result['family_ci97_5_low']
        confirmatory = endpoints['scenario'][0] == 'primary_nested_family' and proposed == 'proposed'
        if not confirmatory:
            result['adjusted_directional_improvement'] = None
        contrasts.append(dict(scenario=endpoints['scenario'][0], contrast=proposed+'-minus-'+baseline,
                              confirmatory_eligible=confirmatory, **result))
        arrays[proposed+'_minus_'+baseline] = draws
    np.savez_compressed(path / 'bootstrap.npz', learner_indices=indices, **arrays)
    # Publish every per-learner difference, not just an aggregate CI.
    pl.DataFrame({'learner': ordered['proposed']['learner'], **{
        a+'_minus_'+b: ordered[a]['retained']-ordered[b]['retained']
        for a, b in (('proposed', 'leitner'), ('proposed', 'fixed'), ('leitner', 'fixed'))}}).write_parquet(path/'paired_differences.parquet')
    result = dict(policy_results=point_rows, contrasts=contrasts)
    save_json(path / 'metrics.json', result)
    if 'factor' in endpoints.columns:
        save_json(path/'scenario_diagnostics.json', {
            'learner_factor_mean': float(endpoints['factor'].mean()),
            'learner_factor_median': float(endpoints['factor'].median()),
            'unclipped_distribution_theoretical_mean': math.exp(.045),
            'terminal_catalog_half_life_mean': float(endpoints['true_half_life_catalog_mean'].mean()),
            'terminal_catalog_lower_clip_count': int(endpoints['true_half_life_lower_count'].sum()),
            'terminal_catalog_upper_clip_count': int(endpoints['true_half_life_upper_count'].sum()),
            'catalog_unit_policy_learner_denominator': endpoints.height*registration()['catalog_units'],
            'realized_review_duration_mean_by_policy': {
                p: ordered[p]['actual_review_duration_mean'].mean() for p in policies},
            'realized_introduction_duration_mean_by_policy': {
                p: ordered[p]['actual_introduction_duration_mean'].mean() for p in policies},
            'duration_limitation': 'Selected encounters; selection and clipping may change means. Per-trajectory candidate-draw means/counts are also saved.',
        })
    table(path, 'T13_e4_primary' if endpoints['scenario'][0] == 'primary_nested_family' else 'T15_e4_sensitivity', point_rows)
    table(path, 'T14_e4_paired', contrasts)
    return result


def secondary_probes(path: Path) -> list[dict]:
    """Read-only pre-session day-30/day-60 estimates, explicitly exploratory."""
    daily = pl.read_parquet(path/'trajectories.parquet')
    primary = load_json(path/'metrics.json')['policy_results']
    n = primary[0]['learners']
    indices = resamples(n)
    result = []
    for original in primary:
        policy_daily = daily.filter(pl.col('policy') == original['policy'])
        for day in (30, 60):
            probe = policy_daily.filter(pl.col('day') == day).sort('learner')
            if probe.height != n or probe['learner'].n_unique() != n:
                raise ValueError('Missing registered secondary probe')
            values = probe['retained'].to_numpy()
            low, high = np.quantile(values[indices].mean(axis=1), [.025, .975])
            row = {**original, 'day': day, 'retained_mean': float(values.mean()),
                   'retained_median': float(np.median(values)), 'ci95_low': float(low), 'ci95_high': float(high)}
            for field in ('introduced', 'above_target', 'total_failures', 'backlog'):
                row[field] = float(probe[field].mean())
            row['review_seconds'] = float(probe['total_review_seconds'].mean())
            row['new_seconds'] = float(probe['total_new_seconds'].mean())
            row['total_used'] = row['review_seconds']+row['new_seconds']
            row['total_unused'] = float(policy_daily.filter(pl.col('day') <= day).group_by('learner').agg(
                pl.col('unused_seconds').sum())['unused_seconds'].mean())
            row['actions'] = float(policy_daily.filter(pl.col('day') <= day).group_by('learner').agg(
                pl.col('action_count').sum())['action_count'].mean())
            result.append(row)
    save_json(path/'secondary_probes.json', {'inference': 'exploratory', 'results': result})
    table(path, 'secondary_probes', result)
    name = 'T13_e4_primary' if primary[0]['scenario'] == 'primary_nested_family' else 'T15_e4_sensitivity'
    table(path, name, [row for p in registration()['policies']
                      for row in sorted([r for r in [*primary, *result] if r['policy'] == p], key=lambda r: r['day'])])
    return result
