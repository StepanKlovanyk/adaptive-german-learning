"""Figures from saved evidence only, with numerical source/hash sidecars."""
from __future__ import annotations
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from delearn.repro import load_json, save_json, sha256
from delearn.simulation.inference import resamples


def figures(path: Path):
    plt.rcParams['svg.hashsalt'] = 'scheduling-simulation-v1'
    daily = pl.read_parquet(path/'trajectories.parquet')
    output = path/'figures'
    output.mkdir(exist_ok=True)
    series = []
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for policy, style in zip(('proposed', 'leitner', 'fixed'), ('-', '--', ':'), strict=True):
        frame = daily.filter(pl.col('policy') == policy).sort('learner', 'day')
        days = sorted(frame['day'].unique())
        n = frame['learner'].n_unique()
        indices = resamples(n)
        values, low, high = [], [], []
        for day in days:
            sample = frame.filter(pl.col('day') == day).sort('learner')['retained'].to_numpy()
            values.append(float(sample.mean()))
            l, h = np.quantile(sample[indices].mean(axis=1), [.025, .975])
            low.append(float(l)); high.append(float(h))
        ax.plot(days, values, linestyle=style, label=policy)
        ax.fill_between(days, low, high, alpha=.12)
        series.append(dict(policy=policy, days=days, mean=values, ci95_low=low, ci95_high=high))
    ax.set(xlabel='Simulated day (before next session)', ylabel='True expected retained items', title='Conditional simulated retention')
    ax.legend(); fig.tight_layout()
    fig.savefig(output/'F11_e4_retained_over_time.svg', metadata={'Date': None}); plt.close(fig)
    save_json(output/'F11_e4_retained_over_time.json', dict(source_sha256=sha256(path/'trajectories.parquet'),
        uncertainty='5000 paired learner-cluster resamples; approximate conditional 95% percentile intervals', series=series))
    allocation = []
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    for ax, policy in zip(axes, ('proposed', 'leitner', 'fixed'), strict=True):
        frame = daily.filter(pl.col('policy') == policy).group_by('day').agg(
            pl.col('new_seconds', 'review_seconds', 'unused_seconds', 'budget_seconds').mean()).sort('day')
        for key, style in zip(('new_seconds', 'review_seconds', 'unused_seconds'), ('-', '--', ':'), strict=True):
            ax.plot(frame['day'].to_list(), frame[key].to_list(), linestyle=style, label=key)
        ax.plot(frame['day'].to_list(), frame['budget_seconds'].to_list(), color='black', alpha=.5, label='budget')
        ax.set(ylabel='Mean seconds', title=policy); ax.legend(fontsize=7, ncols=4)
        allocation.append(dict(policy=policy, values=frame.to_dicts()))
    axes[-1].set_xlabel('Session day + 1'); fig.tight_layout()
    fig.savefig(output/'F12_e4_time_allocation.svg', metadata={'Date': None}); plt.close(fig)
    save_json(output/'F12_e4_time_allocation.json', dict(source_sha256=sha256(path/'trajectories.parquet'),
              uncertainty='Descriptive realized allocation means; no claim of matched introduction dose.', series=allocation))


def sensitivity_figure(path: Path):
    series = []
    for child in sorted(path.iterdir()):
        if child.is_dir() and (child/'metrics.json').exists():
            for contrast in load_json(child/'metrics.json')['contrasts']:
                series.append(dict(scenario=child.name, contrast=contrast['contrast'], mean=contrast['mean_difference'],
                                   low=contrast['ci95_low'], high=contrast['ci95_high'], source_sha256=sha256(child/'metrics.json')))
    if not series:
        raise ValueError('No completed sensitivity result; cannot emit an empty success plot')
    plt.rcParams['svg.hashsalt'] = 'scheduling-simulation-v1'
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, row in enumerate(series):
        ax.errorbar(row['mean'], i, xerr=[[row['mean']-row['low']], [row['high']-row['mean']]],
                    fmt='o' if row['contrast'].endswith('leitner') else 's', color='black')
    ax.set_yticks(range(len(series)), [r['scenario']+' / '+r['contrast'] for r in series])
    ax.axvline(0, color='gray', linestyle='--'); ax.set_xlabel('Paired retained-item difference at day 90 (exploratory)')
    fig.tight_layout(); fig.savefig(path/'F13_e4_sensitivity.svg', metadata={'Date': None}); plt.close(fig)
    save_json(path/'F13_e4_sensitivity.json', dict(uncertainty='5000 learner-cluster paired resamples; conditional approximate 95% percentile intervals', series=series))
