"""Independent ledger assertions on saved action evidence, not policy predicates."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import json

import polars as pl

from delearn.repro import load_json
from delearn.simulation.artifacts import registration


def validate_saved(path: Path) -> dict:
    checked_sessions = checked_actions = 0
    for daily_file in sorted(path.rglob('*-daily.parquet')):
        daily = pl.read_parquet(daily_file)
        if daily.filter((pl.col('time_used') > pl.col('budget_seconds')+1e-9) |
                        (pl.col('new_seconds') > pl.col('new_cap_seconds')+1e-9) |
                        (pl.col('unused_seconds') < -1e-9)).height:
            raise ValueError('Saved daily budget or dose violation')
        action_file = daily_file.with_name(daily_file.name.replace('-daily.parquet', '-actions.parquet'))
        if not action_file.exists():
            if daily['action_count'].sum() != 0:
                raise ValueError('Missing action evidence')
            continue
        actions = pl.read_parquet(action_file)
        for day in sorted(actions['day'].unique()):
            rows = actions.filter(pl.col('day') == day).sort('action_number').to_dicts()
            units, lemmas, seen = Counter(), Counter(), {}
            for i, row in enumerate(rows):
                unit = row['unit_id']
                lemma = unit.split('|', 1)[0]
                if units[unit] >= 2 or lemmas[lemma] >= 4:
                    raise ValueError('Saved unit or lemma cap violation')
                if unit in seen:
                    position, end = seen[unit]
                    if row['start_ms']-end < 120_000 or i-position-1 < 5:
                        raise ValueError('Saved repeat spacing violation')
                decision = json.loads(row['decision_json'])
                if row['actual_seconds'] > decision['remaining_seconds']+1e-9:
                    raise ValueError('Saved cost exceeds remaining budget')
                if row['actual_seconds'] != row['reserved_seconds'] or row['end_ms']-row['start_ms'] != round(row['actual_seconds']*1000):
                    raise ValueError('Known duration or action clock differs')
                if row['action_kind'] == 'introduction' and row['success']:
                    raise ValueError('Never-taught item had unaided recall')
                if i and row['start_ms'] < rows[i-1]['end_ms']:
                    raise ValueError('Overlapping actions')
                units[unit] += 1; lemmas[lemma] += 1; seen[unit] = (i, row['end_ms'])
                checked_actions += 1
            ledger = daily.filter(pl.col('day') == day+1)
            if ledger.height != 1 or abs(ledger['time_used'][0]-sum(r['actual_seconds'] for r in rows)) > 1e-8:
                raise ValueError('Action cost sum differs from daily allocation ledger')
            checked_sessions += 1
    resolved = [*path.rglob('resolved.json')]
    for file in resolved:
        config = load_json(file)
        if config['days'] == 90:
            endpoints = pl.read_parquet(file.with_name('endpoints.parquet'))
            if endpoints.height != len(config['learners'])*len(config['policies']) or set(endpoints['day']) != {90}:
                raise ValueError('Missing complete terminal trajectories')
    return dict(checked_sessions=checked_sessions, checked_actions=checked_actions,
                time_violations=0, anti_loop_violations=0,
                limitations='Saved-ledger engineering checks do not establish human learning efficacy.')
