"""Exploratory extension of the scheduling simulation: planner v2 with and without two-slot composite actions.

This is a sensitivity analysis beside the registered protocol, not part of it. It reuses the hidden learner, the
catalog and the encounter-keyed randomness, and shares none of the registered driver's output. Three policies run on
the same learners and encounters: ``single`` (planner v2 without composites), ``stacked`` (the rate rule) and
``stacked_positive`` (the ablation rule). The attached-slot cost fraction ``alpha`` is a scenario, not a fit.
"""
from __future__ import annotations

import hashlib
import math
import multiprocessing
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import permutations
from pathlib import Path

import polars as pl

from delearn.domain.kinds import CURRENT
from delearn.domain.task import Slot, Task
from delearn.learning.forecast import Candidate, binary_events, outcome_branches
from delearn.learning.policy import estimated_new_seconds
from delearn.learning.stacking import StackingScheduler
from delearn.learning.state import Reducer, initial
from delearn.repro import digest, load_json, save_json, sha256
from delearn.simulation.artifacts import finish, registration, verify
from delearn.simulation.catalog import DAY_MS, ORIGIN_MS, warm_observations
from delearn.simulation.inference import paired, resamples
from delearn.simulation.learner import Learner
from delearn.simulation.randomness import duration, normal, uniform
from delearn.simulation.runner import _assets, write_gzip

POLICIES = ('single', 'stacked', 'stacked_positive')
RULES = {'stacked': 'rate', 'stacked_positive': 'positive'}
CONTRASTS = (('stacked', 'single'), ('stacked_positive', 'single'), ('stacked', 'stacked_positive'))
OUTCOMES = ('weighted_retained', 'retained', 'introduced')  # the metrics that get paired differences
TOTALS = ('actions', 'attachments', 'review_slots', 'introduction_slots', 'time_used', 'review_seconds', 'new_seconds',
          'failures', 'unit_cap_hits', 'lemma_cap_hits')
UNIT_CAP, LEMMA_CAP = 2, 4  # slots per unit and tasks per lemma in one session, as the scheduler enforces them


def scenario(name: str = 'primary_nested_family') -> dict:
    """A registered scenario with its own seed, so the extension does not reuse the registered encounters."""
    protocol = registration()
    base = next(s for s in protocol['scenarios'] if s['name'] == name)
    label = f'{protocol["scheduler_seed_namespace"]}:stacked/{name}'
    return {**base, 'name': 'stacked_' + name, 'seed': int.from_bytes(hashlib.sha256(label.encode()).digest()[:4], 'big')}


def composite_pairs(keys, candidates: list[Candidate]) -> tuple[list[Task], list[Candidate]]:
    """A two-slot typing task for every ordered pair of catalog units of one lemma; each slot carries its unit's own key."""
    skills = {c.unit_id: c.target_skill for c in candidates if c.attached is None}
    by_unit = {k.target_units[0].unit_id: k for k in keys}
    lemmas: dict[str, list[str]] = {}
    for unit_id in sorted(by_unit):
        lemmas.setdefault(by_unit[unit_id].target_units[0].lemma_id, []).append(unit_id)
    tasks = []
    for units in lemmas.values():
        for first, second in permutations(units, 2):
            slots = [Slot(slot_id=slot_id, kind=skills[u], mode='type_form', unit=by_unit[u].target_units[0], choices=[], key=by_unit[u])
                     for slot_id, u in zip('ab', (first, second))]
            tasks.append(Task(registry_id=CURRENT.registry_id, task_id=f'{by_unit[first].exercise_id}+{by_unit[second].exercise_id}',
                              revision=1, status='ready', sentence_with_marker='{a} {b}', slots=slots, bank=None))
    return tasks, [Candidate.composite(task) for task in tasks]


def split_slots(session, lemma_of: dict[str, str]) -> tuple[Counter, Counter]:
    """Slots per unit and tasks per lemma among the session's completed actions."""
    units, lemmas = Counter(), Counter()
    for action in session.completed:
        units.update(action.candidate.unit_ids)
        lemmas.update({lemma_of[u] for u in action.candidate.unit_ids})
    return units, lemmas


def check_action(session, action, now: int, lemma_of: dict[str, str]) -> None:
    """The constraints re-derived from the ledger, independently of the planner's own predicates."""
    item = action.candidate
    if action.cost_seconds > session.remaining_seconds + 1e-10:
        raise AssertionError('Known cost exceeded remaining hard budget')
    units, lemmas = split_slots(session, lemma_of)
    if any(units[u] >= UNIT_CAP for u in item.unit_ids):
        raise AssertionError('Unit cap violated')
    if any(lemmas[lemma] >= LEMMA_CAP for lemma in {lemma_of[u] for u in item.unit_ids}):
        raise AssertionError('Lemma cap violated')
    for unit in item.unit_ids:
        prior = [(i, a) for i, a in enumerate(session.completed) if unit in a.candidate.unit_ids]
        if prior and (now - prior[-1][1].ended_at_ms < 120_000 or len(session.completed) - prior[-1][0] - 1 < 5):
            raise AssertionError('Repeat spacing violated')
    if estimated_new_seconds(action) > session.new_remaining + 1e-10:
        raise AssertionError('New-material dose violated')


def simulate_stacked(*, predictor, keys, tasks, candidates, coefficients, order, warm, learner_id: int, scenario: dict,
                     policy: str, alpha: float | None = None, days: int):
    """One learner under one policy. ``candidates`` holds the one-slot and the composite candidates; ``single`` ignores the latter.

    The driver alone samples truth: for each slot of an action the hidden learner's probability and the slot's own
    encounter draw are taken before any slot updates the learner. The observed events come from the same outcome
    kernel that the planner forecasts with.
    """
    if policy not in POLICIES or not 1 <= days <= 90:
        raise ValueError('Unknown policy or invalid trajectory length')
    seed = scenario['seed']
    factor = math.exp(.3 * normal(seed, learner_id, 'learner', 0, 'half_life_multiplier')) if scenario['multiplier'] else 1.
    hidden = Learner(order, coefficients, curve=scenario['curve'], multiplier=factor)
    reducer = Reducer(predictor, keys, tasks)
    checkpoint = initial(predictor)
    singles = [c for c in candidates if c.attached is None]
    by_unit = {c.unit_id: c for c in singles}
    exposure_ordinals = {u: 0 for u in order}
    for i, event in enumerate(warm):
        unit, end = event['unit_id'], event['end_ms']
        checkpoint, _ = binary_events(reducer, checkpoint, by_unit[unit], event['success'], end, f'warm-{learner_id}-{i}')
        hidden.observe(unit, event['success'], end)
        exposure_ordinals[unit] += 1
    initial_observation_sha = digest(checkpoint.model_dump(mode='json'))
    initial_truth_sha = digest({u: asdict(v) for u, v in hidden.units.items()})
    if policy == 'single':
        scheduler = StackingScheduler(reducer, singles)
    else:
        scheduler = StackingScheduler(reducer, candidates, alpha=alpha, rule=RULES[policy])
    weights = scheduler.weights
    lemma_of = {u: e.unit.lemma_id for u, e in predictor.encodings.items()}
    label = dict(learner=learner_id, policy=policy, alpha=alpha, scenario=scenario['name'])
    daily, actions, cost_cache = [], [], {}
    totals = dict.fromkeys(TOTALS, 0)

    def known_costs():
        costs = {}
        units = {u.unit_id: u for u in checkpoint.model.units}
        for item in singles:
            key = item.unit_id, exposure_ordinals[item.unit_id] + 1
            if key not in cost_cache:
                cost_cache[key] = duration(seed, learner_id, *key, units[item.unit_id].introduced, scenario['variable_duration'])
            costs[item.identity] = cost_cache[key]
        return costs

    for day in range(days + 1):
        now = ORIGIN_MS + day * DAY_MS
        # The probe precedes that day's session, including the last day, which has none.
        probabilities = {u: hidden.probability(u, now) for u in order}
        row = dict(**label, day=day, **hidden.probe(now), weighted_retained=math.fsum(weights[u] * p for u, p in probabilities.items()))
        session_totals = dict.fromkeys(TOTALS, 0)
        if day < days:
            budget = float(0 if day in scenario['missed_days'] else scenario['budget'])
            costs = known_costs()
            session = scheduler.start(checkpoint, session_id=f'learner-{learner_id}-{day}', now_ms=now, budget_seconds=budget,
                                      format_scope='type_form', seed=seed, known_costs=costs)
            review = new = 0.
            while session.remaining_seconds > 0:
                selected = scheduler.choose(session, checkpoint, now, costs)
                session = selected.session
                if selected.action is None:
                    break
                action = selected.action
                item = action.candidate
                check_action(session, action, now, lemma_of)
                slots = [(u, exposure_ordinals[u] + 1) for u in item.unit_ids]
                truth = [hidden.probability(u, now) for u, _ in slots]
                draws = [uniform(seed, learner_id, u, ordinal, 'response') for u, ordinal in slots]
                outcomes = [draw < p for draw, p in zip(draws, truth)]
                end = now + round(action.cost_seconds * 1000)
                # Branches are ordered (anchor, attached) failure/failure, failure/success, success/failure, success/success.
                branch = outcome_branches(reducer, checkpoint, item, now, end, f'action-{learner_id}-{day}-{len(session.completed)}')[
                    sum(2 ** (len(outcomes) - 1 - i) * ok for i, ok in enumerate(outcomes))]
                for event in branch.events:
                    checkpoint = reducer.advance(checkpoint, event)
                for (unit, ordinal), ok in zip(slots, outcomes):
                    hidden.observe(unit, ok, end)
                    exposure_ordinals[unit] = ordinal
                attached = action.attached
                actions.append(dict(
                    **label, day=day, action_number=len(actions), unit_id=item.unit_id, exposure_ordinal=slots[0][1],
                    response_uniform=draws[0], true_probability=truth[0], success=outcomes[0], action_kind=action.action_kind,
                    attached_unit_id=attached and item.attached.unit_id, attached_exposure_ordinal=attached and slots[1][1],
                    attached_response_uniform=attached and draws[1], attached_true_probability=attached and truth[1],
                    attached_success=attached and outcomes[1], attached_action_kind=attached and attached.action_kind,
                    start_ms=now, end_ms=end, actual_seconds=action.cost_seconds, attached_seconds=attached and attached.cost_seconds,
                    aging_override=selected.aging_override, predicted_gain=action.gain, decision_id=selected.decision.id,
                    event_prefix_sha256=checkpoint.model.event_prefix_sha256))
                new_part = action.cost_seconds * (estimated_new_seconds(action) / action.cost_seconds)
                new += new_part
                review += action.cost_seconds - new_part
                kinds = Counter([action.action_kind, *([attached.action_kind] if attached else [])])
                session_totals['introduction_slots'] += kinds['introduction']
                session_totals['review_slots'] += kinds['review']
                session_totals['attachments'] += int(attached is not None)
                session_totals['failures'] += outcomes.count(False)
                session = scheduler.complete(session, selected, ended_at_ms=end, actual_active_seconds=action.cost_seconds, known_cost=True)
                now = end
                costs = known_costs()
            if not (math.isclose(review + new, session.accounted_active_seconds, abs_tol=1e-9)
                    and math.isclose(new, session.new_spent_seconds, abs_tol=1e-9)):
                raise AssertionError('Review and new seconds do not add up to the accounted time')
            units, lemmas = split_slots(session, lemma_of)
            session_totals.update(actions=len(session.completed), time_used=session.accounted_active_seconds, review_seconds=review,
                                  new_seconds=new, unit_cap_hits=sum(n >= UNIT_CAP for n in units.values()),
                                  lemma_cap_hits=sum(n >= LEMMA_CAP for n in lemmas.values()))
        daily.append({**row, **session_totals})
        for name, value in session_totals.items():
            totals[name] += value
    endpoint = {**daily[-1], **totals, 'initial_observation_sha256': initial_observation_sha, 'initial_truth_sha256': initial_truth_sha,
                'final_checkpoint_sha256': digest(checkpoint.model_dump(mode='json'))}
    return daily, actions, endpoint


_WORKER_ASSETS = None


def _extended_assets(fit_dir: Path, catalog_dir: Path, scheduler_fit_dir: Path | None = None):
    records, _, keys, candidates, predictor, coefficients, pool = _assets(fit_dir, catalog_dir, scheduler_fit_dir)
    tasks, composites = composite_pairs(keys, candidates)
    return records, keys, tasks, [*candidates, *composites], predictor, coefficients, pool


def _initialize_worker(fit_dir: Path, catalog_dir: Path, scheduler_fit_dir: Path | None = None):
    global _WORKER_ASSETS
    _WORKER_ASSETS = _extended_assets(fit_dir, catalog_dir, scheduler_fit_dir)


def _worker(task):
    return _one_learner(task, _WORKER_ASSETS)


def variants(alphas: list[float]) -> list[tuple[str, float | None]]:
    """``single`` once, then both stacked rules at every alpha."""
    return [('single', None)] + [(policy, alpha) for alpha in alphas for policy in RULES]


def _one_learner(task, assets):
    path, scenario, learner, alphas, days = task
    records, keys, tasks, candidates, predictor, coefficients, pool = assets
    order, warm, sources = warm_observations(records, pool, scenario['seed'], learner, scenario['cold'])
    learner_path = path / 'trajectories' / f'learner-{learner:04d}'
    learner_path.mkdir(parents=True)
    write_gzip(learner_path / 'initial.json.gz', dict(catalog_order=order, warm_events=warm, source_rows=sources))
    daily, endpoints, checks, seconds = [], [], set(), []
    for policy, alpha in variants(alphas):
        started = time.perf_counter()
        rows, actions, endpoint = simulate_stacked(predictor=predictor, keys=keys, tasks=tasks, candidates=candidates,
            coefficients=coefficients, order=order, warm=warm, learner_id=learner, scenario=scenario, policy=policy, alpha=alpha, days=days)
        seconds.append(dict(learner=learner, policy=policy, alpha=alpha, elapsed_seconds=time.perf_counter() - started,
                            actions=endpoint['actions']))
        if actions:
            name = policy if alpha is None else f'{policy}-{alpha:g}'
            pl.DataFrame(actions, infer_schema_length=None).write_parquet(learner_path / f'{name}-actions.parquet')
        checks.add((endpoint['initial_observation_sha256'], endpoint['initial_truth_sha256']))
        daily += rows
        endpoints.append(endpoint)
        print(f'learner={learner} policy={policy} alpha={alpha} actions={endpoint["actions"]} attachments={endpoint["attachments"]} '
              f'weighted_retained={endpoint["weighted_retained"]:.4f} elapsed={seconds[-1]["elapsed_seconds"]:.3f}s', flush=True)
    if len(checks) != 1:
        raise AssertionError('Policies did not receive identical initial states')
    return daily, endpoints, seconds


def summarize(endpoints: pl.DataFrame, alphas: list[float]) -> dict:
    """Means per policy and paired differences per alpha, with percentile intervals over resampled whole learners.

    One resample of learners serves every contrast, metric and alpha, so a learner's differences move together.
    """
    indices = resamples(endpoints['learner'].n_unique())
    single = endpoints.filter(pl.col('policy') == 'single').sort('learner')
    result = {}
    for alpha in alphas:
        by_policy = {'single': single, **{p: endpoints.filter((pl.col('policy') == p) & (pl.col('alpha') == alpha)).sort('learner')
                                          for p in RULES}}
        means = {}
        for policy, frame in by_policy.items():
            means[policy] = {name: float(frame[name].mean()) for name in (*OUTCOMES, *TOTALS)}
            means[policy]['attachment_rate'] = float(frame['attachments'].sum() / frame['actions'].sum())
        differences = {}
        for left, right in CONTRASTS:
            differences[f'{left} - {right}'] = {}
            for name in OUTCOMES:
                inference, _ = paired(by_policy[left][name].to_numpy(), by_policy[right][name].to_numpy(), indices)
                differences[f'{left} - {right}'][name] = {key: inference[key] for key in ('mean_difference', 'ci95_low', 'ci95_high')}
        result[f'{alpha:g}'] = dict(means=means, differences=differences)
    return dict(learners=endpoints['learner'].n_unique(), bootstrap_draws=len(indices), uncertainty_unit='virtual_learner',
                alphas=result)


def table(summary: dict) -> str:
    """The per-alpha summary as text: paired differences of the weighted retained value and the attachment rates."""
    lines = []
    for alpha, entry in summary['alphas'].items():
        lines.append(f'alpha {alpha}: weighted retained (mean over {summary["learners"]} learners, 95% bootstrap interval)')
        for contrast, outcomes in entry['differences'].items():
            d = outcomes['weighted_retained']
            lines.append(f'  {contrast:<28}{d["mean_difference"]:+.4f}  [{d["ci95_low"]:+.4f}, {d["ci95_high"]:+.4f}]')
        for policy, means in entry['means'].items():
            lines.append(f'  {policy:<18} weighted {means["weighted_retained"]:.4f}  introduced {means["introduced"]:.2f}  '
                         f'tasks {means["actions"]:.1f}  attachments {means["attachments"]:.1f}  rate {means["attachment_rate"]:.3f}')
    return '\n'.join(lines)


def run_stacked(path: Path, fit_dir: Path, catalog_dir: Path, learners: list[int], *, days: int, alphas: list[float], workers: int = 1,
                scheduler_fit_dir: Path | None = None):
    if (not learners or len(learners) != len(set(learners)) or min(learners) < 0 or len(learners) < 2 or not 1 <= days <= 90
            or not alphas or len(alphas) != len(set(alphas)) or not all(0 < a <= 1 for a in alphas)):
        raise ValueError('Invalid learner panel, trajectory length or attached-slot cost fractions')
    if type(workers) is not int or not 1 <= workers <= 14:
        raise ValueError('Worker count must be in 1..14')
    verify(fit_dir)
    verify(catalog_dir)
    if scheduler_fit_dir is not None:
        verify(scheduler_fit_dir)
    for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'POLARS_MAX_THREADS'):
        os.environ[variable] = '1'
    chosen = scenario()
    tasks = [(path, chosen, learner, alphas, days) for learner in learners]
    started = time.perf_counter()
    if workers == 1:
        assets = _extended_assets(fit_dir, catalog_dir, scheduler_fit_dir)
        results = [_one_learner(task, assets) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=multiprocessing.get_context('spawn'),
                                 initializer=_initialize_worker, initargs=(fit_dir, catalog_dir, scheduler_fit_dir)) as executor:
            results = list(executor.map(_worker, tasks))
    daily = pl.DataFrame([row for r in results for row in r[0]], infer_schema_length=None)
    endpoints = pl.DataFrame([row for r in results for row in r[1]], infer_schema_length=None)
    measurements = [row for r in results for row in r[2]]
    daily.write_parquet(path / 'daily.parquet')
    endpoints.write_parquet(path / 'endpoints.parquet')
    summary = summarize(endpoints, alphas)
    save_json(path / 'summary.json', summary)
    elapsed = time.perf_counter() - started
    completed = sum(r['actions'] for r in measurements)
    save_json(path / 'benchmark.json', dict(elapsed_seconds=elapsed, completed_actions=completed, actions_per_second=completed / elapsed,
                                            workers=workers, per_trajectory=measurements))
    resolved = dict(scenario=chosen, learners=learners, days=days, alphas=alphas, policies=list(POLICIES),
                    rules=RULES, fit_manifest_sha256=sha256(fit_dir / 'manifest.json'),
                    catalog_manifest_sha256=sha256(catalog_dir / 'manifest.json'),
                    forecast_kernel='binary_recall_v2', status='exploratory, outside the registered protocol')
    if scheduler_fit_dir is not None:
        resolved.update(scheduler_model_sha256=sha256(scheduler_fit_dir / 'scheduler/model.json'),
                        scheduler_model_family=load_json(scheduler_fit_dir / 'scheduler/model.json')['family'])
    save_json(path / 'resolved.json', resolved)
    finish(path, learners=len(learners), days=days, alphas=alphas, scenario=chosen['name'], forecast_kernel='binary_recall_v2')
    print(table(summary))
    print(f'elapsed={elapsed:.1f}s actions={completed} actions_per_second={completed / elapsed:.2f} workers={workers}')
    return summary
