"""Memory-bounded simulation driver; truth is confined to this side of the boundary."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import multiprocessing
import os
from dataclasses import asdict
import gzip
import json
import math
from pathlib import Path
import time

import polars as pl
import psutil

from delearn.learning.forecast import binary_events
from delearn.learning.policy import Scheduler
from delearn.learning.state import Reducer, initial
from delearn.repro import canonical, digest, load_json, save_json, sha256
from delearn.simulation.artifacts import finish, registration, verify
from delearn.simulation.catalog import DAY_MS, ORIGIN_MS, load_catalog, load_predictor, warm_observations
from delearn.simulation.learner import Learner
from delearn.simulation.policies import Baseline, ObservationPredictor
from delearn.simulation.randomness import duration, normal, uniform


def write_gzip(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as stream:
        with gzip.GzipFile(filename='', mode='wb', fileobj=stream, mtime=0) as compressed:
            compressed.write(canonical(value))


def check_completed(session, action, now: int, budget: float):
    if action.cost_seconds > session.remaining_seconds + 1e-10:
        raise AssertionError('Known cost exceeded remaining hard budget')
    unit = action.candidate.unit_id
    prior = [(i, a) for i, a in enumerate(session.completed) if a.candidate.unit_id == unit]
    if len(prior) >= 2:
        raise AssertionError('Unit cap violated')
    if prior:
        i, previous = prior[-1]
        if now-previous.ended_at_ms < 120_000 or len(session.completed)-i-1 < 5:
            raise AssertionError('Repeat spacing violated')
    if action.action_kind == 'introduction' and (action.cost_seconds > session.new_remaining + 1e-10 or
            action.cost_seconds+session.review_reservation > session.remaining_seconds+1e-10):
        raise AssertionError('Introduction dose or protected review reservation violated')
    if session.accounted_active_seconds+action.cost_seconds > budget+1e-10:
        raise AssertionError('Action would overshoot budget')


def simulate_policy(*, records, encodings, keys, candidates, predictor, coefficients, order, warm,
                    learner_id: int, scenario: dict, policy: str, interval: float, days: int = 90):
    """Only the driver samples true outcomes; Scheduler receives no Learner object."""
    if policy not in registration()['policies'] or not 1 <= days <= 90:
        raise ValueError('Unknown policy or invalid trajectory length')
    seed = scenario['seed']
    factor = math.exp(.3*normal(seed, learner_id, 'learner', 0, 'half_life_multiplier')) if scenario['multiplier'] else 1.
    hidden = Learner(order, coefficients, curve=scenario['curve'], multiplier=factor)
    observation = (ObservationPredictor(predictor, policy, interval) if policy in {'leitner', 'fixed'} else predictor)
    reducer = Reducer(observation, keys)
    checkpoint = initial(observation)
    by_unit = {c.unit_id: c for c in candidates}
    exposure_ordinals = {u: 0 for u in order}
    # Replay identical ordered observations through each policy's own state.
    for i, event in enumerate(warm):
        unit, end = event['unit_id'], event['end_ms']
        checkpoint, _ = binary_events(reducer, checkpoint, by_unit[unit], event['success'], end, f'warm-{learner_id}-{i}')
        hidden.observe(unit, event['success'], end)
        exposure_ordinals[unit] += 1
        if isinstance(observation, ObservationPredictor):
            observation.observe(unit, event['success'], end)
    initial_observation_sha = digest(checkpoint.model_dump(mode='json'))
    initial_truth_sha = digest({u: asdict(v) for u, v in hidden.units.items()})
    scheduler = Baseline(reducer, candidates, order) if policy in {'leitner', 'fixed'} else Scheduler(reducer, candidates)
    daily, actions, probes = [], [], []
    total_failures = total_review = total_new = 0
    cost_cache = {}
    peak_rss = psutil.Process().memory_info().rss
    for day in range(days+1):
        now = ORIGIN_MS+day*DAY_MS
        # The probe is before that day's session, including day 90 with no session.
        before = digest({u: asdict(v) for u, v in hidden.units.items()})
        probe = hidden.probe(now)
        if digest({u: asdict(v) for u, v in hidden.units.items()}) != before:
            raise AssertionError('Evaluation changed hidden state')
        probes.append(dict(learner=learner_id, policy=policy, scenario=scenario['name'], day=day, **probe))
        if day == days:
            break
        budget = float(0 if day in scenario['missed_days'] else scenario['budget'])

        def known_costs():
            costs = {}
            units = {u.unit_id: u for u in checkpoint.model.units}
            for item in candidates:
                unit, ordinal = item.unit_id, exposure_ordinals[item.unit_id]+1
                key = unit, ordinal
                if key not in cost_cache:
                    cost_cache[key] = duration(seed, learner_id, unit, ordinal, units[unit].introduced, scenario['variable_duration'])
                costs[item.identity] = cost_cache[key]
            return costs

        costs = known_costs()
        session = scheduler.start(checkpoint, session_id=f'learner-{learner_id}-{policy}-{day}', now_ms=now,
                                  budget_seconds=budget, format_scope='type_form', seed=seed, known_costs=costs)
        failures = repeated = aging = 0
        while session.remaining_seconds > 0:
            selected = scheduler.choose(session, checkpoint, now, costs)
            session = selected.session
            if selected.action is None:
                break
            action = selected.action
            check_completed(session, action, now, budget)
            unit = action.candidate.unit_id
            lemma = predictor.encodings[unit].unit.lemma_id
            if sum(predictor.encodings[a.candidate.unit_id].unit.lemma_id == lemma for a in session.completed) >= 4:
                raise AssertionError('Lemma cap violated')
            ordinal = exposure_ordinals[unit]+1
            probability = hidden.probability(unit, now)
            draw = uniform(seed, learner_id, unit, ordinal, 'response')
            success = draw < probability
            end = now+round(action.cost_seconds*1000)
            checkpoint, events = binary_events(reducer, checkpoint, action.candidate, success, end,
                                               f'action-{learner_id}-{policy}-{day}-{len(session.completed)}')
            hidden.observe(unit, success, end)
            if isinstance(observation, ObservationPredictor):
                observation.observe(unit, success, end)
            repeated += int(any(a.candidate.unit_id == unit for a in session.completed))
            aging += int(selected.aging_override)
            failures += int(not success)
            actions.append(dict(learner=learner_id, scenario=scenario['name'], policy=policy, day=day,
                                action_number=len(actions), unit_id=unit, exposure_ordinal=ordinal,
                                crn_version='sha256-encounter-v1', channel='response', response_uniform=draw,
                                true_probability=probability, success=success, start_ms=now, end_ms=end,
                                action_kind=action.action_kind, actual_seconds=action.cost_seconds,
                                reserved_seconds=action.cost_seconds, feedback_active_seconds_included=True,
                                event_prefix_sha256=checkpoint.model.event_prefix_sha256,
                                decision_json=json.dumps(selected.decision.model_dump(mode='json'), ensure_ascii=False, separators=(',', ':'))))
            session = scheduler.complete(session, selected, ended_at_ms=end, actual_active_seconds=action.cost_seconds, known_cost=True)
            exposure_ordinals[unit] = ordinal
            now = end
            costs = known_costs()
        review = math.fsum(a.duration.active_seconds for a in session.completed if a.action_kind == 'review')
        new = session.new_spent_seconds
        total_failures += failures
        total_review += review
        total_new += new
        # Post-session daily trajectory; primary probes are separately identified.
        post = hidden.probe(ORIGIN_MS+(day+1)*DAY_MS)
        backlog = sum(observation.due_at_ms(checkpoint.model, u.unit_id) <= ORIGIN_MS+(day+1)*DAY_MS
                      for u in checkpoint.model.units if u.introduced)
        daily.append(dict(learner=learner_id, policy=policy, scenario=scenario['name'], day=day+1, **post,
                          budget_seconds=budget, time_used=review+new, review_seconds=review, new_seconds=new,
                          unused_seconds=budget-review-new, failures=failures, total_failures=total_failures,
                          backlog=backlog, initial_backlog_seconds=session.initial_backlog_seconds,
                          new_cap_seconds=session.new_cap_seconds, repeated_units=repeated,
                          aging_overrides=aging, blocked_reservations=len(session.released_reasons),
                          reservation_releases_json=json.dumps(session.released_reasons, sort_keys=True),
                          total_review_seconds=total_review, total_new_seconds=total_new,
                          action_count=len(session.completed), decision_trace=f'trajectories/learner-{learner_id:04d}/{policy}-actions.parquet'))
        peak_rss = max(peak_rss, psutil.Process().memory_info().rss)
    endpoint = {**probes[-1], 'total_failures': total_failures, 'review_seconds': total_review, 'new_seconds': total_new,
                'total_used': total_review+total_new, 'total_unused': sum(r['unused_seconds'] for r in daily),
                'backlog': daily[-1]['backlog'] if daily else 0,
                'initial_observation_sha256': initial_observation_sha, 'initial_truth_sha256': initial_truth_sha,
                'final_checkpoint_sha256': digest(checkpoint.model_dump(mode='json')),
                'factor': factor, 'peak_rss_bytes': peak_rss, 'actions': len(actions),
                'time_violations': 0, 'anti_loop_violations': 0,
                'true_half_life_catalog_mean': math.fsum(u.half_life for u in hidden.units.values())/len(hidden.units),
                'true_half_life_lower_count': sum(abs(u.half_life-15/1440) < 1e-12 for u in hidden.units.values()),
                'true_half_life_upper_count': sum(abs(u.half_life-274) < 1e-12 for u in hidden.units.values()),
                'candidate_duration_mean': math.fsum(cost_cache.values())/len(cost_cache) if cost_cache else None,
                'sampled_candidate_encounters': len(cost_cache),
                'actual_review_duration_mean': total_review/sum(a['action_kind'] == 'review' for a in actions)
                    if any(a['action_kind'] == 'review' for a in actions) else None,
                'actual_introduction_duration_mean': total_new/sum(a['action_kind'] == 'introduction' for a in actions)
                    if any(a['action_kind'] == 'introduction' for a in actions) else None}
    return daily, actions, probes, endpoint, checkpoint


_WORKER_ASSETS = None


def _assets(fit_dir: Path, catalog_dir: Path, scheduler_fit_dir: Path | None = None):
    records, encodings, keys, candidates = load_catalog(catalog_dir)
    if len(records) != registration()['catalog_units'] or len({c.unit_id for c in candidates}) != len(records):
        raise ValueError('Registered simulation requires the complete unique frozen catalog')
    # Only the exploratory option may bring the monotone model, so it can never run unmarked.
    predictor = load_predictor(fit_dir if scheduler_fit_dir is None else scheduler_fit_dir, 'scheduler', encodings,
                               monotone=scheduler_fit_dir is not None)
    true_predictor = load_predictor(fit_dir, 'simulator', encodings)
    if true_predictor.names != ('bias', 'unit_success', 'unit_failure'):
        raise ValueError('Wrong hidden feature family')
    pool = defaultdict(list)
    for row in pl.read_parquet(catalog_dir/'warm_pool.parquet').iter_rows(named=True):
        pool[row['lexeme_string']].append(row)
    return records, encodings, keys, candidates, predictor, true_predictor.coefficients, pool


def _initialize_worker(fit_dir: Path, catalog_dir: Path, scheduler_fit_dir: Path | None = None):
    global _WORKER_ASSETS
    _WORKER_ASSETS = _assets(fit_dir, catalog_dir, scheduler_fit_dir)


def _worker(task):
    return _one_learner(task, _WORKER_ASSETS)


def _one_learner(task, assets):
    path, scenario, learner, interval, policies, days = task
    records, encodings, keys, candidates, predictor, coefficients, pool = assets
    order, warm, sources = warm_observations(records, pool, scenario['seed'], learner, scenario['cold'])
    if len({e['unit_id'] for e in warm}) != (0 if scenario['cold'] else registration()['warm_units']):
        raise ValueError('Warm observation history does not introduce the registered inventory')
    learner_path = path/'trajectories'/f'learner-{learner:04d}'
    learner_path.mkdir(parents=True)
    write_gzip(learner_path/'initial.json.gz', dict(catalog_order=order, warm_events=warm, source_rows=sources))
    endpoints, measurements, checks = [], [], []
    for policy in policies:
        t0 = time.perf_counter()
        daily, actions, probes, endpoint, checkpoint = simulate_policy(records=records, encodings=encodings, keys=keys,
            candidates=candidates, predictor=predictor, coefficients=coefficients, order=order, warm=warm,
            learner_id=learner, scenario=scenario, policy=policy, interval=interval, days=days)
        peak = endpoint.pop('peak_rss_bytes')
        measurements.append(dict(learner=learner, policy=policy, elapsed_seconds=time.perf_counter()-t0,
                                 peak_rss_bytes=peak, actions=endpoint['actions']))
        pl.DataFrame(daily).write_parquet(learner_path/f'{policy}-daily.parquet')
        if actions:
            pl.DataFrame(actions).write_parquet(learner_path/f'{policy}-actions.parquet')
        else:
            save_json(learner_path/f'{policy}-no-actions.json', {'actions': 0})
        pl.DataFrame(probes).write_parquet(learner_path/f'{policy}-probes.parquet')
        write_gzip(learner_path/f'{policy}-checkpoint.json.gz', checkpoint.model_dump(mode='json'))
        save_json(learner_path/f'{policy}-endpoint.json', endpoint)
        checks.append((endpoint['initial_observation_sha256'], endpoint['initial_truth_sha256']))
        endpoints.append(endpoint)
        print(f'{scenario["name"]} learner={learner} policy={policy} actions={endpoint["actions"]} retained={endpoint["retained"]:.6f} elapsed={measurements[-1]["elapsed_seconds"]:.3f}s', flush=True)
    if len(set(checks)) != 1:
        raise AssertionError('Policies did not receive identical initial states')
    return endpoints, measurements


def _parallel(tasks, workers, fit_dir, catalog_dir, resources, scheduler_fit_dir=None):
    # At most one in-flight learner per worker. No all-cohort event logs or
    # checkpoints cross process boundaries; workers flush their own evidence.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=_initialize_worker, initargs=(fit_dir, catalog_dir, scheduler_fit_dir)) as executor:
        iterator = iter(enumerate(tasks))
        pending = {executor.submit(_worker, task): index for index, task in [next(iterator) for _ in range(min(workers, len(tasks)))]}
        try:
            while pending:
                done, _ = wait(pending, timeout=.5, return_when=FIRST_COMPLETED)
                parent = psutil.Process()
                rss = parent.memory_info().rss
                for child in parent.children(recursive=True):
                    try:
                        rss += child.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                resources['sampled_aggregate_peak_rss_bytes'] = max(resources['sampled_aggregate_peak_rss_bytes'], rss)
                for future in done:
                    index = pending.pop(future)
                    yield index, future.result()
                    next_task = next(iterator, None)
                    if next_task is not None:
                        position, task = next_task
                        pending[executor.submit(_worker, task)] = position
        finally:
            for future in pending:
                future.cancel()
            executor.shutdown(wait=True, cancel_futures=True)


def run_panel(path: Path, fit_dir: Path, catalog_dir: Path, scenario: dict, learners: list[int], *,
              interval: float, policies: list[str] | None = None, days: int = 90, finalize: bool = True,
              workers: int = 1, scheduler_fit_dir: Path | None = None):
    selected_policies = registration()['policies'] if policies is None else policies
    if (not learners or len(learners) != len(set(learners)) or min(learners) < 0
            or not selected_policies or len(selected_policies) != len(set(selected_policies))
            or not set(selected_policies) <= set(registration()['policies']) or interval not in (1., 3., 7., 14.)):
        raise ValueError('Invalid learner panel, policies or fixed interval')
    if type(workers) is not int or not 1 <= workers <= 14:
        raise ValueError('Worker count must be in 1..14')
    verify(fit_dir)
    verify(catalog_dir)
    if scheduler_fit_dir is not None:
        verify(scheduler_fit_dir)
    for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'POLARS_MAX_THREADS'):
        os.environ[variable] = '1'
    assets = _assets(fit_dir, catalog_dir, scheduler_fit_dir)
    tasks = [(path, scenario, learner, interval, selected_policies, days) for learner in learners]
    started = time.perf_counter()
    results = [None]*len(learners)
    resources = {'sampled_aggregate_peak_rss_bytes': psutil.Process().memory_info().rss}
    stream = (enumerate(_one_learner(task, assets) for task in tasks) if workers == 1 else
              _parallel(tasks, min(workers, len(tasks)), fit_dir, catalog_dir, resources, scheduler_fit_dir))
    for completed, (index, result) in enumerate(stream, 1):
        results[index] = result
        save_json(path/'progress.json', {'completed_learners': completed, 'planned_learners': len(learners)})
    endpoints = [row for result in results for row in result[0]]
    measurements = [row for result in results for row in result[1]]
    pl.DataFrame(endpoints).write_parquet(path / 'endpoints.parquet')
    pl.concat([pl.read_parquet(p) for p in sorted((path / 'trajectories').rglob('*-daily.parquet'))]).write_parquet(path / 'trajectories.parquet')
    elapsed = time.perf_counter()-started
    save_json(path / 'benchmark.json', {'elapsed_seconds': elapsed, 'completed_actions': sum(r['actions'] for r in measurements),
              'actions_per_second': sum(r['actions'] for r in measurements)/elapsed, 'per_trajectory': measurements,
              'workers': workers, 'summed_trajectory_seconds': sum(r['elapsed_seconds'] for r in measurements),
              'sampled_aggregate_peak_rss_bytes': max(resources['sampled_aggregate_peak_rss_bytes'], psutil.Process().memory_info().rss),
              'aggregate_memory_sampling_seconds': .5 if workers > 1 else None,
              'peak_rss_bytes': max((r['peak_rss_bytes'] for r in measurements), default=0),
              'warmup_excluded_from_action_count_but_included_in_wall_seconds': True})
    resolved = dict(scenario=scenario, learners=learners, days=days, fixed_interval=interval,
                    policies=selected_policies, fit_manifest_sha256=sha256(fit_dir/'manifest.json'),
                    catalog_manifest_sha256=sha256(catalog_dir/'manifest.json'),
                    simulator_model_sha256=sha256(fit_dir/'simulator/model.json'),
                    scheduler_model_sha256=sha256(fit_dir/'scheduler/model.json'),
                    scheduler_calibration='identity', model_relation='nested HLR family, disjoint fitted users')
    if scheduler_fit_dir is not None:
        resolved.update(scheduler_model_sha256=sha256(scheduler_fit_dir/'scheduler/model.json'),
                        scheduler_model_family=load_json(scheduler_fit_dir/'scheduler/model.json')['family'],
                        status='exploratory, outside the registered protocol')
    save_json(path / 'resolved.json', resolved)
    if finalize:
        finish(path, learners=len(learners), days=days, scenario=scenario['name'],
               forecast_kernel='binary_recall_v1', observation_interface='binary_recall_v1')
    return endpoints
