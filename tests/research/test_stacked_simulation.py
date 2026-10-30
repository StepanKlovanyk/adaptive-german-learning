"""The exploratory stacked-action simulation: composite construction, the driver's truth and accounting, and the summary."""
from __future__ import annotations

from collections import Counter

import numpy as np
import polars as pl
import pytest

from delearn.learning.probes import fixture
from delearn.simulation.catalog import DAY_MS, ORIGIN_MS
from delearn.simulation.learner import Learner
from delearn.simulation.randomness import uniform
from delearn.simulation.stacked import LEMMA_CAP, composite_pairs, run_stacked, scenario, simulate_stacked, summarize

COEFFICIENTS = (-1., 1.3, -.25)
LABELS = ('policy', 'alpha')


def run(policy, alpha=None, *, size=6, days=4, budget=600, composites=True):
    """One learner on shared-lemma units (three per lemma) with a composite task for every same-lemma ordered pair."""
    reducer, candidates = fixture(size, shared_lemmas=True, stacked=True)
    units = list(reducer.predictor.encodings)
    warm = [dict(unit_id=units[0], end_ms=ORIGIN_MS - DAY_MS, success=False),
            dict(unit_id=units[0], end_ms=ORIGIN_MS - DAY_MS + 1000, success=True)]
    if not composites:
        candidates = [c for c in candidates if c.attached is None]
    result = simulate_stacked(predictor=reducer.predictor, keys=list(reducer.keys.values()),
                              tasks=list(reducer.tasks.values()) if composites else [], candidates=candidates,
                              coefficients=COEFFICIENTS, order=units, warm=warm, learner_id=0, scenario={**scenario(), 'budget': budget},
                              policy=policy, alpha=alpha, days=days)
    return result, warm, reducer


def unlabeled(rows):
    return [{k: v for k, v in row.items() if k not in LABELS} for row in rows]


def test_composites_cover_every_same_lemma_ordered_pair_with_the_catalog_keys():
    reducer, candidates = fixture(7, shared_lemmas=True)  # lemmas of three, three and one units
    tasks, composites = composite_pairs(list(reducer.keys.values()), candidates)
    by_unit = {k.target_units[0].unit_id: k for k in reducer.keys.values()}
    units = list(by_unit)
    expected = {(a, b) for a in units for b in units if a != b and by_unit[a].target_units[0].lemma_id == by_unit[b].target_units[0].lemma_id}
    assert len(expected) == 12 and len(tasks) == len(composites) == 12
    assert {(t.slots[0].unit.unit_id, t.slots[1].unit.unit_id) for t in tasks} == expected
    for task, candidate in zip(tasks, composites):
        for slot in task.slots:
            assert slot.key == by_unit[slot.unit.unit_id] and slot.mode == 'type_form' and slot.depends_on is None
        assert (candidate.unit_id, candidate.attached.unit_id) == tuple(s.unit.unit_id for s in task.slots)
        assert candidate.item_id == task.task_id and candidate.format == candidate.attached.format == 'type_form'


def test_without_composites_stacked_reproduces_single_exactly():
    (single_days, single_actions, single_end), *_ = run('single', composites=False)
    for policy in ('stacked', 'stacked_positive'):
        (days, actions, end), *_ = run(policy, .5, composites=False)
        assert unlabeled(days) == unlabeled(single_days) and unlabeled(actions) == unlabeled(single_actions)
        assert end['final_checkpoint_sha256'] == single_end['final_checkpoint_sha256']
    assert single_actions and not any(a['attached_unit_id'] for a in single_actions)


def test_policies_start_from_the_same_state_and_single_ignores_composites():
    (_, _, single_end), *_ = run('single')
    (_, _, composite_free), *_ = run('single', composites=False)
    (_, _, stacked_end), *_ = run('stacked', .5)
    assert single_end['final_checkpoint_sha256'] == composite_free['final_checkpoint_sha256']
    assert single_end['initial_observation_sha256'] == stacked_end['initial_observation_sha256']
    assert single_end['initial_truth_sha256'] == stacked_end['initial_truth_sha256']
    assert stacked_end['attachments'] > 0 and single_end['attachments'] == 0


def test_each_slot_is_an_encounter_with_its_own_ordinal_and_both_draws_precede_the_update():
    (_, actions, _), warm, reducer = run('stacked', .5)
    seed, units = scenario()['seed'], list(reducer.predictor.encodings)
    hidden = Learner(units, COEFFICIENTS)
    seen = Counter()
    for event in warm:
        hidden.observe(event['unit_id'], event['success'], event['end_ms'])
        seen[event['unit_id']] += 1
    attached = 0
    for a in actions:
        slots = [(a['unit_id'], a['exposure_ordinal'], a['response_uniform'], a['true_probability'], a['success'])]
        if a['attached_unit_id']:
            attached += 1
            slots.append((a['attached_unit_id'], a['attached_exposure_ordinal'], a['attached_response_uniform'],
                          a['attached_true_probability'], a['attached_success']))
        # Every slot is read from the learner as it was before the action, then all slots update it.
        for unit, ordinal, draw, probability, success in slots:
            assert ordinal == seen[unit] + 1 and draw == uniform(seed, 0, unit, ordinal, 'response')
            assert probability == hidden.probability(unit, a['start_ms']) and success == (draw < probability)
        for unit, ordinal, _, _, success in slots:
            hidden.observe(unit, success, a['end_ms'])
            seen[unit] = ordinal
    assert attached > 0


def test_accounting_adds_up_and_a_composite_costs_the_anchor_plus_alpha_times_the_attached_cost():
    alpha = .75
    (daily, actions, end), *_ = run('stacked', alpha)
    cost = {'review': 35., 'introduction': 60.}  # the registered fixed costs
    for row in daily:
        assert row['review_seconds'] + row['new_seconds'] == pytest.approx(row['time_used'], abs=1e-9)
        spent = [a for a in actions if a['day'] == row['day']]
        assert sum(a['actual_seconds'] for a in spent) == pytest.approx(row['time_used'], abs=1e-9)
        assert row['review_slots'] + row['introduction_slots'] == row['actions'] + row['attachments']
    for a in actions:
        expected = cost[a['action_kind']] + (alpha * cost[a['attached_action_kind']] if a['attached_unit_id'] else 0.)
        assert a['actual_seconds'] == pytest.approx(expected) and (a['attached_unit_id'] is None) == (a['attached_seconds'] is None)
    assert end['time_used'] == pytest.approx(end['review_seconds'] + end['new_seconds'])
    assert end['attachments'] == sum(a['attached_unit_id'] is not None for a in actions) > 0


def test_the_lemma_cap_counts_tasks_and_the_unit_cap_counts_slots():
    (_, actions, _), _, reducer = run('stacked', .25, size=9, days=6, budget=1200)
    lemma = {u: e.unit.lemma_id for u, e in reducer.predictor.encodings.items()}
    sessions = {a['day'] for a in actions}
    slots_above_cap = 0
    for day in sessions:
        spent = [a for a in actions if a['day'] == day]
        tasks, slots, per_unit = Counter(), Counter(), Counter()
        for a in spent:
            units = [a['unit_id'], *([a['attached_unit_id']] if a['attached_unit_id'] else [])]
            tasks.update({lemma[u] for u in units})
            slots.update(lemma[u] for u in units)
            per_unit.update(units)
        assert max(tasks.values()) <= LEMMA_CAP and max(per_unit.values()) <= 2
        slots_above_cap += any(slots[name] > LEMMA_CAP for name in slots)
    assert slots_above_cap > 0  # a lemma took more slots than the task cap, so the cap is not a slot count


def frame(single, stacked, positive):
    rows = []
    for learner, values in enumerate(zip(single, stacked, positive)):
        for (policy, alpha), value in zip((('single', None), ('stacked', .5), ('stacked_positive', .5)), values):
            row = dict(learner=learner, policy=policy, alpha=alpha, actions=10, attachments=int(policy != 'single'))
            rows.append({**row, **dict.fromkeys(('weighted_retained', 'retained', 'introduced', 'review_slots', 'introduction_slots',
                                                 'time_used', 'review_seconds', 'new_seconds', 'failures', 'unit_cap_hits',
                                                 'lemma_cap_hits'), value)})
    return pl.DataFrame(rows)


def test_the_summary_bootstraps_whole_learners_with_one_resample_for_every_contrast():
    # One learner gains 10: resampled learner means are multiples of 2, and the interval of the mean cannot go below 0.
    summary = summarize(frame([0.] * 5, [0., 0., 0., 0., 10.], [0., 0., 0., 0., 10.]), [.5])
    assert summary['learners'] == 5 and summary['bootstrap_draws'] == 5000
    entry = summary['alphas']['0.5']['differences']
    stacked = entry['stacked - single']['weighted_retained']
    assert stacked['mean_difference'] == pytest.approx(2.) and stacked['ci95_low'] == 0. and stacked['ci95_high'] == 6.
    # The same resamples serve every contrast: equal learner differences give equal intervals, and a zero difference stays at zero.
    assert entry['stacked_positive - single']['weighted_retained'] == stacked
    assert entry['stacked - stacked_positive']['weighted_retained'] == dict(mean_difference=0., ci95_low=0., ci95_high=0.)
    means = summary['alphas']['0.5']['means']
    assert means['stacked']['attachment_rate'] == pytest.approx(.1) and means['single']['attachment_rate'] == 0.


def test_invalid_panels_are_rejected_before_opening_inputs(tmp_path):
    for learners, days, alphas in (([0], 3, [.5]), ([0, 1], 91, [.5]), ([0, 1], 3, [0.]), ([0, 1], 3, [.5, .5]), ([0, 0], 3, [.5])):
        with pytest.raises(ValueError, match='Invalid learner panel'):
            run_stacked(tmp_path, tmp_path / 'fit', tmp_path / 'catalog', learners, days=days, alphas=alphas)
