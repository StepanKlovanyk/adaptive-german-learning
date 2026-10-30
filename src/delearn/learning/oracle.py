"""Tiny adaptive sequence enumeration, independent of the greedy ranking.

Uses the identical reducer/forecast and physical constraint kernel. The exact
objective is total terminal retained value, not the direct-gain surrogate.
Exponential complexity is deliberate: a caller must bound catalog and depth.
"""
from __future__ import annotations

from itertools import combinations

from delearn.domain.contracts import require
from delearn.learning.forecast import JOINT_KERNEL, binary_events, branch_probability, outcome_branches
from delearn.learning.policy import Scheduler, Session
from delearn.learning.stacking import StackingScheduler
from delearn.learning.state import Checkpoint
from delearn.repro import digest


def retained_value(scheduler: Scheduler, checkpoint: Checkpoint, horizon_ms: int) -> float:
    return sum(scheduler.reducer.predictor.probability(checkpoint.model, j, horizon_ms)
               for j in sorted(scheduler.reducer.predictor.encodings))


def compare(scheduler: Scheduler, checkpoint: Checkpoint, session: Session, now_ms: int,
            *, max_actions: int = 2, known_costs: dict[str, float] | None = None) -> dict:
    require(1 <= len(session.scope_unit_ids) <= 8 and 1 <= max_actions <= 4,
            'Exact adaptive oracle is limited to eight units and four actions')
    counts = {'exact_nodes': 0, 'greedy_nodes': 0}

    def solve(state: Checkpoint, accounting: Session, at: int, depth: int, greedy: bool) -> float:
        counts['greedy_nodes' if greedy else 'exact_nodes'] += 1
        stop = retained_value(scheduler, state, session.horizon_at_ms)
        if depth == max_actions:
            return stop
        accounting, feasible, reasons = scheduler.feasible(accounting, state, at, known_costs)
        if not feasible:
            return stop
        due = [a for a in feasible if a.was_due]
        aging = accounting.ordinary_due_reviews == 4 and bool(due)
        if greedy:
            picked = scheduler.choose(accounting, state, at, known_costs)
            actions = [picked.action] if picked.action is not None else []
        elif aging:
            actions = [min(due, key=lambda a: (a.due_at_ms, a.candidate.unit_id, a.candidate.identity))]
        else:
            # Enumerate physical actions, not just positive myopic gains. The
            # not-due fallback restriction is common to both policies.
            primary = [a for a in feasible if a.was_due or a.action_kind == 'introduction']
            actions = primary if primary else [a for a in feasible if a.gain > 0]
        values = []
        for action in actions:
            selection = scheduler.selection(accounting, state, at, feasible, action, aging, reasons)
            end = at + round(action.cost_seconds * 1000)
            after = scheduler.complete(accounting, selection, ended_at_ms=end,
                                       actual_active_seconds=action.cost_seconds, known_cost=True)
            p = branch_probability(scheduler.reducer, state, action.candidate, at)
            expected = 0.
            for success, probability in ((False, 1 - p), (True, p)):
                if probability == 0:
                    continue
                branch, _ = binary_events(scheduler.reducer, state, action.candidate, success, end,
                                          digest(['oracle', state.model.event_prefix_sha256, action.candidate.identity, end, success]))
                expected += probability * solve(branch, after, end, depth + 1, greedy)
            values.append(expected)
        # The greedy policy obeys its chosen action even if stopping is better;
        # the optimizer is allowed to stop. No forced budget consumption.
        return values[0] if greedy and values else max([stop, *values])

    initial = retained_value(scheduler, checkpoint, session.horizon_at_ms)
    optimal = solve(checkpoint, session, now_ms, 0, False)
    greedy = solve(checkpoint, session, now_ms, 0, True)
    require(optimal >= greedy - 1e-10, 'Enumeration cannot be worse than its feasible greedy policy')
    denominator = optimal - initial
    return {'oracle': 'adaptive_sequence_enumeration_v1', 'forecast_kernel': 'binary_recall_v1',
            'objective': 'total_terminal_retained_items', 'greedy_policy': scheduler.policy_version,
            'units': len(session.scope_unit_ids), 'max_actions': max_actions, 'initial_value': initial,
            'optimal_value': optimal, 'greedy_value': greedy, 'absolute_gap': optimal - greedy,
            'relative_gain_gap': (optimal - greedy) / denominator if denominator > 0 else None,
            'relative_denominator': 'optimal_value_minus_initial_value', **counts}


def static_knapsack(costs: list[float], gains: list[float], budget: float) -> dict:
    """Separately labeled additive control; not an adaptive-learning oracle."""
    require(len(costs) == len(gains) and len(costs) <= 20 and all(c > 0 for c in costs)
            and all(g >= 0 for g in gains) and budget >= 0, 'Invalid tiny knapsack')
    best = 0.
    for size in range(len(costs) + 1):
        for subset in combinations(range(len(costs)), size):
            if sum(costs[i] for i in subset) <= budget:
                best = max(best, sum(gains[i] for i in subset))
    used, greedy = 0., 0.
    for i in sorted(range(len(costs)), key=lambda i: (-gains[i] / costs[i], i)):
        if used + costs[i] <= budget:
            used += costs[i]
            greedy += gains[i]
    return {'oracle': 'simplified_static_additive_knapsack', 'optimal_gain': best,
            'greedy_gain': greedy, 'absolute_gap': best - greedy}


def compare_stacked(scheduler: StackingScheduler, checkpoint: Checkpoint, session: Session, now_ms: int,
                    *, max_actions: int = 2, known_costs: dict[str, float] | None = None) -> dict:
    """The adaptive enumeration over the planner-v2 action space, against ``StackingScheduler.choose``.

    The optimizer may take any action the anchor rule allows, alone or with every physically feasible partner, whether
    or not the attachment rule would accept it, and may stop. The objective is the weighted terminal retained value of
    every unit; branches come from the joint kernel.
    """
    require(1 <= len(session.scope_unit_ids) <= 8 and 1 <= max_actions <= 4,
            'Exact adaptive oracle is limited to eight units and four actions')
    reducer, horizon = scheduler.reducer, session.horizon_at_ms
    counts = {'exact_nodes': 0, 'greedy_nodes': 0}
    greedy_actions = {'expected_actions': 0., 'expected_attachments': 0.}

    def value(state: Checkpoint) -> float:
        return sum(scheduler.weights[j] * reducer.predictor.probability(state.model, j, horizon)
                   for j in sorted(reducer.predictor.encodings))

    def solve(state: Checkpoint, accounting: Session, at: int, depth: int, greedy: bool, reach: float) -> float:
        counts['greedy_nodes' if greedy else 'exact_nodes'] += 1
        stop = value(state)
        if depth == max_actions:
            return stop
        accounting, feasible, reasons = scheduler.feasible(accounting, state, at, known_costs)
        if not feasible:
            return stop
        due = [a for a in feasible if a.was_due]
        aging = accounting.ordinary_due_reviews == 4 and bool(due)
        if greedy:
            picked = scheduler.choose(accounting, state, at, known_costs)
            selections = [picked] if picked.action is not None else []
        else:
            if aging:
                anchors = [min(due, key=lambda a: scheduler._aging_key(accounting, a))]
            else:
                primary = [a for a in feasible if a.was_due or a.action_kind == 'introduction']
                anchors = primary if primary else [a for a in feasible if a.gain > 0]
            actions = [x for a in anchors
                       for x in [a, *(p.action for p in scheduler.partners(accounting, state, at, a, known_costs, evaluate_gains=False))]]
            selections = [scheduler.selection(accounting, state, at, feasible, action, aging, reasons) for action in actions]
        values = []
        for selection in selections:
            action = selection.action
            end = at + round(action.cost_seconds * 1000)
            after = scheduler.complete(accounting, selection, ended_at_ms=end,
                                       actual_active_seconds=action.cost_seconds, known_cost=True)
            expected = 0.
            for probability, events in outcome_branches(reducer, state, action.candidate, at, end,
                                                        digest(['oracle', state.model.event_prefix_sha256, action.candidate.identity, end])):
                if probability == 0:
                    continue
                branch = state
                for event in events:
                    branch = reducer.advance(branch, event)
                if greedy:
                    greedy_actions['expected_actions'] += reach * probability
                    greedy_actions['expected_attachments'] += reach * probability * (action.candidate.attached is not None)
                expected += probability * solve(branch, after, end, depth + 1, greedy, reach * probability)
            values.append(expected)
        # The greedy policy obeys its chosen action even if stopping is better;
        # the optimizer is allowed to stop. No forced budget consumption.
        return values[0] if greedy and values else max([stop, *values])

    initial = value(checkpoint)
    optimal = solve(checkpoint, session, now_ms, 0, False, 1.)
    greedy = solve(checkpoint, session, now_ms, 0, True, 1.)
    require(optimal >= greedy - 1e-10, 'Enumeration cannot be worse than its feasible greedy policy')
    denominator = optimal - initial
    actions, attachments = greedy_actions['expected_actions'], greedy_actions['expected_attachments']
    return {'oracle': 'adaptive_sequence_enumeration_v2', 'forecast_kernel': JOINT_KERNEL,
            'objective': 'weighted_terminal_retained_value', 'greedy_policy': scheduler.policy_version,
            'attachment_rule': scheduler.rule, 'alpha': scheduler.alpha,
            'units': len(session.scope_unit_ids), 'max_actions': max_actions, 'initial_value': initial,
            'optimal_value': optimal, 'greedy_value': greedy, 'absolute_gap': optimal - greedy,
            'relative_gain_gap': (optimal - greedy) / denominator if denominator > 0 else None,
            'relative_denominator': 'optimal_value_minus_initial_value', **counts,
            'greedy_expected_actions': actions, 'greedy_expected_attachments': attachments,
            'greedy_attach_rate': attachments / actions if actions > 0 else None}
