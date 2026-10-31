"""Dose shares: how a session's new-material time is split between families of units.

Without shares the planner introduces whatever ranks first by weighted gain per second, and weight alone then decides
which kind of unit is new (a pool of the highest weight is exhausted before the next one starts). A setup may declare
shares per family instead. The rule is a filter on introductions only: among the families that have a feasible
introduction, only the family whose spent share of this session's introduction seconds is furthest below its share may
introduce; inside the family the planner's own ranking decides. Reviews, must-repeat units, the new-material cap and the
per-unit and per-lemma caps are not touched, and a setup without shares plans exactly as before.

The seconds come from the session's own completed actions, so a replay of the stored decisions sees the same numbers.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

from delearn.domain.contracts import Strict, require
from delearn.learning.policy import CompletedAction


class DoseShares(Strict):
    """The shares of a setup and the families they belong to; checked on load, never derived from a bank."""

    families: tuple[str, ...]            # fixed order; also the tie-break between equal deficits
    shares: dict[str, float]             # family name to share of introduction seconds; sums to one
    form_prefixes: dict[str, tuple[str, ...]]  # family name to the form-id prefixes of its units
    form_suffixes: dict[str, tuple[str, ...]]  # family name to the form-id suffixes of its units
    reason: str                          # why these shares: a design value, not a measurement

    def model_post_init(self, __context) -> None:
        require(set(self.shares) == set(self.families) and len(set(self.families)) == len(self.families),
                'Dose shares and families differ')
        require(all(math.isfinite(v) and v > 0 for v in self.shares.values()) and abs(sum(self.shares.values()) - 1.) < 1e-9,
                'Dose shares must be positive and sum to one')
        require(set(self.form_prefixes) | set(self.form_suffixes) <= set(self.families), 'Rule for an unknown family')

    def family(self, unit_id: str) -> str:
        """The family of a unit by its form id; a unit that no family claims is refused (a bank the shares do not describe)."""
        form_id = unit_id.partition('|')[2]
        found = [f for f in self.families
                 if any(form_id.startswith(p) for p in self.form_prefixes.get(f, ())) or any(form_id.endswith(s) for s in self.form_suffixes.get(f, ()))]
        require(len(found) == 1, f'Unit {unit_id} belongs to {len(found)} dose families')
        return found[0]

    def spent(self, completed: list[CompletedAction]) -> dict[str, float]:
        """Introduction seconds per family: the anchor's own share of the reservation, and the attached slot's share to its own unit."""
        spent = dict.fromkeys(self.families, 0.)
        for action in completed:
            attached = action.attached.cost_seconds if action.attached is not None else 0.
            if action.action_kind == 'introduction':
                spent[self.family(action.candidate.unit_id)] += action.duration.reservation_seconds - attached
            if action.attached is not None and action.attached.action_kind == 'introduction':
                spent[self.family(action.candidate.attached.unit_id)] += attached
        return spent

    def favoured(self, completed: list[CompletedAction], cheapest: Mapping[str, float]) -> str:
        """The family that may introduce next, among those with a feasible introduction (``cheapest``: its lowest cost in seconds).

        deficit = share (renormalised over the feasible families) x (seconds spent so far + the family's cheapest next
        introduction) - the family's own seconds. The largest deficit wins; equal deficits go to the earlier family."""
        require(bool(cheapest), 'No family with a feasible introduction')
        spent = self.spent(completed)
        total = sum(spent.values())
        weight = sum(self.shares[f] for f in cheapest)
        deficit = {f: self.shares[f] / weight * (total + cheapest[f]) - spent[f] for f in cheapest}
        return max(cheapest, key=lambda f: (round(deficit[f], 9), -self.families.index(f)))


def load_dose_shares(path) -> DoseShares:
    """The shares of a data file, validated."""
    from pathlib import Path
    return DoseShares.model_validate_json(Path(path).read_text(encoding='utf-8'))
