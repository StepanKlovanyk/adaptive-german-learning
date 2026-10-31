"""Prerequisite gates between lexical units, built from the unit ids of the model catalog alone.

A gate is a tuple of groups: a unit that is not yet introduced may be served only when every group holds an
introduced unit. Introduced is exposure, never proven knowledge. A prerequisite the catalog does not hold adds no
group, so a unit whose prerequisite has no task in the bank is not blocked by it.
"""
from __future__ import annotations

from collections.abc import Iterable

Gates = dict[str, tuple[frozenset[str], ...]]


def lexical_gates(unit_ids: Iterable[str]) -> Gates:
    """A frame needs the meaning of its sense (either direction), introduced before it, also when both stand in one task; a preterite
    needs the auxiliary and the participle."""
    units = set(unit_ids)
    gates: Gates = {}
    for unit_id in sorted(units):
        lemma, _, suffix = unit_id.partition('|')
        if suffix.startswith('frame.'):
            sense = suffix.removeprefix('frame.').removesuffix('.v1')
            group = frozenset(u for u in (f'{lemma}|meaning.ukde.{sense}.v1', f'{lemma}|meaning.deuk.{sense}.v1') if u in units)
            groups = (group,) if group else ()
        elif suffix == 'praet.v1':
            # Any auxiliary unit of the lemma satisfies the auxiliary group: the lemma-wide one or one owned by a sense.
            aux = frozenset(u for u in units if u.startswith(f'{lemma}|aux.') and u.endswith('.v1'))
            groups = tuple(g for g in (aux, frozenset(u for u in (f'{lemma}|part2.v1',) if u in units)) if g)
        else:
            continue
        if groups:
            gates[unit_id] = groups
    return gates
