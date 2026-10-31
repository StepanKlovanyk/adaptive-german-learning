"""Dose shares: the family of a unit, the seconds a session has spent per family, and which family may introduce next."""
from importlib.resources import files
from types import SimpleNamespace

import pytest

from delearn.learning.dose import DoseShares, load_dose_shares

SHIPPED = files('delearn').joinpath('data/dose-shares.json')


def shares(**changes):
    data = load_dose_shares(SHIPPED).model_dump()
    return DoseShares.model_validate({**data, **changes})


def done(unit, seconds, kind='introduction', attached=None):
    """A completed action as far as the accounting reads it."""
    return SimpleNamespace(
        action_kind=kind, candidate=SimpleNamespace(unit_id=unit, attached=None if attached is None else SimpleNamespace(unit_id=attached[0])),
        duration=SimpleNamespace(reservation_seconds=seconds),
        attached=None if attached is None else SimpleNamespace(action_kind=attached[2], cost_seconds=attached[1]))


def test_every_form_of_the_banks_belongs_to_exactly_one_family():
    dose = load_dose_shares(SHIPPED)
    expected = {
        'de:NOUN:Chef|gender.v1': 'gender',
        'de:NOUN:Chef|meaning.ukde.x.v1': 'meaning', 'de:VERB:gehen|meaning.deuk.go.v1': 'meaning',
        'de:NOUN:Chef|plural.v1': 'lexical', 'de:VERB:gehen|aux.v1': 'lexical', 'de:VERB:gehen|aux.go.v1': 'lexical',
        'de:VERB:gehen|part2.v1': 'lexical', 'de:VERB:gehen|praet.v1': 'lexical', 'de:VERB:fahren|praes.v1': 'lexical',
        'de:VERB:warten|frame.wait-for.v1': 'lexical',
        'de:AUX:werden|rule.passive.pres.p3.sing.v1': 'rule', 'de:OTHER:mit|rule.prep.dat.v1': 'rule',
        'de:OTHER:praesens.regular|rule.praes.p3.sing.v1': 'rule', 'de:OTHER:suffix.die|rule.gender.suffix.v1': 'rule',
    }
    assert {unit: dose.family(unit) for unit in expected} == expected


def test_a_unit_that_no_family_claims_is_refused():
    with pytest.raises(ValueError, match='belongs to 0 dose families'):
        load_dose_shares(SHIPPED).family('de:VERB:gehen|partizip.ii.v1')


def test_shares_must_be_positive_and_sum_to_one():
    with pytest.raises(ValueError, match='sum to one'):
        shares(shares={'gender': .2, 'meaning': .3, 'lexical': .3, 'rule': .3})
    with pytest.raises(ValueError, match='differ'):
        shares(shares={'gender': .5, 'meaning': .5})


def test_seconds_are_counted_for_introductions_and_the_attached_slot_goes_to_its_own_family():
    dose = load_dose_shares(SHIPPED)
    spent = dose.spent([
        done('de:NOUN:a|meaning.ukde.x.v1', 20., attached=('de:NOUN:a|gender.v1', 6., 'introduction')),
        done('de:NOUN:b|gender.v1', 10., kind='review'),
        done('de:VERB:g|part2.v1', 8.),
        done('de:VERB:h|meaning.ukde.y.v1', 12., attached=('de:VERB:h|frame.z.v1', 4., 'review')),
    ])
    assert spent == {'gender': 6., 'meaning': 14. + 8., 'lexical': 8., 'rule': 0.} | {'meaning': 14. + 8.}


def test_the_family_furthest_below_its_share_introduces_and_ties_go_to_the_fixed_order():
    dose = load_dose_shares(SHIPPED)
    cheap = dict.fromkeys(dose.families, 10.)
    # Nothing spent: the largest share wins, and equal shares (meaning, lexical) go to the earlier family.
    assert dose.favoured([], cheap) == 'meaning'
    one = [done('de:NOUN:a|meaning.ukde.x.v1', 10.)]
    assert dose.favoured(one, cheap) == 'lexical'
    two = one + [done('de:VERB:g|part2.v1', 10.)]
    assert dose.favoured(two, cheap) in ('gender', 'rule')


def test_a_family_without_a_feasible_introduction_drops_out_of_the_deficit():
    dose = load_dose_shares(SHIPPED)
    spent = [done('de:NOUN:a|meaning.ukde.x.v1', 10.)] * 5
    assert dose.favoured(spent, {'meaning': 10., 'rule': 10.}) == 'rule'
    assert dose.favoured(spent, {'meaning': 10.}) == 'meaning'


def test_long_run_shares_follow_the_declared_ones_when_every_family_stays_feasible():
    dose = load_dose_shares(SHIPPED)
    unit = {'gender': 'de:NOUN:a|gender.v1', 'meaning': 'de:NOUN:a|meaning.ukde.x.v1', 'lexical': 'de:VERB:g|part2.v1',
            'rule': 'de:OTHER:mit|rule.prep.dat.v1'}
    log = []
    for _ in range(100):
        log.append(done(unit[dose.favoured(log, dict.fromkeys(dose.families, 18.))], 18.))
    spent = dose.spent(log)
    total = sum(spent.values())
    assert {f: round(s / total, 2) for f, s in spent.items()} == dose.shares


def scheduler_with_gates(gates):
    from delearn.learning.stacking import StackingScheduler
    scheduler = StackingScheduler.__new__(StackingScheduler)
    scheduler.dose, scheduler.gates = load_dose_shares(SHIPPED), gates
    return scheduler


def intro(unit, cost=30.):
    return SimpleNamespace(action_kind='introduction', gain=1., cost_seconds=cost, candidate=SimpleNamespace(unit_id=unit))


PRAET = {'de:VERB:gehen|praet.v1': (frozenset({'de:VERB:gehen|aux.v1'}), frozenset({'de:VERB:gehen|part2.v1'}))}


def test_an_introduction_that_gives_a_gated_unit_its_last_prerequisite_group_goes_first_inside_the_family():
    scheduler = scheduler_with_gates(PRAET)
    feasible = [intro('de:VERB:gehen|part2.v1'), intro('de:VERB:fahren|part2.v1'), intro('de:VERB:warten|aux.v1')]
    kept = scheduler._within_dose(SimpleNamespace(completed=[]), feasible, [], {'de:VERB:gehen|aux.v1'})
    assert [a.candidate.unit_id for a in kept] == ['de:VERB:gehen|part2.v1']


def test_no_introduction_is_preferred_while_no_gate_is_one_group_short():
    scheduler = scheduler_with_gates(PRAET)
    feasible = [intro('de:VERB:gehen|part2.v1'), intro('de:VERB:fahren|part2.v1')]
    reasons = []
    assert scheduler._within_dose(SimpleNamespace(completed=[]), feasible, reasons, set()) == feasible
    assert 'gate_opening_introductions' not in reasons
    # Without the introduced set (a caller that does not know it) the filter is the plain dose filter.
    assert scheduler._within_dose(SimpleNamespace(completed=[]), feasible, [], None) == feasible


def test_a_gate_of_one_group_does_not_reorder_introductions():
    frame = {'de:VERB:warten|frame.x.v1': (frozenset({'de:VERB:warten|meaning.ukde.x.v1'}),)}
    feasible = [intro('de:VERB:warten|meaning.ukde.x.v1'), intro('de:VERB:gehen|meaning.ukde.y.v1')]
    assert scheduler_with_gates(frame)._within_dose(SimpleNamespace(completed=[]), feasible, [], set()) == feasible
