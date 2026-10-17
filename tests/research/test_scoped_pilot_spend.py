"""Round ceilings coexist with full global/cohort tree reservations."""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import pytest

from delearn.evaluation.transport import Budget, EvaluationClient, SpendCapExceeded, tree_commitment
from tests.research.test_evaluation_transport import item, route


def test_scoped_allocation_is_atomic_across_panels_and_connections(tmp_path):
    path=tmp_path/'budget.sqlite'
    budget=Budget(path,'1',spend_scope='bounded-development',spend_cap_usd='.002')
    assert budget.reserve_panel('first',{},20000,cohort='pilot',cohort_cap_usd='.5')
    assert budget.reserve_panel('second',{},20000,cohort='pilot',cohort_cap_usd='.5')
    def allocate(index):
        other=Budget(path,'1',spend_scope='bounded-development',spend_cap_usd='.002')
        try: return other.allocate('first' if index%2 else 'second',1000,{'index':index})
        except SpendCapExceeded: return None
    with ThreadPoolExecutor(max_workers=10) as pool:
        calls=list(pool.map(allocate,range(10)))
    assert sum(c is not None for c in calls)==2
    report=budget.report()
    assert len(report['records'])==2
    assert report['liability_micro_usd']==40000  # Full tree remains funded globally.
    assert report['spend_limits']==[{'id':'bounded-development','cap':2000,'accrued_micro_usd':0,'liability_micro_usd':2000}]


def test_actual_ceiling_releases_scope_liability_without_double_settlement(tmp_path):
    budget=Budget(tmp_path/'budget.sqlite','1',spend_scope='round',spend_cap_usd='.002')
    assert budget.reserve_panel('a',{},10000)
    first=budget.allocate('a',1000,{})
    second=budget.allocate('a',1000,{})
    record={'accrued_usd':'.0001001'}
    budget.settle(first,record,Decimal('.0001001'))
    budget.settle(first,record,Decimal('.0001001'))
    with pytest.raises(SpendCapExceeded): budget.allocate('a',1000,{})
    assert budget.allocate('a',899,{})
    report=budget.report()['spend_limits'][0]
    assert report['accrued_micro_usd']==101 and report['liability_micro_usd']==1899
    assert second


def test_unknown_usage_is_retained_after_close_and_restart(tmp_path):
    path=tmp_path/'budget.sqlite'
    budget=Budget(path,'1',spend_scope='round',spend_cap_usd='.001')
    assert budget.reserve_panel('a',{},10000)
    call=budget.allocate('a',1000,{})
    budget.settle(call,{'accrued_usd':None},None)
    budget.close_panel('a')
    restarted=Budget(path,'1',spend_scope='round',spend_cap_usd='.001')
    assert restarted.reserve_panel('b',{},10000)
    with pytest.raises(SpendCapExceeded): restarted.allocate('b',1,{})
    assert restarted.report()['spend_limits'][0]['liability_micro_usd']==1000


def test_scope_rejection_precedes_transport_and_does_not_allocate(tmp_path):
    budget=Budget(tmp_path/'budget.sqlite','1',spend_scope='round',spend_cap_usd='.000001')
    r=route(); amount=tree_commitment(r,1)
    assert budget.reserve_panel('a',{},amount)
    client=EvaluationClient(budget,'a',live=True,transport=lambda _: pytest.fail('No dispatch allowed'))
    with pytest.raises(SpendCapExceeded): client.complete(item(),'diagnosis_baseline',r)
    assert budget.report()['records']==[] and budget.report()['liability_micro_usd']==amount


def test_scoped_cap_is_immutable_and_arguments_paired(tmp_path):
    path=tmp_path/'budget.sqlite'
    Budget(path,'1',spend_scope='round',spend_cap_usd='.1')
    with pytest.raises(ValueError,match='Immutable scoped'): Budget(path,'1',spend_scope='round',spend_cap_usd='.2')
    with pytest.raises(ValueError,match='together'): Budget(path,'1',spend_scope='round')
    with pytest.raises(ValueError,match='Invalid scoped'): Budget(path,'1',spend_scope='round',spend_cap_usd='0')
