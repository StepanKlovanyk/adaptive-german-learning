"""Durable leases, physical liabilities and interrupted bank publication."""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json

import pytest

from test_cascade import setup, target, response, SENTENCE, JUDGMENT
from delearn.generation.ledger import Ledger, Tariff
from delearn.generation.llm import PortableClient, ReplayCache
from delearn.storage.repository import BudgetOverrun


EVENTS = ['job_claimed', 'bank_searched', 'corpus_searched', 'tree_reserved',
          'candidate_allocated', 'candidate_received', 'key_constructed',
          'contract_started', 'contract_saved', 'analyzer_started', 'analyzer_saved',
          'languagetool_started', 'languagetool_saved', 'judge_started', 'judge_saved',
          'ready_validated', 'publish_started', 'item_inserted', 'item_activated', 'publish_committing']


class ProcessStopped(BaseException):
    pass


@pytest.mark.parametrize('event', EVENTS)
def test_interruption_never_leaves_a_partially_approved_item(tmp_path, event):
    def interrupt(actual):
        if actual == event:
            raise ProcessStopped()
    service, ledger, _ = setup(tmp_path, observer=interrupt)
    with pytest.raises(ProcessStopped):
        service.run('job', lease_ms=100)
    assert ledger.recover(1101) == 1
    assert ledger.job('job')['status'] == 'pending'
    with service.store.connection() as db:
        assert db.execute("SELECT COUNT(*) FROM active_items WHERE status='ready'").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM items WHERE json_extract(body,'$.status')='ready'").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM generation_calls WHERE status='active'").fetchone()[0] == 0
    assert service.run('job')['status'] == 'pending'


def test_atomic_budget_reservation_under_concurrent_jobs(tmp_path):
    service, ledger, _ = setup(tmp_path, cap='.01')
    for index in range(10):
        ledger.enqueue('job-' + str(index), 'cohort', target())
    def reserve(index):
        job = 'job-' + str(index)
        assert ledger.claim(job, job, 1000, 1000)
        return ledger.reserve(job, job, 1000, 3000)
    with ThreadPoolExecutor(max_workers=10) as executor:
        accepted = list(executor.map(reserve, range(10)))
    assert sum(accepted) == 3
    report = ledger.report('cohort')
    assert report['budget_micro_usd']['liabilities'] == 9000
    assert report['budget_micro_usd']['accrued'] == 0


def test_parent_child_conservation_and_usage_reconcile_idempotent(tmp_path):
    service, ledger, _ = setup(tmp_path)
    assert ledger.claim('job', 'worker', 1000, 1000)
    assert ledger.reserve('job', 'worker', 1000, 10000)
    number = ledger.candidate('job', 'worker', 1000)
    call = ledger.start_call('job', 'worker', 1000, 'context', number, False, 1000, {}, 'logical')
    assert ledger.report('cohort')['budget_micro_usd']['liabilities'] == 10000
    record = {'outcome': 'completed', 'accrued_usd': '.0003'}
    ledger.settle(call, record, Decimal('.0003'))
    ledger.settle(call, record, Decimal('.0003'))
    report = ledger.report('cohort')
    assert report['budget_micro_usd']['accrued'] == 300
    assert report['budget_micro_usd']['liabilities'] == 9000
    with pytest.raises(ValueError, match='differently'):
        ledger.settle(call, {'outcome': 'completed', 'accrued_usd': '.0001'}, Decimal('.0001'))


def test_terminal_unknown_usage_retains_child_not_unused_parent(tmp_path):
    _, ledger, _ = setup(tmp_path)
    ledger.claim('job', 'worker', 1000, 100)
    ledger.reserve('job', 'worker', 1000, 10000)
    number = ledger.candidate('job', 'worker', 1000)
    ledger.start_call('job', 'worker', 1000, 'context', number, False, 1000, {}, 'logical')
    ledger.recover(1101)
    report = ledger.report('cohort')
    assert report['budget_micro_usd']['liabilities'] == 1000 and report['unresolved_calls'] == 1
    assert report['records'][0]['outcome'] == 'interrupted_unknown_usage'


def test_attempt_limit_cannot_repair_a_repair_or_retry_an_initial(tmp_path):
    _, ledger, _ = setup(tmp_path)
    ledger.claim('job', 'worker', 1000, 1000)
    ledger.reserve('job', 'worker', 1000, 10000)
    for number in (1, 2):
        assert ledger.candidate('job', 'worker', 1000) == number
        first = ledger.start_call('job', 'worker', 1000, 'context', number, False, 100, {}, 'initial-' + str(number))
        ledger.settle(first, {'outcome': 'invalid_json', 'accrued_usd': '0'}, Decimal(0))
        repair = ledger.start_call('job', 'worker', 1000, 'context', number, True, 100, {}, 'repair-' + str(number))
        ledger.settle(repair, {'outcome': 'invalid_json', 'accrued_usd': '0'}, Decimal(0))
        with pytest.raises(Exception):
            ledger.start_call('job', 'worker', 1000, 'context', number, True, 100, {}, 'repair-again')
        with pytest.raises(Exception):
            ledger.start_call('job', 'worker', 1000, 'context', number, False, 100, {}, 'retry')
    with pytest.raises(ValueError, match='limit'):
        ledger.candidate('job', 'worker', 1000)
    assert ledger.report('cohort')['calls'] == 4


def test_transport_disconnection_every_call_gets_record_without_repair(tmp_path):
    requests = []
    def disconnected(payload):
        requests.append(payload)
        raise ConnectionResetError('private endpoint detail must not be persisted')
    service, ledger, _ = setup(tmp_path, transport=disconnected)
    assert service.run('job')['status'] == 'pending'
    report = ledger.report('cohort')
    assert len(requests) == 2 and len(report['records']) == 2 and report['unresolved_calls'] == 2
    assert 'private endpoint' not in json.dumps(report)
    assert all(r['error_code'] == 'ConnectionResetError' for r in report['records'])


def test_cache_write_partition_surcharge_and_reasoning_not_added():
    tariff = Tariff(snapshot_id='authored', rates={'input_uncached': '1', 'input_cache_read': '.1',
        'input_cache_write': '2', 'cache_write_surcharge': '.5', 'output_total': '3'})
    usage, components, cost = tariff.bill({'prompt_tokens': 100, 'completion_tokens': 10,
        'prompt_tokens_details': {'cached_tokens': 20}, 'cache_write_tokens': 30,
        'completion_tokens_details': {'reasoning_tokens': 7}})
    full_input = sum(c.token_quantity for c in components if c.category.startswith('input_'))
    assert full_input == 100 and usage.output_reasoning == 7
    assert cost == Decimal('.000157')  # 50 + 2 + 60 + 15 + 30 micro-USD
    assert tariff.reserve(100, 10) == 280  # worst input: 2 + .5, output: 3


def test_unknown_tariff_rejected_and_unavailable_usage_not_zero():
    with pytest.raises(ValueError, match='tariff'):
        Tariff(snapshot_id='unknown', rates={'unrecognized_category': '1'})
    tariff = Tariff(snapshot_id='authored', rates={'input_uncached': '1', 'output_total': '2'})
    usage, components, cost = tariff.bill(None)
    assert cost is None and components == [] and usage.input_total is None
    with pytest.raises(ValueError, match='partition'):
        tariff.bill({'prompt_tokens': 10, 'completion_tokens': 1, 'prompt_cache_hit_tokens': 11})


def test_failed_targets_are_in_cost_per_ready_cohort_numerator(tmp_path):
    service, ledger, transport = setup(tmp_path)
    service.run('job')
    ledger.enqueue('failed', 'cohort', target().model_copy(update={'target_id': 'second-target', 'topics': ['housing']}))
    def invalid(payload):
        return response('gen-model', {'sentence': 'No exact required surface appears in this deliberately invalid sentence.'})
    service.client.transport = invalid
    assert service.run('failed')['status'] == 'pending'
    report = ledger.report('cohort')
    assert report['calls'] == 4 and report['unique_ready_revisions'] == 1
    assert Decimal(report['cost_per_ready_usd']) == Decimal('.00056')


def test_missing_cache_partition_is_unresolved_not_assumed_uncached():
    tariff = Tariff(snapshot_id='authored', rates={'input_uncached': '1', 'input_cache_read': '.1', 'output_total': '2'})
    usage, components, cost = tariff.bill({'prompt_tokens': 100, 'completion_tokens': 10})
    assert usage.input_total == 100 and usage.input_cached is None and usage.input_uncached is None
    assert components == [] and cost is None


def test_observed_cost_overrun_is_durable_and_not_discarded(tmp_path):
    _, ledger, _ = setup(tmp_path)
    ledger.claim('job', 'worker', 1000, 1000)
    ledger.reserve('job', 'worker', 1000, 10000)
    number = ledger.candidate('job', 'worker', 1000)
    call_id = ledger.start_call('job', 'worker', 1000, 'context', number, False, 100, {}, 'logical')
    with pytest.raises(BudgetOverrun):
        ledger.settle(call_id, {'outcome': 'completed', 'accrued_usd': '.0002'}, Decimal('.0002'))
    report = ledger.report('cohort')
    assert report['known_metered_usd'] == '0.0002'
    assert report['budget_micro_usd']['accrued'] == 200


def test_replay_only_never_dispatches_and_links_original_call(tmp_path):
    service, ledger, transport = setup(tmp_path)
    cache = ReplayCache(tmp_path / 'private-recordings')
    service.client.mode, service.client.cache = 'record', cache
    service.run('job')
    with service.store.connection() as db:
        first = db.execute("SELECT record_json FROM generation_calls WHERE component='judge'").fetchone()[0]
    record = json.loads(first)
    assert cache.get(record['replay_key'])['original_call_id'] == record['call_id']
    ledger.enqueue('replayed', 'other', target())
    ledger.claim('replayed', 'worker', 1000, 1000)
    ledger.reserve('replayed', 'worker', 1000, 0)
    number = ledger.candidate('replayed', 'worker', 1000)
    # Replay the identical judge input; request IDs are not part of judge input.
    data = json.loads(transport.requests[-1]['messages'][0]['content'].split('INPUT_JSON:\n')[1])
    client = PortableClient(ledger, lambda _: pytest.fail('Replay dispatched HTTP'), mode='replay_only', cache=cache, clock=lambda: 1000)
    parsed, call_id, model = client.complete('replayed', 'worker', number, 'judge', service.judge_route, data)
    assert parsed.key_unique == 'yes' and model == 'jud-model'
    report = ledger.report('other')
    assert report['records'][0]['billing_kind'] == 'replay'
    assert report['records'][0]['replay_of_call_id'] == record['call_id']
    assert report['known_metered_usd'] == '0'
    with pytest.raises(FileNotFoundError):
        client.complete('replayed', 'worker', number, 'judge', service.judge_route, {**data, 'candidate_sentence': 'different'})
