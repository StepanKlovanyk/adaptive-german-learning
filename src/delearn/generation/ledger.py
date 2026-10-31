"""Atomic bounded parent commitments; each physical call owns one liability."""
from __future__ import annotations

from decimal import Decimal, ROUND_CEILING
import json
from uuid import uuid4
from pydantic import Field, model_validator
from typing import Annotated, Literal

from delearn.domain.contracts import Strict, TokenUsage, require, SKILLS
from delearn.generation.models import Target
from delearn.storage.repository import Store, encoded, BudgetOverrun
from delearn.storage.database import transaction
from delearn.repro import canonical, digest


def money(value: Decimal | str) -> int:
    amount = Decimal(value)
    require(amount.is_finite() and amount >= 0, 'Money must be nonnegative finite Decimal')
    return int((amount * 1_000_000).to_integral_value(rounding=ROUND_CEILING))


class BilledComponent(Strict):
    category: Literal['input_uncached', 'input_cache_read', 'input_cache_write', 'cache_write_surcharge', 'output_total']
    token_quantity: Annotated[int, Field(ge=0)]
    unit_price_decimal: str
    price_unit: Literal['million_tokens'] = 'million_tokens'
    tariff_class: str | None = None
    price_snapshot_id: str

    @model_validator(mode='after')
    def valid_price(self):
        money(self.unit_price_decimal)
        require(bool(self.price_snapshot_id), 'Price snapshot required')
        return self

    @property
    def amount(self) -> Decimal:
        return Decimal(self.token_quantity) * Decimal(self.unit_price_decimal) / Decimal(1_000_000)


class Tariff(Strict):
    snapshot_id: str
    # Disjoint full input rates, with optional incremental cache-write surcharge.
    rates: dict[str, str]
    billing_kind: Literal['metered_api', 'included_plan', 'local'] = 'metered_api'

    @model_validator(mode='after')
    def known_tariff(self):
        allowed = {'input_uncached', 'input_cache_read', 'input_cache_write', 'cache_write_surcharge', 'output_total'}
        require(bool(self.snapshot_id), 'Snapshot required')
        require(set(self.rates) <= allowed and bool(self.rates), 'Unknown or empty tariff')
        require({'input_uncached', 'output_total'} <= set(self.rates), 'Input/output tariff required')
        require('cache_write_surcharge' not in self.rates or 'input_cache_write' in self.rates, 'Surcharge requires explicit cache-write partition')
        for rate in self.rates.values():
            money(rate)
        return self

    def reserve(self, max_input: int, max_output: int) -> int:
        require(max_input > 0 and max_output > 0, 'Positive token bounds required')
        input_prices = [Decimal(self.rates[k]) for k in self.rates if k.startswith('input_')]
        write = Decimal(self.rates.get('input_cache_write', '0')) + Decimal(self.rates.get('cache_write_surcharge', '0'))
        worst_input = max(*input_prices, write)
        return money((max_input * worst_input + max_output * Decimal(self.rates['output_total'])) / 1_000_000)

    def bill(self, raw_usage: dict | None) -> tuple[TokenUsage, list[BilledComponent], Decimal | None]:
        unknown = TokenUsage(input_total=None, input_cached=None, input_uncached=None,
                             output_total=None, output_reasoning=None, source='unknown')
        if not raw_usage:
            return unknown, [], None
        # Unsupported partitions remain unresolved, never guessed as zero-cost input.
        total, output = raw_usage.get('prompt_tokens'), raw_usage.get('completion_tokens')
        if total is None or output is None:
            return unknown, [], None
        require(type(total) is int and type(output) is int and total >= 0 and output >= 0, 'Invalid provider token totals')
        details = raw_usage.get('prompt_tokens_details') or {}
        reasoning = (raw_usage.get('completion_tokens_details') or {}).get('reasoning_tokens')
        cached_reported = 'prompt_cache_hit_tokens' in raw_usage or 'cached_tokens' in details
        write_reported = 'cache_write_tokens' in raw_usage
        if ('input_cache_read' in self.rates and not cached_reported) or ('input_cache_write' in self.rates and not write_reported):
            # Totals alone do not identify tariff-specific input partitions.
            usage = TokenUsage(input_total=total, input_cached=None, input_uncached=None,
                               output_total=output, output_reasoning=reasoning, source='provider')
            return usage, [], None
        cached = raw_usage.get('prompt_cache_hit_tokens', details.get('cached_tokens', 0))
        write = raw_usage.get('cache_write_tokens', 0)
        require(type(cached) is int and type(write) is int and cached >= 0 and write >= 0 and cached + write <= total, 'Invalid input partition')
        uncached = total - cached - write
        reported_miss = raw_usage.get('prompt_cache_miss_tokens')
        require(reported_miss is None or reported_miss == uncached, 'Cache miss partition inconsistent')
        usage = TokenUsage(input_total=total, input_cached=cached, input_uncached=uncached if write == 0 else None,
                           output_total=output, output_reasoning=reasoning, source='provider')
        components = []
        for category, quantity in [('input_uncached', uncached), ('input_cache_read', cached),
                                   ('input_cache_write', write), ('output_total', output)]:
            if quantity and category not in self.rates:
                raise ValueError('Unrepresentable provider tariff component')
            if category in self.rates:
                components.append(BilledComponent(category=category, token_quantity=quantity,
                    unit_price_decimal=self.rates[category], price_snapshot_id=self.snapshot_id))
        if 'cache_write_surcharge' in self.rates:
            components.append(BilledComponent(category='cache_write_surcharge', token_quantity=write,
                unit_price_decimal=self.rates['cache_write_surcharge'], price_snapshot_id=self.snapshot_id))
        cost = sum((c.amount for c in components), Decimal(0)) if self.billing_kind == 'metered_api' else None
        return usage, components, cost


class Ledger:
    def __init__(self, store: Store):
        self.store = store

    def configure(self, cap: Decimal | str) -> None:
        with self.store.connection() as db, transaction(db):
            row = db.execute('SELECT cap FROM generation_budget').fetchone()
            if row:
                require(row[0] == money(cap), 'Budget cap is immutable; use a new database for a new budget')
            else:
                db.execute('INSERT INTO generation_budget(id,cap) VALUES(1,?)', (money(cap),))

    @staticmethod
    def _liabilities(db) -> int:
        return db.execute("SELECT COALESCE(SUM(liability),0) FROM generation_calls WHERE status IN ('active','unresolved')").fetchone()[0] + db.execute('SELECT COALESCE(SUM(unspent),0) FROM generation_reservations').fetchone()[0]

    def enqueue(self, job_id: str, cohort: str, target: Target) -> None:
        with self.store.connection() as db, transaction(db):
            old = db.execute('SELECT target_hash,cohort FROM generation_jobs WHERE job_id=?', (job_id,)).fetchone()
            if old:
                require((old[0], old[1]) == (target.identity, cohort), 'Job ID reused with another target/cohort')
                return
            db.execute("INSERT INTO generation_jobs(job_id,cohort,target_hash,target_json,status) VALUES(?,?,?,?,'queued')",
                       (job_id, cohort, target.identity, encoded(target)))

    def enqueue_record(self, job_id: str, cohort: str, body: dict) -> None:
        """Queue work that has no generation target (a certification) under the same lease and budget rules."""
        with self.store.connection() as db, transaction(db):
            if db.execute('SELECT 1 FROM generation_jobs WHERE job_id=?', (job_id,)).fetchone():
                return
            text = canonical(body).decode()
            db.execute("INSERT INTO generation_jobs(job_id,cohort,target_hash,target_json,status) VALUES(?,?,?,?,'queued')",
                       (job_id, cohort, digest(body), text))

    def certified(self, job_id: str, owner: str, now: int, item_id: str, revision: int) -> None:
        with self.store.connection() as db, transaction(db):
            self.require_lease(db, job_id, owner, now)
            db.execute("UPDATE generation_jobs SET status='ready',reason='certified',result_item_id=?,result_item_revision=?,lease_owner=NULL,lease_until_ms=NULL WHERE job_id=?",
                       (item_id, revision, job_id))
            db.execute('UPDATE generation_reservations SET unspent=0 WHERE job_id=?', (job_id,))

    def job(self, job_id: str) -> dict:
        with self.store.connection() as db:
            row = db.execute('SELECT * FROM generation_jobs WHERE job_id=?', (job_id,)).fetchone()
            require(row is not None, 'Unknown generation job')
            return dict(row)

    def claim(self, job_id: str, owner: str, now: int, lease_ms: int) -> bool:
        require(bool(owner) and lease_ms > 0 and now >= 0, 'Invalid lease')
        with self.store.connection() as db, transaction(db):
            return db.execute("UPDATE generation_jobs SET status='leased',lease_owner=?,lease_until_ms=? WHERE job_id=? AND status='queued'",
                              (owner, now + lease_ms, job_id)).rowcount == 1

    @staticmethod
    def require_lease(db, job_id: str, owner: str, now: int):
        job = db.execute('SELECT * FROM generation_jobs WHERE job_id=?', (job_id,)).fetchone()
        require(job is not None and job['status'] == 'leased' and job['lease_owner'] == owner and job['lease_until_ms'] > now,
                'Generation lease is unavailable')
        return job

    def reserve(self, job_id: str, owner: str, now: int, amount: int) -> bool:
        require(type(amount) is int and amount >= 0, 'Invalid reservation')
        with self.store.connection() as db, transaction(db):
            self.require_lease(db, job_id, owner, now)
            require(not db.execute('SELECT 1 FROM generation_reservations WHERE job_id=?', (job_id,)).fetchone(), 'Job already reserved')
            budget = db.execute('SELECT * FROM generation_budget').fetchone()
            require(budget is not None, 'Budget is not configured')
            if budget['accrued'] + self._liabilities(db) + amount > budget['cap']:
                return False
            db.execute('INSERT INTO generation_reservations VALUES(?,?)', (job_id, amount))
            return True

    def candidate(self, job_id: str, owner: str, now: int) -> int:
        with self.store.connection() as db, transaction(db):
            job = self.require_lease(db, job_id, owner, now)
            require(job['candidates_used'] < 2, 'Two candidate limit exhausted')
            count = job['candidates_used'] + 1
            db.execute('UPDATE generation_jobs SET candidates_used=? WHERE job_id=?', (count, job_id))
            return count

    def start_call(self, job_id: str, owner: str, now: int, component: str, number: int,
                   repair: bool, maximum: int, request: dict, logical_id: str) -> str:
        call_id = str(uuid4())
        with self.store.connection() as db, transaction(db):
            job = self.require_lease(db, job_id, owner, now)
            require(number <= job['candidates_used'], 'Candidate not allocated')
            parent = db.execute('SELECT unspent FROM generation_reservations WHERE job_id=?', (job_id,)).fetchone()
            budget = db.execute('SELECT * FROM generation_budget').fetchone()
            require(budget['accrued'] + self._liabilities(db) <= budget['cap'], 'Budget overrun blocks dispatch')
            require(parent is not None and parent[0] >= maximum >= 0, 'Unfunded dispatch')
            if repair:
                prior = db.execute('SELECT record_json FROM generation_calls WHERE job_id=? AND component=? AND candidate_number=? AND repair=0', (job_id, component, number)).fetchone()
                require(prior is not None and prior[0] is not None and json.loads(prior[0])['outcome'] == 'invalid_json', 'Repair only after completed schema-invalid output')
            db.execute('UPDATE generation_reservations SET unspent=unspent-? WHERE job_id=?', (maximum, job_id))
            db.execute("INSERT INTO generation_calls VALUES(?,?,?,?,?,?,?,'active',?,NULL)",
                       (call_id, job_id, logical_id, component, number, int(repair), maximum, canonical({**request, 'started_at_ms': now}).decode()))
        return call_id

    def settle(self, call_id: str, record: dict, actual: Decimal | None) -> None:
        """Reconcile exactly once; missing usage keeps the entire child liability."""
        stated = record.get('accrued_usd')
        require((actual is None and stated is None) or (actual is not None and stated is not None and actual == Decimal(stated)), 'Record cost differs from reconciliation')
        body = canonical(record).decode()
        overrun = False
        with self.store.connection() as db, transaction(db):
            call = db.execute('SELECT * FROM generation_calls WHERE call_id=?', (call_id,)).fetchone()
            require(call is not None, 'Unknown physical call')
            if call['record_json'] is not None:
                require(call['record_json'] == body, 'Physical call already reconciled differently')
                return
            if actual is None:
                db.execute("UPDATE generation_calls SET status='unresolved',record_json=? WHERE call_id=?", (body, call_id))
            else:
                charge = money(actual)
                db.execute("UPDATE generation_calls SET status='resolved',record_json=? WHERE call_id=?", (body, call_id))
                db.execute('UPDATE generation_budget SET accrued=accrued+? WHERE id=1', (charge,))
                overrun = charge > call['liability']
        if overrun:
            raise BudgetOverrun('Actual cost exceeded physical-call reservation; new dispatch is blocked if cap is exhausted')

    def evidence(self, job_id: str, candidate_id: str, body: dict) -> None:
        with self.store.connection() as db, transaction(db):
            db.execute('INSERT INTO generation_evidence VALUES(?,?,?)', (job_id, candidate_id, canonical(body).decode()))

    def terminal(self, job_id: str, owner: str, now: int, status: str, reason: str | None, item_id: str | None = None) -> None:
        require(status in {'pending', 'quarantined'}, 'Ready must be published atomically with its item')
        with self.store.connection() as db, transaction(db):
            self.require_lease(db, job_id, owner, now)
            db.execute('UPDATE generation_jobs SET status=?,reason=?,result_item_id=?,lease_owner=NULL,lease_until_ms=NULL WHERE job_id=?', (status, reason, item_id, job_id))
            db.execute('UPDATE generation_reservations SET unspent=0 WHERE job_id=?', (job_id,))

    def recover(self, now: int) -> int:
        """Expired jobs stay pending; no new tree is silently granted after a crash."""
        with self.store.connection() as db, transaction(db):
            ids = [r[0] for r in db.execute("SELECT job_id FROM generation_jobs WHERE status='leased' AND lease_until_ms<=?", (now,))]
            for job_id in ids:
                for call in db.execute("SELECT * FROM generation_calls WHERE job_id=? AND status='active'", (job_id,)).fetchall():
                    record = {**json.loads(call['request_json']), 'call_id': call['call_id'],
                              'logical_request_id': call['logical_id'], 'component': call['component'],
                              'physical_attempt_number': 1, 'repair': bool(call['repair']),
                              'outcome': 'interrupted_unknown_usage', 'usage': None,
                              'raw_provider_usage': None, 'billed_components': [], 'accrued_usd': None,
                              'reservation_micro_usd': call['liability']}
                    db.execute("UPDATE generation_calls SET status='unresolved',record_json=? WHERE call_id=?", (canonical(record).decode(), call['call_id']))
                db.execute("UPDATE generation_jobs SET status='pending',reason='interrupted',lease_owner=NULL,lease_until_ms=NULL WHERE job_id=?", (job_id,))
                db.execute('UPDATE generation_reservations SET unspent=0 WHERE job_id=?', (job_id,))
            return len(ids)

    def report(self, cohort: str) -> dict:
        with self.store.connection() as db, transaction(db):
            jobs = [dict(r) for r in db.execute('SELECT job_id,status,candidates_used,corpus_hit,retrieval_attempted,result_item_id,result_item_revision,reason FROM generation_jobs WHERE cohort=? ORDER BY job_id', (cohort,))]
            calls = [dict(r) for r in db.execute('SELECT c.* FROM generation_calls c JOIN generation_jobs j USING(job_id) WHERE j.cohort=?', (cohort,))]
            budget = dict(db.execute('SELECT * FROM generation_budget').fetchone())
            liability = self._liabilities(db)
            contexts = {skill: set() for skill in SKILLS}
            ready_revisions_by_skill = {skill: 0 for skill in SKILLS}
            for row in db.execute("SELECT DISTINCT i.item_id,i.revision,json_extract(i.body,'$.target_skill'),json_extract(i.body,'$.answer_key.canonical_sentence') FROM items i JOIN generation_jobs j ON j.result_item_id=i.item_id AND j.result_item_revision=i.revision WHERE j.cohort=? AND j.status='ready' AND j.reason IS NULL", (cohort,)):
                ready_revisions_by_skill[row[2]] += 1
                contexts[row[2]].add(row[3])
            coverage = {skill: len(sentences) for skill, sentences in contexts.items()}
            evidence = [json.loads(r[0]) for r in db.execute('SELECT e.body FROM generation_evidence e JOIN generation_jobs j USING(job_id) WHERE j.cohort=?', (cohort,))]
        costs = [Decimal(json.loads(c['record_json'])['accrued_usd']) for c in calls if c['record_json'] and json.loads(c['record_json']).get('accrued_usd') is not None]
        unresolved = sum(c['status'] != 'resolved' for c in calls)
        ready = len({(j['result_item_id'], j['result_item_revision']) for j in jobs if j['status'] == 'ready' and j['reason'] is None})
        total = sum(costs, Decimal(0))
        arrivals = {}
        for entry in evidence:
            stage = entry['stage']
            result = entry['result'] if isinstance(entry['result'], str) else entry['result']['result']
            table = arrivals.setdefault(stage, {'arrivals': 0, 'pass': 0, 'fail': 0, 'abstain': 0, 'error': 0})
            table['arrivals'] += 1
            table[result] += 1
        queries = sum(j['retrieval_attempted'] for j in jobs)
        token_totals = {}
        for name in ('input_total', 'input_cached', 'input_uncached', 'output_total', 'output_reasoning'):
            known = [json.loads(c['record_json']).get('usage', {}).get(name) for c in calls
                     if c['record_json'] and json.loads(c['record_json']).get('usage') is not None]
            token_totals[name] = {'known_sum': sum(v for v in known if v is not None), 'unknown_calls': len(calls) - sum(v is not None for v in known)}
        return {'jobs': jobs, 'calls': len(calls), 'records': [json.loads(c['record_json']) if c['record_json'] else None for c in calls],
                'known_metered_usd': str(total), 'unresolved_calls': unresolved, 'unique_ready_revisions': ready,
                'cost_per_ready_usd': str(total / ready) if ready and not unresolved else None,
                'cost_per_ready_reason': None if ready and not unresolved else 'no_ready_items_or_unresolved_cost',
                'coverage': coverage, 'coverage_definition': 'distinct_canonical_sentences_per_skill',
                'ready_revisions_by_skill': ready_revisions_by_skill,
                'conditional_stage_arrivals': arrivals, 'token_totals': token_totals,
                'corpus_queries': queries, 'corpus_hits': sum(j['corpus_hit'] for j in jobs),
                'corpus_hit_rate': sum(j['corpus_hit'] for j in jobs) / queries if queries else None,
                'physical_transport_retries': 0,
                'schema_repairs': sum(c['repair'] for c in calls),
                'budget_micro_usd': {**budget, 'liabilities': liability}}
