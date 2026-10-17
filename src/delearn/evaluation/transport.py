"""Bounded portable evaluation calls and atomic panel/physical-attempt liabilities."""
from __future__ import annotations

import json
import sqlite3
import time
import urllib.error
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError
from delearn.domain.contracts import require
from delearn.generation.ledger import Tariff, money
from delearn.generation.llm import Route, HTTPTransport, ENVELOPE, render
from delearn.repro import canonical, digest
from .records import BaselineOutput, baseline_input, safe_facts, accepted_answers

BASELINE_TASK = ('Diagnose the learner slot using all supplied facts, not an assumed task-focus label. '
                 'Distinguish grammatical alternatives from construction mismatch. '
                 'Permitted violated_skills: noun_gender, prep_case, perfekt_aux, partizip_ii, '
                 'praeteritum_strong, praesens_form, passive_aux. Required cross-field contract: '
                 'correct => task_compatibility=compatible and violated_skills=[]; '
                 'incorrect => task_compatibility=incompatible and nonempty supported violated_skills; '
                 'unknown or ambiguous => task_compatibility=undetermined and violated_skills=[]. '
                 'Compatibility refers to the complete assessed slot tuple, not merely fitting the broad construction. '
                 'Grammaticality is a separate whole-sentence axis: a grammatical alternative may be task-incompatible. '
                 'Keep reason within 240 characters. If evidence is insufficient, abstain rather than invent a violation. '
                 'Do not infer an error from a requested construction alone.')


def prompt(component, item):
    if component == 'diagnosis_baseline':
        return ENVELOPE.format(task=BASELINE_TASK, schema=canonical(BaselineOutput.model_json_schema()).decode(),
                               input=canonical(baseline_input(item)).decode()), BaselineOutput
    require(component == 'judge', 'Unsupported evaluation component')
    data = {'candidate_sentence': item.candidate_sentence, 'gap_span': item.candidate_span.model_dump(),
            'accepted_answers': accepted_answers(item), 'required_construction': item.required_construction,
            'fixed_argument_facts': safe_facts(item),
            'instruction_code': 'evaluate_supplied_form_constraints'}
    return render('judge', data)


class SpendCapExceeded(ValueError):
    """A physical attempt was refused before allocation/transport dispatch."""


class DispatchHalted(ValueError):
    """The frozen model/cost bound failed; the entire execution is blocked."""


class SavedCompletionError(RuntimeError):
    def __init__(self, original_error_type, message):
        self.original_error_type=original_error_type
        super().__init__(message)


def failure_name(exc):
    return getattr(exc,'original_error_type',type(exc).__name__)


class Budget:
    """Global tree funding plus optional cross-panel physical-spend ceiling."""
    def __init__(self, path: Path, cap_usd, *, spend_scope=None, spend_cap_usd=None):
        require((spend_scope is None)==(spend_cap_usd is None), 'Spend scope and cap must be supplied together')
        require(spend_scope is None or (isinstance(spend_scope,str) and bool(spend_scope.strip())
                and 0 < money(spend_cap_usd) <= money(cap_usd)), 'Invalid scoped spend cap')
        self.path, self.spend_scope = path, spend_scope
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS budget(cap INTEGER NOT NULL, accrued INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS panels(id TEXT PRIMARY KEY, unspent INTEGER NOT NULL, plan TEXT NOT NULL, cohort TEXT);
                CREATE TABLE IF NOT EXISTS attempts(id TEXT PRIMARY KEY, panel TEXT NOT NULL, liability INTEGER NOT NULL,
                    status TEXT NOT NULL, request TEXT NOT NULL, record TEXT);
                CREATE TABLE IF NOT EXISTS spend_limits(id TEXT PRIMARY KEY, cap INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS attempt_spend_scopes(attempt_id TEXT PRIMARY KEY, scope TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS logical_outcomes(id TEXT PRIMARY KEY, panel TEXT NOT NULL,
                    identity TEXT NOT NULL, state TEXT NOT NULL, output TEXT, call_id TEXT, error TEXT);
                CREATE TABLE IF NOT EXISTS checkpoints(panel TEXT NOT NULL, name TEXT NOT NULL, output TEXT NOT NULL,
                    PRIMARY KEY(panel,name));
                CREATE TABLE IF NOT EXISTS dispatch_halt(id INTEGER PRIMARY KEY CHECK(id=1), call_id TEXT NOT NULL);
            ''')
            if 'cohort' not in {r[1] for r in db.execute('PRAGMA table_info(panels)')}:
                db.execute('ALTER TABLE panels ADD COLUMN cohort TEXT')
            db.execute('CREATE TABLE IF NOT EXISTS cohort_budgets(id TEXT PRIMARY KEY, cap INTEGER NOT NULL, accrued INTEGER NOT NULL)')
            row = db.execute('SELECT cap FROM budget').fetchone()
            if row: require(row[0] == money(cap_usd), 'Immutable budget cap')
            else: db.execute('INSERT INTO budget VALUES(?,0)', (money(cap_usd),))
            if spend_scope is not None:
                limit=money(spend_cap_usd)
                db.execute('INSERT OR IGNORE INTO spend_limits VALUES(?,?)',(spend_scope,limit))
                require(db.execute('SELECT cap FROM spend_limits WHERE id=?',(spend_scope,)).fetchone()[0]==limit,
                        'Immutable scoped spend cap')

    @staticmethod
    def _require_dispatch_open(db):
        if db.execute('SELECT 1 FROM dispatch_halt').fetchone() is not None:
            raise DispatchHalted('Physical cost bound violated or frozen model identity changed; dispatch halted')

    def ensure_dispatch_open(self):
        with self.connection() as db: self._require_dispatch_open(db)

    @staticmethod
    def scoped_spend(db, scope):
        accrued=liability=0
        for row in db.execute('SELECT a.* FROM attempts a JOIN attempt_spend_scopes s ON a.id=s.attempt_id WHERE s.scope=?',(scope,)):
            if row['status'] in {'active','unresolved'}:
                liability+=row['liability']
            elif row['record'] is not None:
                record=json.loads(row['record'])
                if record.get('accrued_usd') is not None: accrued+=money(record['accrued_usd'])
        return {'accrued_micro_usd':accrued,'liability_micro_usd':liability}

    def connection(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def liability(db):
        return db.execute('SELECT COALESCE(SUM(unspent),0) FROM panels').fetchone()[0] + db.execute("SELECT COALESCE(SUM(liability),0) FROM attempts WHERE status IN ('active','unresolved')").fetchone()[0]

    def reserve_panel(self, panel_id, plan, amount, *, cohort=None, cohort_cap_usd=None):
        require(type(amount) is int and amount >= 0, 'Integer commitment required')
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            require(not db.execute('SELECT 1 FROM panels WHERE id=?', (panel_id,)).fetchone(), 'Panel already committed')
            cap, accrued = db.execute('SELECT cap,accrued FROM budget').fetchone()
            if accrued + self.liability(db) + amount > cap: return False
            require((cohort is None)==(cohort_cap_usd is None), 'Cohort and cap must be supplied together')
            if cohort is not None:
                limit=money(cohort_cap_usd)
                prior=db.execute('SELECT cap,accrued FROM cohort_budgets WHERE id=?',(cohort,)).fetchone()
                if prior: require(prior['cap']==limit,'Immutable cohort cap')
                else:
                    db.execute('INSERT INTO cohort_budgets VALUES(?,?,0)',(cohort,limit))
                    prior={'cap':limit,'accrued':0}
                unspent=db.execute('SELECT COALESCE(SUM(unspent),0) FROM panels WHERE cohort=?',(cohort,)).fetchone()[0]
                children=db.execute("SELECT COALESCE(SUM(a.liability),0) FROM attempts a JOIN panels p ON a.panel=p.id WHERE p.cohort=? AND a.status IN ('active','unresolved')",(cohort,)).fetchone()[0]
                if prior['accrued']+unspent+children+amount>limit: return False
            db.execute('INSERT INTO panels(id,unspent,plan,cohort) VALUES(?,?,?,?)', (panel_id, amount, canonical(plan).decode(),cohort))
            return True

    def reserve_batch(self, entries, *, resume=False):
        """Atomically fund all cohorts before any transport is constructed."""
        require(bool(entries) and len({e['id'] for e in entries})==len(entries),'Unique batch panels required')
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            self._require_dispatch_open(db)
            updates=[]; extra=0
            for entry in entries:
                panel,plan,amount=entry['id'],entry['plan'],entry['amount']
                require(type(amount) is int and amount>=0,'Integer commitment required')
                old=db.execute('SELECT * FROM panels WHERE id=?',(panel,)).fetchone()
                if old is None:
                    updates.append((panel,amount,canonical(plan).decode(),True)); extra+=amount
                else:
                    require(resume and old['plan']==canonical(plan).decode() and old['cohort'] is None,'Batch resume differs from frozen plan')
                    claimed=db.execute('SELECT COUNT(*) FROM logical_outcomes WHERE panel=?',(panel,)).fetchone()[0]
                    maximum=plan['per_logical_commitment_micro_usd']
                    remaining=(plan['requests']-claimed)*maximum
                    allocated=db.execute('SELECT COALESCE(SUM(liability),0) FROM attempts WHERE panel=?',(panel,)).fetchone()[0]
                    require(0<=remaining<=amount-allocated,'Invalid remaining logical funding')
                    extra+=remaining-old['unspent']; updates.append((panel,remaining,canonical(plan).decode(),False))
            cap,accrued=db.execute('SELECT cap,accrued FROM budget').fetchone()
            if accrued+self.liability(db)+extra>cap: return False
            for panel,remaining,encoded,new in updates:
                if new: db.execute('INSERT INTO panels VALUES(?,?,?,NULL)',(panel,remaining,encoded))
                else:
                    db.execute("UPDATE attempts SET status='unresolved' WHERE panel=? AND status='active'",(panel,))
                    db.execute('UPDATE panels SET unspent=? WHERE id=?',(remaining,panel))
            return True

    def verify_reserved(self, panel_id, plan):
        with self.connection() as db:
            old=db.execute('SELECT plan FROM panels WHERE id=?',(panel_id,)).fetchone()
            require(old is not None and old['plan']==canonical(plan).decode(),'Reserved plan differs')
        return True

    def checkpoint(self, panel_id, name, output=None):
        with self.connection() as db:
            if output is None:
                row=db.execute('SELECT output FROM checkpoints WHERE panel=? AND name=?',(panel_id,name)).fetchone()
                return json.loads(row[0]) if row else None
            encoded=canonical(output).decode()
            db.execute('BEGIN IMMEDIATE')
            old=db.execute('SELECT output FROM checkpoints WHERE panel=? AND name=?',(panel_id,name)).fetchone()
            require(old is None or old[0]==encoded,'Completed checkpoint cannot change')
            db.execute('INSERT OR IGNORE INTO checkpoints VALUES(?,?,?)',(panel_id,name,encoded))
            return output

    def claim_logical(self, panel_id, identity):
        key=digest({'panel':panel_id,'request':{k:identity[k] for k in ('example_id','component','replicate','evaluation_mode')}})
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            parent=db.execute('SELECT plan FROM panels WHERE id=?',(panel_id,)).fetchone()
            require(parent is not None,'Panel must be reserved before dispatch')
            plan=json.loads(parent['plan'])
            slot={k:identity[k] for k in ('example_id','component','replicate','evaluation_mode')}
            require('logical_slots' not in plan or slot in plan['logical_slots'],'Logical request outside frozen worklist')
            old=db.execute('SELECT * FROM logical_outcomes WHERE id=?',(key,)).fetchone()
            if old is not None:
                require(old['identity']==canonical(identity).decode(),'Logical identity changed')
                return key,False,dict(old)
            db.execute("INSERT INTO logical_outcomes VALUES(?,?,?,'active',NULL,NULL,NULL)",(key,panel_id,canonical(identity).decode()))
            return key,True,None

    def finish_logical(self, key, *, output=None, call_id=None, error=None):
        require((output is None)!=(error is None),'Logical outcome must be success or failure')
        state='completed' if output is not None else 'failed'
        encoded=canonical(output).decode() if output is not None else None
        encoded_error=canonical(error).decode() if error is not None else None
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            old=db.execute('SELECT * FROM logical_outcomes WHERE id=?',(key,)).fetchone()
            require(old is not None,'Unclaimed logical request')
            if old['state']!='active':
                require((old['state'],old['output'],old['call_id'],old['error'])==(state,encoded,call_id,encoded_error),'Logical reconciliation differs')
                return
            db.execute('UPDATE logical_outcomes SET state=?,output=?,call_id=?,error=? WHERE id=?',(state,encoded,call_id,encoded_error,key))

    def available(self, *, cohort=None, cohort_cap_usd=None):
        """Pre-dispatch snapshot; atomic reservation remains authoritative."""
        with self.connection() as db:
            cap,accrued=db.execute('SELECT cap,accrued FROM budget').fetchone()
            result={'global_remaining_micro_usd':cap-accrued-self.liability(db)}
            if cohort is not None:
                require(cohort_cap_usd is not None,'Cohort cap required')
                limit=money(cohort_cap_usd)
                row=db.execute('SELECT cap,accrued FROM cohort_budgets WHERE id=?',(cohort,)).fetchone()
                if row: require(row['cap']==limit,'Immutable cohort cap')
                spent=row['accrued'] if row else 0
                parents=db.execute('SELECT COALESCE(SUM(unspent),0) FROM panels WHERE cohort=?',(cohort,)).fetchone()[0]
                children=db.execute("SELECT COALESCE(SUM(a.liability),0) FROM attempts a JOIN panels p ON a.panel=p.id WHERE p.cohort=? AND a.status IN ('active','unresolved')",(cohort,)).fetchone()[0]
                result['cohort_remaining_micro_usd']=limit-spent-parents-children
            return result

    def allocate(self, panel_id, maximum, request):
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            cap, accrued = db.execute('SELECT cap,accrued FROM budget').fetchone()
            self._require_dispatch_open(db)
            require(accrued + self.liability(db) <= cap, 'Budget exceeded')
            parent = db.execute('SELECT unspent FROM panels WHERE id=?', (panel_id,)).fetchone()
            require(parent is not None and parent[0] >= maximum >= 0, 'Panel must be fully reserved before dispatch')
            if request.get('logical_key') is not None:
                logical=db.execute('SELECT state,panel FROM logical_outcomes WHERE id=?',(request['logical_key'],)).fetchone()
                require(logical is not None and logical['state']=='active' and logical['panel']==panel_id,'Terminal logical request cannot dispatch')
                claimed=db.execute("SELECT COUNT(*) FROM attempts WHERE panel=? AND json_extract(request,'$.logical_key')=?",(panel_id,request['logical_key'])).fetchone()[0]
                require(claimed<6,'Logical attempt tree exhausted')
            if self.spend_scope is not None:
                limit=db.execute('SELECT cap FROM spend_limits WHERE id=?',(self.spend_scope,)).fetchone()[0]
                used=self.scoped_spend(db,self.spend_scope)
                if sum(used.values())+maximum>limit:
                    raise SpendCapExceeded('Scoped spend cap cannot fund the next physical attempt')
            call_id = str(uuid4())
            db.execute('UPDATE panels SET unspent=unspent-? WHERE id=?', (maximum, panel_id))
            db.execute("INSERT INTO attempts VALUES(?,?,?,'active',?,NULL)", (call_id, panel_id, maximum, canonical(request).decode()))
            if self.spend_scope is not None:
                db.execute('INSERT INTO attempt_spend_scopes VALUES(?,?)',(call_id,self.spend_scope))
            return call_id

    def settle(self, call_id, record, actual):
        body = canonical(record).decode()
        stated=record['accrued_usd']
        require((stated is None and actual is None) or (stated is not None and actual is not None and Decimal(stated)==actual), 'Cost record mismatch')
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            old = db.execute('SELECT * FROM attempts WHERE id=?', (call_id,)).fetchone()
            require(old is not None, 'Unknown physical attempt')
            if old['record'] is not None:
                require(old['record'] == body, 'Reconciliation differs'); return
            usage=record.get('usage') or {}
            nonmetered_known=record.get('billing_kind') in {'included_plan','local'} and usage.get('input_total') is not None and usage.get('output_total') is not None
            status='resolved' if actual is not None else 'resolved_nonmetered' if nonmetered_known else 'unresolved'
            db.execute('UPDATE attempts SET record=?,status=? WHERE id=?', (body, status, call_id))
            if (record.get('response_sha256') is not None and record.get('expected_model') is not None
                    and record.get('returned_model')!=record['expected_model']):
                db.execute('INSERT OR IGNORE INTO dispatch_halt VALUES(1,?)',(call_id,))
            if actual is not None:
                charge = money(actual)
                db.execute('UPDATE budget SET accrued=accrued+?', (charge,))
                db.execute('UPDATE cohort_budgets SET accrued=accrued+? WHERE id=(SELECT cohort FROM panels WHERE id=?)',(charge,old['panel']))
                if charge>old['liability']: db.execute('INSERT OR IGNORE INTO dispatch_halt VALUES(1,?)',(call_id,))
        if actual is not None: require(charge <= old['liability'], 'Actual cost exceeds physical commitment')

    def close_panel(self, panel_id):
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            # Interrupted physical attempts retain their liability, not a zero charge.
            db.execute("UPDATE attempts SET status='unresolved' WHERE panel=? AND status='active'", (panel_id,))
            db.execute('UPDATE panels SET unspent=0 WHERE id=? AND unspent<>0', (panel_id,))

    def report(self,panel_id=None):
        with self.connection() as db:
            cap, accrued = db.execute('SELECT cap,accrued FROM budget').fetchone()
            rows=list(db.execute('SELECT * FROM attempts'+(' WHERE panel=?' if panel_id is not None else '')+' ORDER BY rowid', (panel_id,) if panel_id is not None else ()))
            records = []
            for row in rows:
                records.append(json.loads(row['record']) if row['record'] else {**json.loads(row['request']), 'call_id': row['id'], 'outcome': 'interrupted_unknown_usage', 'accrued_usd': None, 'raw_provider_usage': None, 'billed_components': [], 'reservation_micro_usd': row['liability']})
            return {'cap_micro_usd': cap, 'accrued_micro_usd': accrued, 'liability_micro_usd': self.liability(db),
                    'unresolved_attempts': sum(r['status']=='unresolved' for r in rows),
                    'global_unresolved_attempts': db.execute("SELECT COUNT(*) FROM attempts WHERE status='unresolved'").fetchone()[0],
                    'panel_id':panel_id, 'records': records,'dispatch_halted':db.execute('SELECT 1 FROM dispatch_halt').fetchone() is not None,
                    'cohort_budgets':[dict(r) for r in db.execute('SELECT id,cap,accrued FROM cohort_budgets ORDER BY id')],
                    'spend_limits':[dict(r)|self.scoped_spend(db,r['id']) for r in db.execute('SELECT id,cap FROM spend_limits ORDER BY id')]}


class FixtureTransport:
    """Exact request-hash recordings. Missing recordings fail; never use network."""
    def __init__(self, path: Path):
        self.path = path

    def __call__(self, payload):
        body = json.loads((self.path / (digest(payload) + '.json')).read_text(encoding='utf-8'))
        require(body['request_sha256'] == digest(payload), 'Fixture request hash mismatch')
        return body['response']


class EvaluationClient:
    def __init__(self, budget: Budget, panel_id: str, *, transport=None, live=False, journal=False):
        require(transport is not None or live, 'Explicit transport or live opt-in required')
        self.budget, self.panel_id = budget, panel_id
        self.transport = transport if transport is not None else HTTPTransport()
        self.live, self.journal = live, journal
        self.raw = {r['call_id']:r['raw_response'] for r in budget.report(panel_id)['records'] if r.get('raw_response') is not None} if journal else {}

    @staticmethod
    def _raise_saved(error):
        classes={'ValueError':ValueError,'RuntimeError':RuntimeError,'SpendCapExceeded':SpendCapExceeded}
        if error['type'] in classes: raise classes[error['type']](error['message'])
        raise SavedCompletionError(error['type'],error['message'])

    def complete(self, item, component, route: Route, replicate=0, *, evaluation_mode='diagnosis'):
        self.recovered_latency_ms=None
        if not self.journal:
            return self._complete(item,component,route,replicate,evaluation_mode=evaluation_mode)
        text,schema=prompt(component,item)
        identity={'example_id':item.example_id,'component':component,'replicate':replicate,'evaluation_mode':evaluation_mode,'source':'live' if self.live else 'fixture',
                  'prompt_sha256':digest(text),'schema_sha256':digest(schema.model_json_schema()),
                  'route_sha256':digest(route.model_dump(mode='json'))}
        key,created,old=self.budget.claim_logical(self.panel_id,identity)
        if not created:
            if old['state']=='completed':
                records=[r for r in self.budget.report(self.panel_id)['records'] if r.get('logical_key')==key]
                self.recovered_latency_ms=sum(r.get('latency_ms',0) for r in records)
                return schema.model_validate_json(old['output']),old['call_id']
            if old['state']=='failed': self._raise_saved(json.loads(old['error']))
            # A crash can occur after physical settlement but before logical commit.
            history=[r for r in self.budget.report(self.panel_id)['records'] if r.get('logical_key')==key]
            completed=[r for r in history if r.get('outcome')=='completed' and r.get('parsed_output') is not None]
            if completed:
                require(len(completed)==1,'Duplicate completed logical request')
                saved=completed[0]; parsed=schema.model_validate(saved['parsed_output'])
                self.recovered_latency_ms=sum(r.get('latency_ms',0) for r in history)
                self.budget.finish_logical(key,output=parsed.model_dump(mode='json'),call_id=saved['call_id'])
                return parsed,saved['call_id']
            # Even an uncertain/unfinished attempt is not dispatched again.
            error=({'type':'ValueError','message':'invalid_output_after_one_repair'} if history and history[-1].get('outcome')=='invalid_output' and history[-1].get('repair_of') is not None else
                   {'type':'RuntimeError','message':'interrupted_logical_request_not_redispatched'})
            self.budget.finish_logical(key,error=error)
            self._raise_saved(error)
        try:
            parsed,call=self._complete(item,component,route,replicate,evaluation_mode=evaluation_mode,logical_key=key)
        except Exception as exc:
            self.budget.finish_logical(key,error={'type':type(exc).__name__,'message':str(exc)})
            raise
        self.budget.finish_logical(key,output=parsed.model_dump(mode='json'),call_id=call)
        return parsed,call

    def _complete(self, item, component, route: Route, replicate=0, *, evaluation_mode='diagnosis', logical_key=None):
        text, schema = prompt(component, item)
        initial = str(uuid4())
        for repair in (False, True):
            logical = str(uuid4()) if repair else initial
            message = text + ('\nReturn a fresh object matching the original schema. The prior output was schema-invalid.' if repair else '')
            require(len(message.encode('utf8')) + 128 <= route.max_input_tokens, 'Prompt exceeds committed input bound')
            for attempt in range(1, 4):
                payload = route.payload(message)
                metadata = {'example_id': item.example_id, 'component': component, 'replicate': replicate,
                            'logical_request_id': logical, 'repair_of': initial if repair else None, 'physical_attempt': attempt,
                            'input_sha256': digest(payload),
                            'effective_parameters': {k:v for k,v in payload.items() if k!='messages'}, 'prompt_template_sha256': digest([ENVELOPE, BASELINE_TASK if component == 'diagnosis_baseline' else 'judge-v1']),
                            'schema_sha256': digest(schema.model_json_schema()), 'route_sha256': digest(route.model_dump(mode='json')),
                            'expected_model': route.actual_model, 'model_family': route.family,
                            'price_snapshot_id': route.tariff.snapshot_id, 'billing_kind': route.tariff.billing_kind,
                            'output_cap_enforced': route.hard_output_limit, 'endpoint_max_attempts': route.endpoint_max_attempts,
                            'source': 'live' if self.live else 'fixture', 'evaluation_mode': evaluation_mode}
                if logical_key is not None: metadata['logical_key']=logical_key
                maximum = route.maximum if self.live and route.tariff.billing_kind == 'metered_api' else 0
                call_id = self.budget.allocate(self.panel_id, maximum, metadata)
                record = {**metadata, 'call_id': call_id, 'raw_provider_usage': None, 'usage': None,
                          'billed_components': [], 'accrued_usd': None, 'fixture_equivalent_usd': None,
                          'returned_model': None, 'reservation_micro_usd': maximum, 'outcome': 'provider_error',
                          'response_sha256': None, 'http_status': None}
                actual, parsed, retry, invalid, failure = None, None, False, False, None
                started = time.perf_counter_ns()
                try:
                    response = self.transport(payload)
                    self.raw[call_id] = response
                    if logical_key is not None: record['raw_response']=dict(response)
                    record.update(response_sha256=digest(response), raw_provider_usage=response.get('usage'), returned_model=response.get('model'),
                                  http_status=getattr(response,'http_status',None),provider_request_id=getattr(response,'provider_request_id',None) or response.get('id'))
                    usage, components, bill = route.tariff.bill(response.get('usage'))
                    record.update(usage=usage.model_dump(mode='json'), billed_components=[c.model_dump(mode='json') for c in components])
                    actual = bill if self.live and response.get('model')==route.actual_model else None if self.live else Decimal(0)
                    if not self.live: record['fixture_equivalent_usd'] = str(bill) if bill is not None else None
                    record['accrued_usd'] = str(actual) if actual is not None else None
                    require(response.get('model') == route.actual_model, 'Frozen model identity changed')
                    choices = response.get('choices')
                    require(isinstance(choices, list) and len(choices) == 1 and choices[0].get('finish_reason') == 'stop', 'Incomplete completion')
                    content = choices[0]['message']['content']
                    require(isinstance(content, str), 'Text completion required')
                    try: parsed = schema.model_validate_json(content)
                    except (ValidationError, ValueError): invalid = True; record['outcome'] = 'invalid_output'
                    else: record['outcome'] = 'completed'
                    if logical_key is not None and parsed is not None: record['parsed_output']=parsed.model_dump(mode='json')
                except Exception as exc:
                    failure = type(exc).__name__; record['error_code'] = failure
                    if isinstance(exc, urllib.error.HTTPError): record['http_status'] = exc.code
                    retry = isinstance(exc, (TimeoutError, urllib.error.URLError)) and (not isinstance(exc, urllib.error.HTTPError) or exc.code in {429, 500, 502, 503, 504})
                finally:
                    if not self.live and actual is None: actual = Decimal(0); record['accrued_usd'] = '0'
                    record['latency_ms'] = (time.perf_counter_ns() - started) / 1e6
                    self.budget.settle(call_id, record, actual)
                if parsed is not None: return parsed, call_id
                if invalid: break  # only completed schema-invalid text authorizes one repair
                if not retry or attempt == 3: raise RuntimeError(failure or 'provider_error')
        raise ValueError('invalid_output_after_one_repair')


def tree_commitment(route: Route, logical_requests: int, *, live=True):
    require(logical_requests >= 0, 'Nonnegative request count required')
    return logical_requests * 6 * route.maximum if live and route.tariff.billing_kind == 'metered_api' else 0


def projection(panel_items, repeat_items):
    """Published peak tariff, explicit count assumptions; not a measured pilot."""
    require(type(panel_items) is int and panel_items>0 and type(repeat_items) is int and repeat_items>=0, 'Explicit positive panel and nonnegative repeat counts required')
    rates = Tariff(snapshot_id='deepseek-flash-published-peak', rates={'input_uncached': '0.30', 'input_cache_read': '0.006', 'output_total': '1.20'})
    output = {}
    for component, i, o, requests in [('diagnosis_baseline',850,180,panel_items+2*repeat_items), ('judge',750,120,2*panel_items+2*repeat_items)]:
        cost = (Decimal(i)*Decimal('.30') + Decimal(o)*Decimal('1.20')) / 1_000_000
        output[component] = {'first_attempt_usd': str(cost), 'logical_requests': requests,
                             'projected_first_pass_usd': str(cost * requests),
                             'six_attempt_token_model_usd': str(cost * requests * 6),
                             'bounded_8000_input_512_output_micro_usd': rates.reserve(8000,512) * requests * 6}
    return {'source': 'https://api-docs.deepseek.com/quick_start/pricing', 'kind': 'projection_not_measured',
            'rates_per_million_usd': rates.rates, 'panel_items': panel_items, 'repeat_items': repeat_items,
            'components': output, 'caveat': 'Unselected panel-size assumptions; judge includes normal and shadow populations. Token means are not reservation bounds; refresh/freeze actual route tariff before dispatch. No cache benefit assumed.'}
