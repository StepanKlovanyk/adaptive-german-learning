"""Durable bank-first jobs; no item is visible before atomic final admission."""
from __future__ import annotations

import time
from uuid import uuid4

from delearn.domain.contracts import TaskBankItem, ValidationStage, require
from delearn.domain.boundaries import validate_pair
from delearn.generation.models import Target, Candidate, CheckResult, construct, INSTRUCTIONS
from delearn.generation.llm import PortableClient, Route, JudgeOutput, TopicJudgeOutput, LLMFailure
from delearn.generation.content import check_content, check_source_content, contract_revision
from delearn.generation.ledger import Ledger
from delearn.storage.repository import Store, encoded
from delearn.storage.database import transaction
from delearn.repro import digest


class IndependentJudge:
    revision = 'independent-judge-v1'

    def __init__(self, client: PortableClient, route: Route):
        self.client, self.route = client, route

    def __call__(self, target, key, job_id, owner, number):
        return self.evaluate(target, key, job_id, owner, number)

    def revision_for(self, target):
        return self.revision if target.content_policy is None else 'independent-judge-content-v2'

    def evaluate(self, target, key, job_id, owner, number, *, candidate_sentence=None, candidate_span=None):
        # Construct an explicit allowlist, not a dump of the item/job/stage records.
        require(candidate_sentence is None or (candidate_span is not None and candidate_span.end <= len(candidate_sentence)), 'Shadow judge needs the actual span')
        data = {'candidate_sentence': candidate_sentence if candidate_sentence is not None else key.canonical_sentence,
                'gap_span': (candidate_span if candidate_span is not None else key.gap_span).model_dump(),
                'accepted_answers': key.accepted_answers, 'required_construction': target.constraint.construction,
                'fixed_argument_facts': target.fixed_argument_facts,
                'target_lemma': target.unit.lemma,
                'expected_morph': target.constraint.expected_morph.model_dump(exclude_none=True),
                'fixed_context_morph': (target.constraint.hard_context_morph.model_dump(exclude_none=True)
                                        if target.constraint.hard_context_morph is not None else None),
                'instruction_code': INSTRUCTIONS[target.constraint.skill]}
        if target.content_policy is not None:
            data['content_policy'] = target.content_policy.model_dump(mode='json')
            data['instruction_context'] = {
                'instruction_code': INSTRUCTIONS[target.constraint.skill],
                'target_lemma_hint': target.unit.lemma,
                'required_answer_features': target.constraint.expected_morph.model_dump(exclude_none=True),
                'fixed_context_features': data['fixed_context_morph'],
            }
        result, call_id, model = self.client.complete(job_id, owner, number, 'judge', self.route, data)
        expected = JudgeOutput if target.content_policy is None else TopicJudgeOutput
        require(isinstance(result, expected), 'Invalid judge response family')
        invalid = result.grammaticality == 'invalid' or result.task_fit == 'invalid' or result.key_unique == 'no'
        passed = result.grammaticality == 'valid' and result.task_fit == 'valid' and result.key_unique == 'yes'
        reasons = list(result.reason_codes)
        if target.content_policy is not None:
            invalid = invalid or 'invalid' in (result.topic_fit, result.b1_plausibility, result.everyday_situation_fit)
            passed = passed and all(verdict == 'valid' for verdict in (
                result.topic_fit, result.b1_plausibility, result.everyday_situation_fit))
            if result.topic_fit == 'invalid' and 'topic_mismatch' not in reasons:
                reasons.append('topic_mismatch')
            if result.b1_plausibility == 'invalid' and not {'b1_vocabulary', 'b1_syntax'} & set(reasons):
                reasons.append('b1_level_unsuitable')
            if result.everyday_situation_fit == 'invalid' and 'everyday_situation_mismatch' not in reasons:
                reasons.append('everyday_situation_mismatch')
            if not passed and not invalid and 'insufficient_context' not in reasons:
                reasons.append('insufficient_context')
        return CheckResult(result='pass' if passed else 'fail' if invalid else 'abstain', reason_codes=reasons,
                           evidence=result.model_dump(mode='json'), call_id=call_id, model_identity=model)


class GenerationService:
    def __init__(self, store: Store, corpus, analyzer, languagetool, client: PortableClient,
                 generator_route: Route, judge_route: Route, *, reserved_ids: set[str], clock=None, observer=None,
                 prepare=None, on_publish=None):
        require(generator_route.actual_model != judge_route.actual_model and generator_route.family != judge_route.family,
                'Generator and judge require different frozen actual models and families')
        self.store, self.ledger, self.corpus = store, Ledger(store), corpus
        self.analyzer, self.languagetool, self.client = analyzer, languagetool, client
        self.generator_route, self.judge_route = generator_route, judge_route
        self.judge = IndependentJudge(client, judge_route)
        self.reserved_ids = set(reserved_ids)
        self.clock = clock or (lambda: time.time_ns() // 1_000_000)
        self.observer = observer or (lambda event: None)
        self.prepare, self.on_publish = prepare, on_publish

    def bank(self, target: Target) -> tuple[str, int] | None:
        with self.store.connection() as db:
            rows = db.execute("SELECT i.body FROM items i JOIN active_items a USING(item_id,revision) WHERE a.status='ready' AND i.resource_hash=? AND json_extract(i.body,'$.target_skill')=? ORDER BY CASE json_extract(i.body,'$.source_kind') WHEN 'tatoeba' THEN 0 ELSE 1 END,i.item_id", (target.dictionary_manifest_sha256, target.constraint.skill))
            for row in rows:
                item = TaskBankItem.model_validate_json(row[0])
                key = item.answer_key
                compatible = (key.target_units == [target.unit]
                    and set(key.accepted_answers) == set(target.answers)
                    and set(key.accepted_cell_ids) == {c.cell_id for c in target.cells}
                    and len(key.tested_constraints) == 1
                    and key.tested_constraints[0].model_dump(exclude={'fixed_context_spans'}) == target.constraint.model_dump(exclude={'fixed_context_spans'})
                    and bool(set(item.topics) & set(target.topics)))
                if compatible:
                    if target.content_policy is not None and not any(
                            s.stage == 'contract' and s.result == 'pass'
                            and s.revision == contract_revision(target.content_policy) for s in item.validation):
                        continue
                    return item.item_id, item.revision
        return None

    def _result(self, job_id):
        return self.ledger.job(job_id)

    def run(self, job_id: str, *, owner: str | None = None, lease_ms: int = 900_000) -> dict:
        job = self.ledger.job(job_id)
        if job['status'] != 'queued':
            return job
        owner = owner or str(uuid4())
        if not self.ledger.claim(job_id, owner, self.clock(), lease_ms):
            return self._result(job_id)
        self.observer('job_claimed')
        target = Target.model_validate_json(job['target_json'])
        try:
            hit = self.bank(target)
            self.observer('bank_searched')
            if hit:
                with self.store.connection() as db, transaction(db):
                    self.ledger.require_lease(db, job_id, owner, self.clock())
                    # Recheck availability under lock.
                    require(db.execute("SELECT 1 FROM active_items WHERE item_id=? AND revision=? AND status='ready'", hit).fetchone() is not None, 'Bank hit became unavailable')
                    db.execute("UPDATE generation_jobs SET status='ready',result_item_id=?,result_item_revision=?,reason='bank_hit',lease_owner=NULL,lease_until_ms=NULL WHERE job_id=?", (*hit, job_id))
                return self._result(job_id)
            candidates = self.corpus.search(target, reserved_ids=self.reserved_ids, limit=2)
            self.observer('corpus_searched')
            with self.store.connection() as db, transaction(db):
                self.ledger.require_lease(db, job_id, owner, self.clock())
                db.execute('UPDATE generation_jobs SET retrieval_attempted=1 WHERE job_id=?', (job_id,))
            if candidates:
                require(len(candidates) <= 2, 'Corpus adapter exceeded bounded retrieval')
                require(all(c.source_kind == 'tatoeba' and all(s.dataset == 'tatoeba' and s.record_id not in self.reserved_ids for s in c.sources) for c in candidates), 'Corpus adapter returned reserved or non-corpus provenance')
                with self.store.connection() as db, transaction(db):
                    self.ledger.require_lease(db, job_id, owner, self.clock())
                    db.execute('UPDATE generation_jobs SET corpus_hit=1 WHERE job_id=?', (job_id,))
            if not candidates and target.content_policy is not None:
                source_check = check_source_content('', source_kind='llm',
                    skill=target.constraint.skill, person=target.constraint.expected_morph.person)
                if source_check.result == 'fail':
                    self.ledger.terminal(job_id, owner, self.clock(), 'pending', source_check.reason_codes[0])
                    return self._result(job_id)
            # Commit the entire bounded tree before the first request. The endpoint
            # must be configured for one upstream attempt, so no hidden retry tree exists.
            amount = 2 * 2 * self.judge_route.maximum
            if not candidates:
                amount += 2 * 2 * self.generator_route.maximum
            if not self.ledger.reserve(job_id, owner, self.clock(), amount):
                self.ledger.terminal(job_id, owner, self.clock(), 'pending', 'budget_exhausted')
                return self._result(job_id)
            self.observer('tree_reserved')
            last_reason, final_status = 'candidate_limit', 'pending'
            for index in range(len(candidates) if candidates else 2):
                number = self.ledger.candidate(job_id, owner, self.clock())
                self.observer('candidate_allocated')
                if candidates:
                    candidate = candidates[index]
                else:
                    data = {'request_id': job_id + ':' + str(number), 'lemma': target.unit.lemma,
                            'required_surface': target.required_surface, 'required_construction': target.constraint.construction,
                            'fixed_argument_facts': target.fixed_argument_facts, 'topic': target.topics,
                            'min_tokens': 8, 'max_tokens': 25, 'forbidden_surfaces': [], 'language': 'de'}
                    if target.content_policy is not None:
                        data['content_policy'] = target.content_policy.model_dump(mode='json')
                        if target.content_policy.require_b1:
                            data['max_tokens'] = 20
                    try:
                        output, call_id, model = self.client.complete(job_id, owner, number, 'context', self.generator_route, data)
                    except LLMFailure:
                        last_reason = 'context_unavailable'
                        continue
                    candidate = Candidate(sentence=output.sentence, source_kind='llm', sources=[], cluster_id='llm:' + call_id,
                                          generator_call_id=call_id, generator_model=model)
                self.observer('candidate_received')
                candidate_id = job_id + ':' + str(number)
                try:
                    item, exercise = construct(target, candidate, str(uuid4()), self.clock())
                    if self.prepare is not None:
                        item, exercise = self.prepare(target, item, exercise)
                except ValueError as exc:
                    self.ledger.evidence(job_id, candidate_id + ':contract', {'stage': 'contract', 'result': 'fail',
                        'reason_codes': ['contract_preflight_failed'], 'candidate_sha256': digest(candidate.model_dump(mode='json')),
                        'detail': str(exc)[:240]})
                    last_reason = 'contract_preflight_failed'
                    self.observer('contract_rejected')
                    continue
                self.observer('key_constructed')
                def contract_check():
                    if target.content_policy is None:
                        return CheckResult(result='pass', reason_codes=[], evidence={'target_sha256': target.identity})
                    result = check_content(target.content_policy, candidate.sentence,
                                           nlp=getattr(self.analyzer, 'nlp', None),
                                           key=item.answer_key, target=target, source_kind=candidate.source_kind)
                    result.evidence['target_sha256'] = target.identity
                    return result

                checks = [('contract', contract_revision(target.content_policy), contract_check),
                          ('analyzer', self.analyzer.revision, lambda: self.analyzer(target, item.answer_key)),
                          ('languagetool', self.languagetool.revision, lambda: self.languagetool(target, item.answer_key)),
                          ('judge', self.judge.revision_for(target), lambda: self.judge(target, item.answer_key, job_id, owner, number))]
                stages = []
                judge_identity = None
                for name, revision, action in checks:
                    started = self.clock()
                    self.observer(name + '_started')
                    try:
                        result = action()
                        result = CheckResult.model_validate_json(encoded(result))
                    except Exception as exc:
                        result = CheckResult(result='error', reason_codes=['technical_' + type(exc).__name__])
                    evidence = {'stage': name, 'revision': revision, 'candidate_sha256': digest(candidate.model_dump(mode='json')),
                                'result': result.model_dump(mode='json')}
                    self.ledger.evidence(job_id, candidate_id + ':' + name, evidence)
                    stages.append(ValidationStage(item_revision=item.revision, contract_sha256=item.answer_key.contract_sha256,
                        resource_manifest_sha256=target.dictionary_manifest_sha256,
                        exercise_template_sha256=item.exercise_template_sha256, stage=name, revision=revision,
                        result=result.result, reason_codes=result.reason_codes, elapsed_ms=max(0, self.clock() - started),
                        llm_call_id=result.call_id, evidence_artifact_sha256=digest(evidence)))
                    self.observer(name + '_saved')
                    if name == 'judge':
                        judge_identity = result.model_identity
                    if result.result != 'pass':
                        last_reason = result.reason_codes[0] if result.reason_codes else name + '_' + result.result
                        final_status = 'quarantined' if last_reason == 'dictionary_analyzer_contradiction' else 'pending'
                        break
                if len(stages) == 4 and all(s.result == 'pass' for s in stages):
                    require(target.identity == job['target_hash'], 'Frozen target changed during validation')
                    require(judge_identity == self.judge_route.actual_model, 'Missing independently verified judge identity')
                    ready = TaskBankItem.model_validate({**item.model_dump(), 'status': 'ready', 'validation': stages,
                        'judge_model_identity': judge_identity, 'updated_at_ms': self.clock()})
                    validate_pair(exercise, ready)
                    self.observer('ready_validated')
                    # No item insert/activation/job completion can survive alone.
                    with self.store.connection() as db, transaction(db):
                        self.ledger.require_lease(db, job_id, owner, self.clock())
                        self.observer('publish_started')
                        db.execute('INSERT INTO items VALUES(?,?,?,?,?,?)', (ready.item_id, ready.revision,
                            target.dictionary_manifest_sha256, ready.answer_key.contract_sha256, encoded(ready), encoded(exercise)))
                        self.observer('item_inserted')
                        if self.on_publish is not None:
                            self.on_publish(db, ready, exercise)
                        db.execute("INSERT INTO active_items VALUES(?,?,'ready')", (ready.item_id, ready.revision))
                        self.observer('item_activated')
                        db.execute("UPDATE generation_jobs SET status='ready',result_item_id=?,result_item_revision=?,lease_owner=NULL,lease_until_ms=NULL WHERE job_id=?", (ready.item_id, ready.revision, job_id))
                        db.execute('UPDATE generation_reservations SET unspent=0 WHERE job_id=?', (job_id,))
                        self.observer('publish_committing')
                    return self._result(job_id)
                # Persist failed candidates as immutable non-serving items too.
                archived = TaskBankItem.model_validate({**item.model_dump(), 'status': final_status,
                    'validation': stages, 'judge_model_identity': judge_identity,
                    'quarantine_reason': last_reason if final_status == 'quarantined' else None})
                self.store.put_item(archived, exercise)
                self.observer('candidate_archived')
            self.ledger.terminal(job_id, owner, self.clock(), final_status, last_reason)
        except Exception:
            # Exceptions are not linguistic rejections. Preserve a safe operational status.
            self.ledger.terminal(job_id, owner, self.clock(), 'pending', 'job_error')
            raise
        return self._result(job_id)
