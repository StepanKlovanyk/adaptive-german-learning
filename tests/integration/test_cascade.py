"""Handcrafted transport fixtures test orchestration, not linguistic accuracy."""
import json
from decimal import Decimal

import pytest

from delearn.domain.contracts import Constraint, FormCell, Morph, SourceRef, UnitRef
from delearn.generation.models import Target, Candidate, CheckResult, construct
from delearn.generation.ledger import Ledger, Tariff
from delearn.generation.llm import PortableClient, Route, ReplayCache
from delearn.generation.service import GenerationService
from delearn.generation.checks import LanguageToolCheck, RulePolicy, SpacyAnalyzer
from delearn.storage.database import migrate
from delearn.storage.repository import Store
from delearn.repro import digest

SENTENCE = 'Er geht heute mit seiner Schwester in die Stadt.'
JUDGMENT = {'grammaticality': 'valid', 'task_fit': 'valid', 'key_unique': 'yes', 'reason_codes': [], 'note': ''}


def target():
    source = SourceRef(dataset='authored', release='1', record_id='present', artifact_sha256=digest('authored'),
        license_id='CC0-1.0', attribution='Authored test fixture', uri='https://example.org/authored')
    morph = Morph(pos='VERB', number='Sing', person=3, tense='Pres', mood='Ind', verb_form='Fin')
    unit = UnitRef(unit_id='de:VERB:gehen|present.third.sg.v1', lemma_id='de:VERB:gehen', lemma='gehen', form_id='present.third.sg.v1', form=morph)
    cell = FormCell(cell_id='goes', lemma_id=unit.lemma_id, surface='geht', morph=morph, sources=[source], coverage='partial')
    constraint = Constraint(constraint_id='present', skill='praesens_form', kind='paradigm_cell',
        target_lemma_id=unit.lemma_id, lookup_lemma_ids=[unit.lemma_id], assessed_feature_names=['person', 'number', 'tense', 'verb_form'],
        expected_cells=[cell.cell_id], expected_morph=morph, fixed_context_spans=[], construction='present', evidence_sources=[source])
    return Target(target_id='go-present', unit=unit, constraint=constraint, cells=[cell], required_surface='geht',
                  dictionary_manifest_sha256=digest('authored-dictionary'), topics=['travel'])


def route(alias, family):
    return Route(alias=alias, actual_model=family + '-model', family=family, max_input_tokens=8000,
        tariff=Tariff(snapshot_id='authored-tariff', rates={'input_uncached': '1', 'input_cache_read': '.2', 'output_total': '2'}))


def response(model, content, usage=True):
    return {'id': 'authored-response', 'model': model, 'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(content) if not isinstance(content, str) else content}}],
            'usage': {'prompt_tokens': 100, 'completion_tokens': 20, 'prompt_tokens_details': {'cached_tokens': 0}, 'completion_tokens_details': {'reasoning_tokens': 5}} if usage else None}


class RecordedTransport:
    def __init__(self):
        self.requests = []

    def __call__(self, payload):
        self.requests.append(payload)
        generating = payload['model'] == 'generator'
        return response('gen-model' if generating else 'jud-model', {'sentence': SENTENCE} if generating else JUDGMENT)


class RecordedCheck:
    revision = 'authored-check-v1'

    def __init__(self, result='pass', reason=None):
        self.result, self.reason, self.calls = result, reason, []

    def __call__(self, target, key):
        self.calls.append(key.canonical_sentence)
        return CheckResult(result=self.result, reason_codes=[self.reason] if self.reason else [], evidence={'kind': 'handcrafted transport fixture'})


class CorpusFixture:
    def __init__(self, hit=False):
        self.calls = 0
        self.hit = hit

    def search(self, target, *, reserved_ids, limit):
        self.calls += 1
        if not self.hit:
            return []
        source = SourceRef(dataset='tatoeba', release='authored-fixture', record_id='100', artifact_sha256=digest('authored'),
            license_id='CC0-1.0', attribution='Authored fixture, not a corpus extract', uri='https://example.org/authored')
        return [Candidate(sentence=SENTENCE, source_kind='tatoeba', sources=[source], cluster_id='authored:100')]


def setup(tmp_path, *, hit=False, analyzer=None, transport=None, observer=None, cap='1'):
    path = tmp_path / 'app.sqlite'
    migrate(path)
    store = Store(path)
    ledger = Ledger(store)
    ledger.configure(cap)
    ledger.enqueue('job', 'cohort', target())
    transport = transport or RecordedTransport()
    client = PortableClient(ledger, transport, mode='live', clock=lambda: 1000)
    service = GenerationService(store, CorpusFixture(hit), analyzer or RecordedCheck(), RecordedCheck(), client,
        route('generator', 'gen'), route('judge', 'jud'), reserved_ids=set(), clock=lambda: 1000, observer=observer)
    return service, ledger, transport


def test_dictionary_key_fixed_generation_then_full_cascade_and_bank_hit(tmp_path):
    service, ledger, transport = setup(tmp_path)
    result = service.run('job')
    assert result['status'] == 'ready'
    item = service.store.get_item(result['result_item_id'], 1)
    assert item.answer_key.canonical_answer == 'geht'
    assert [s.stage for s in item.validation] == ['contract', 'analyzer', 'languagetool', 'judge']
    assert item.judge_model_identity == 'jud-model'
    assert len(transport.requests) == 2
    assert [r['model'] for r in transport.requests] == ['generator', 'judge']
    judge_input = json.loads(transport.requests[-1]['messages'][0]['content'].split('INPUT_JSON:\n')[1])
    assert set(judge_input) == {'candidate_sentence', 'gap_span', 'accepted_answers', 'required_construction', 'fixed_argument_facts', 'target_lemma', 'expected_morph', 'fixed_context_morph', 'instruction_code'}
    assert 'gen-model' not in json.dumps(judge_input)
    ledger.enqueue('again', 'cohort', target())
    assert service.run('again')['result_item_id'] == result['result_item_id']
    assert len(transport.requests) == 2 and service.corpus.calls == 1
    report = ledger.report('cohort')
    assert report['calls'] == 2 and report['unique_ready_revisions'] == 1
    assert Decimal(report['known_metered_usd']) == Decimal('.00028')


def test_corpus_hit_still_has_all_linguistic_checks_and_no_generation(tmp_path):
    service, ledger, transport = setup(tmp_path, hit=True)
    assert service.run('job')['status'] == 'ready'
    assert len(transport.requests) == 1 and transport.requests[0]['model'] == 'judge'
    assert ledger.report('cohort')['corpus_hits'] == 1
    assert len(service.analyzer.calls) == 1 and len(service.languagetool.calls) == 1


@pytest.mark.parametrize('verdict', ['fail', 'abstain', 'error'])
def test_nonpass_short_circuits_without_judge_or_ready_item(tmp_path, verdict):
    service, ledger, transport = setup(tmp_path, analyzer=RecordedCheck(verdict))
    assert service.run('job')['status'] == 'pending'
    assert len(transport.requests) == 2  # two context candidates, neither reaches judge
    assert service.languagetool.calls == []
    assert ledger.job('job')['candidates_used'] == 2
    assert ledger.report('cohort')['cost_per_ready_usd'] is None
    assert service.run('job')['status'] == 'pending' and len(transport.requests) == 2


def test_dictionary_analyzer_contradiction_is_quarantined(tmp_path):
    service, _, _ = setup(tmp_path, analyzer=RecordedCheck('abstain', 'dictionary_analyzer_contradiction'))
    assert service.run('job')['status'] == 'quarantined'


def test_corpus_rejection_is_not_a_retrieval_miss(tmp_path):
    service, _, transport = setup(tmp_path, hit=True, analyzer=RecordedCheck('abstain'))
    assert service.run('job')['status'] == 'pending'
    assert transport.requests == []


def test_budget_failure_has_no_dispatch(tmp_path):
    service, ledger, transport = setup(tmp_path, cap='0')
    assert service.run('job')['reason'] == 'budget_exhausted'
    assert ledger.report('cohort')['calls'] == 0 and transport.requests == []


def test_model_cannot_set_key_or_labels_schema_repair_is_bounded(tmp_path):
    requests = []
    def malicious(payload):
        requests.append(payload)
        return response('gen-model', {'sentence': SENTENCE, 'answer_key': 'anything', 'labels': ['correct']})
    service, ledger, _ = setup(tmp_path, transport=malicious)
    assert service.run('job')['status'] == 'pending'
    assert len(requests) == 4  # two candidates, one initial plus one repair each
    assert all(r['outcome'] == 'invalid_json' for r in ledger.report('cohort')['records'])


def test_missing_usage_is_unresolved_not_zero_and_never_refunded(tmp_path):
    def missing(payload):
        return response('gen-model' if payload['model'] == 'generator' else 'jud-model',
                        {'sentence': SENTENCE} if payload['model'] == 'generator' else JUDGMENT, usage=False)
    service, ledger, _ = setup(tmp_path, transport=missing)
    assert service.run('job')['status'] == 'ready'
    report = ledger.report('cohort')
    assert report['unresolved_calls'] == 2 and report['cost_per_ready_usd'] is None
    assert all(r['accrued_usd'] is None for r in report['records'])
    assert report['budget_micro_usd']['liabilities'] > 0


@pytest.mark.parametrize('model', ['gen-model', 'other-judge'])
def test_judge_actual_identity_drift_never_admits(tmp_path, model):
    def drift(payload):
        return response('gen-model' if payload['model'] == 'generator' else model,
                        {'sentence': SENTENCE} if payload['model'] == 'generator' else JUDGMENT)
    service, _, _ = setup(tmp_path, transport=drift)
    assert service.run('job')['status'] == 'pending'


def test_family_independence_rejected_before_any_call(tmp_path):
    service, _, transport = setup(tmp_path)
    with pytest.raises(ValueError, match='families'):
        GenerationService(service.store, service.corpus, service.analyzer, service.languagetool, service.client,
                          route('generator','same'), route('judge','same'), reserved_ids=set())
    assert transport.requests == []


@pytest.mark.parametrize('surface', ['gehen', 'GEHT', 'gehn'])
def test_changed_required_surface_does_not_become_a_new_key(surface):
    candidate = Candidate(sentence=SENTENCE.replace('geht', surface), source_kind='llm', sources=[], cluster_id='authored')
    with pytest.raises(ValueError, match='exactly once'):
        construct(target(), candidate, 'candidate', 1000)


def test_real_pinned_analyzer_on_authored_present_sentence():
    candidate = Candidate(sentence=SENTENCE, source_kind='llm', sources=[], cluster_id='authored')
    item, _ = construct(target(), candidate, 'candidate', 1000)
    result = SpacyAnalyzer()(target(), item.answer_key)
    assert result.result == 'pass', result


def test_languagetool_explicit_language_policy_version_and_style_logging():
    seen = []
    def lt(fields):
        seen.append(fields)
        return {'language': {'code': 'de-DE'}, 'software': {'version': '6.6'}, 'matches': [
            {'rule': {'id': 'STYLE', 'category': {'id': 'STYLE'}}, 'offset': 0, 'length': 2}]}
    policy = RulePolicy(frozenset(), frozenset({'GRAMMAR', 'TYPOS'}), frozenset(), frozenset({'STYLE'}))
    adapter = LanguageToolCheck(policy, transport=lt)
    item, _ = construct(target(), Candidate(sentence=SENTENCE, source_kind='llm', sources=[], cluster_id='authored'), 'candidate', 1000)
    result = adapter(target(), item.answer_key)
    assert result.result == 'pass' and len(result.evidence['matches']) == 1
    assert seen[0]['language'] == 'de-DE' and seen[0]['text'] == SENTENCE


def test_languagetool_blocking_and_unclassified_rules():
    item, _ = construct(target(), Candidate(sentence=SENTENCE, source_kind='llm', sources=[], cluster_id='authored'), 'candidate', 1000)
    for category, expected in [('GRAMMAR','fail'), ('NEW_CATEGORY','abstain')]:
        check = LanguageToolCheck(RulePolicy(frozenset(), frozenset({'GRAMMAR'}), frozenset(), frozenset()),
            transport=lambda fields: {'language': {'code': 'de-DE'}, 'software': {'version': '6.6'}, 'matches': [
                {'rule': {'id': 'RULE', 'category': {'id': category}}, 'offset': 0, 'length': 2}]})
        assert check(target(), item.answer_key).result == expected
