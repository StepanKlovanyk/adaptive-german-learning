"""Resource and read-only shadow boundaries for the generation machinery."""
import gzip
import json
import io
import urllib.error

import pytest

from test_cascade import setup, target, SENTENCE, RecordedTransport, JUDGMENT, response
from delearn.domain.contracts import Span, require
from delearn.generation.models import Target, Candidate, CheckResult, construct
from delearn.generation.lexicon import LocalParadigms
from delearn.generation.shadow import shadow_checks
from delearn.generation.checks import SpacyAnalyzer, LanguageToolCheck, RulePolicy
from delearn.generation.__main__ import verify
from delearn.generation.llm import HTTPTransport, NoRedirect
from delearn.linguistics.paradigms import _extract
from delearn.repro import sha256, digest


def test_portable_http_transport_uses_one_endpoint_and_records_status(monkeypatch):
    requests = []
    class BufferedResponse(io.BytesIO):
        status = 200
        headers = {'x-request-id': 'authored-request'}
    class Opener:
        def open(self, request, timeout):
            requests.append(request)
            return BufferedResponse(json.dumps(response('gen-model', {'sentence': SENTENCE})).encode())
    def opener(handler):
        assert isinstance(handler, NoRedirect)
        return Opener()
    monkeypatch.setattr('urllib.request.build_opener', opener)
    result = HTTPTransport('http://127.0.0.1:8765/v1', 'authored-local-key')({'model': 'generator', 'messages': []})
    assert len(requests) == 1 and requests[0].full_url == 'http://127.0.0.1:8765/v1/chat/completions'
    assert result.http_status == 200 and result.provider_request_id == 'authored-request'
    assert result['model'] == 'gen-model'


def test_http_error_status_is_saved_without_sensitive_error_text(tmp_path):
    def limited(payload):
        raise urllib.error.HTTPError('http://localhost/v1/chat/completions', 429, 'private error text', {}, None)
    service, ledger, _ = setup(tmp_path, transport=limited)
    assert service.run('job')['status'] == 'pending'
    records = ledger.report('cohort')['records']
    assert len(records) == 2 and all(r['http_status'] == 429 for r in records)
    assert 'private error text' not in json.dumps(records)


def test_dictionary_projection_roundtrip_and_changed_database_rejected(tmp_path):
    source = tmp_path / 'authored.jsonl.gz'
    with gzip.open(source, 'wt', encoding='utf-8') as stream:
        stream.write(json.dumps({'word': 'gehen', 'lang_code': 'de', 'pos': 'verb', 'forms': [
            {'form': 'geht', 'tags': ['present', 'indicative', 'third-person', 'singular']} ]}) + '\n')
    db = tmp_path / 'lexicon.sqlite'
    _extract(source, db, {'upstream_release': 'authored', 'sha256s': [sha256(source)], 'license_id': 'CC0-1.0',
                          'provenance': {'metadata': {'entry_url_template': 'https://example.org/{word}'}}})
    adapter = LocalParadigms(db, database_sha256=sha256(db), manifest_sha256=digest('authored-dictionary'))
    cells = adapter.cells('de:VERB:gehen', 'geht')
    assert len(cells) == 1 and cells[0].coverage == 'partial' and cells[0].morph.verb_form == 'Fin'
    data = target().model_dump()
    data['cells'] = [c.model_dump() for c in cells]
    data['constraint']['expected_cells'] = [c.cell_id for c in cells]
    data['constraint']['evidence_sources'] = [s.model_dump() for s in cells[0].sources]
    selected = Target.model_validate(data)
    adapter.verify_target(selected)
    assert adapter.cells('de:VERB:gehen', 'invented') == []
    with pytest.raises(ValueError, match='hash'):
        LocalParadigms(db, database_sha256='0' * 64, manifest_sha256=digest('authored-dictionary'))


def test_fixed_argument_facts_cannot_carry_previous_verdicts():
    data = target().model_dump()
    data['fixed_argument_facts'] = {'previous_verdict': 'pass', 'generator_model': 'same'}
    with pytest.raises(ValueError, match='verdicts'):
        Target.model_validate(data)


def test_joint_variants_cannot_differ_on_assessed_features():
    data = target().model_dump()
    other = {**data['cells'][0], 'cell_id': 'different', 'surface': 'gehen',
             'morph': {**data['cells'][0]['morph'], 'number': 'Plur'}}
    data['cells'].append(other)
    data['constraint']['expected_cells'].append('different')
    with pytest.raises(ValueError, match='assessed'):
        Target.model_validate(data)


def test_readonly_shadow_sends_actual_corruption_to_all_stages(tmp_path):
    service, ledger, transport = setup(tmp_path)
    # A separately funded evaluation job/candidate, not a normal bank admission.
    ledger.claim('job', 'worker', 1000, 1000)
    ledger.reserve('job', 'worker', 1000, 2 * service.judge_route.maximum)
    number = ledger.candidate('job', 'worker', 1000)
    original, _ = construct(target(), Candidate(sentence=SENTENCE, source_kind='llm', sources=[], cluster_id='authored'), 'original', 1000)
    actual = SENTENCE.replace('geht', 'gehen')
    seen = []
    def lt(fields):
        seen.append(fields['text'])
        return {'language': {'code': 'de-DE'}, 'software': {'version': '6.6'}, 'matches': []}
    language = LanguageToolCheck(RulePolicy(frozenset(), frozenset({'GRAMMAR'}), frozenset(), frozenset()), transport=lt)
    results = shadow_checks(target(), original.answer_key, actual, Span(start=3, end=8), SpacyAnalyzer(), language,
                            service.judge, job_id='job', owner='worker', candidate_number=number)
    assert results['analyzer'].result == 'abstain'
    assert results['languagetool'].result == 'pass' and results['judge'].result == 'pass'
    assert seen == [actual]
    data = json.loads(transport.requests[0]['messages'][0]['content'].split('INPUT_JSON:\n')[1])
    assert data['candidate_sentence'] == actual and data['accepted_answers'] == ['geht']
    assert data['gap_span'] == {'start': 3, 'end': 8}
    assert original.answer_key.canonical_sentence == SENTENCE
    with service.store.connection() as db:
        assert db.execute('SELECT COUNT(*) FROM items').fetchone()[0] == 0


def test_offline_verifier_checks_real_saved_stage_and_call_evidence(tmp_path):
    service, _, _ = setup(tmp_path)
    service.run('job')
    report = verify(service.store, 'cohort')
    assert report['integrity'] == 'passed'
    assert report['conditional_stage_arrivals']['judge']['pass'] == 1
    assert report['token_totals']['output_reasoning']['known_sum'] == 10
    assert report['corpus_queries'] == 1 and report['corpus_hit_rate'] == 0


def test_coverage_counts_distinct_contexts_not_duplicate_ready_items(tmp_path):
    service, ledger, _ = setup(tmp_path)
    service.run('job')
    ledger.enqueue('another-topic', 'cohort', target().model_copy(update={'target_id': 'another', 'topics': ['housing']}))
    assert service.run('another-topic')['status'] == 'ready'
    report = ledger.report('cohort')
    assert report['unique_ready_revisions'] == 2
    assert report['ready_revisions_by_skill']['praesens_form'] == 2
    assert report['coverage']['praesens_form'] == 1


def test_non_schema_partial_completion_is_not_repaired(tmp_path):
    calls = []
    def partial(payload):
        calls.append(payload)
        body = response('gen-model', {'sentence': SENTENCE})
        body['choices'][0]['finish_reason'] = 'length'
        return body
    service, ledger, _ = setup(tmp_path, transport=partial)
    assert service.run('job')['status'] == 'pending'
    report = ledger.report('cohort')
    assert len(calls) == 2 and report['schema_repairs'] == 0
    assert all(r['outcome'] == 'error' for r in report['records'])
