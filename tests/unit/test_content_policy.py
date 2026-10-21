"""Content gates supplement the frozen linguistic and answer-key cascade."""
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from delearn.generation.content import ContentPolicy, check_content, contract_revision
from delearn.generation.llm import (CONTEXT_TASK, ENVELOPE, JUDGE_TASK, ContextOutput,
    JudgeOutput, TopicJudgeOutput, render)
from delearn.generation.models import Target
from delearn.generation.service import IndependentJudge
from delearn.repro import canonical, digest
from tests.integration.test_cascade import (JUDGMENT, SENTENCE, response, route,
    setup, target)
from tests.test_app_curriculum import source_dictionary


def policy(**changes):
    return ContentPolicy(**{'expected_topic': 'travel',
        'field_description': 'Practical travel and transport situations.',
        'keyword_anchors': ['Stadt', 'Bahnhof'], **changes})


def with_policy(base=None, content=None):
    base = base or target()
    return Target.model_validate({**base.model_dump(), 'content_policy': content or policy()})


def noun_role_fixture(sentence):
    """Explicit noun-to-predicate fixture, not a language-analysis substitute."""
    predicate = SimpleNamespace(pos_='VERB', lemma_='gehen')
    return [SimpleNamespace(text=match.group(), lemma_={'Ärzte': 'Arzt'}.get(match.group(), match.group()),
        pos_='NOUN', ancestors=[predicate], dep_='obl', idx=match.start(), i=i,
        morph={'Mood': [], 'Tense': [], 'VerbForm': []})
        for i, match in enumerate(re.finditer(r'[^\W\d_]+', sentence))]


def test_absent_policy_preserves_target_identity_and_old_prompt_bytes():
    original = target()
    body = original.model_dump(mode='json')
    assert 'content_policy' not in body
    assert original.identity == digest(body)
    assert 'content_policy' not in json.loads(original.model_dump_json())
    assert contract_revision(None) == 'contract-preflight-v1'
    for component, schema, task in [('context', ContextOutput, CONTEXT_TASK),
                                    ('judge', JudgeOutput, JUDGE_TASK)]:
        expected = ENVELOPE.format(task=task, schema=canonical(schema.model_json_schema()).decode(),
                                   input=canonical({'sentence': SENTENCE}).decode())
        assert render(component, {'sentence': SENTENCE}) == (expected, schema)
    assert set(JudgeOutput.model_fields) == {'grammaticality', 'task_fit', 'key_unique', 'reason_codes', 'note'}
    assert with_policy().identity != original.identity
    assert with_policy(content=policy(require_b1=False)).identity != with_policy().identity


@pytest.mark.parametrize('sentence', [
    'Dieses Problem wird wahrscheinlich auf der nächsten Besprechung behandelt.',
    'Tom kommt nicht darüber hinweg, wie Maria ihn behandelt hat.',
])
def test_ambiguous_treatment_does_not_supply_a_health_anchor(sentence):
    health = policy(expected_topic='health', field_description='Medical treatment and appointments.',
                    keyword_anchors=['Arzt', 'Krankenhaus', 'Medikament', 'Praxis'])
    result = check_content(health, sentence)
    assert result.result == 'fail'
    assert result.reason_codes == ['topic_keyword_missing']
    assert result.evidence['matched_keywords'] == []


def test_keyword_boundaries_and_existing_analyzer_lemmas():
    assert check_content(policy(), SENTENCE, nlp=noun_role_fixture).result == 'pass'
    assert check_content(policy(keyword_anchors=['Arzt']), 'Die Arztpraxis bleibt offen.').result == 'fail'
    seen = []
    def nlp(sentence):
        seen.append(sentence)
        return noun_role_fixture(sentence)
    result = check_content(policy(keyword_anchors=[], lemma_anchors=['Arzt']),
                           'Die Ärzte helfen.', nlp=nlp)
    assert result.result == 'pass' and result.evidence['matched_lemmas'] == ['Arzt']
    assert seen == ['Die Ärzte helfen.']
    with pytest.raises(ValueError, match='existing analyzer'):
        check_content(policy(keyword_anchors=[], lemma_anchors=['Arzt']), 'Die Ärzte helfen.')


def test_policy_rejects_missing_anchors_and_mismatched_topic():
    with pytest.raises(ValueError, match='Explicit field anchors'):
        policy(keyword_anchors=[])
    with pytest.raises(ValueError, match='target topic'):
        with_policy(content=policy(expected_topic='health'))


def test_config_serialization_and_compiler_policy_propagation(source_dictionary):
    from delearn.app_setup.bank_config import BankBuildConfig
    from delearn.app_setup.bank_curriculum import compile_curriculum
    raw = json.loads((Path(__file__).parents[2] / 'configs/app-bank.example.json').read_text())
    assert 'content_policy' not in BankBuildConfig.model_validate(raw).model_dump(mode='json')
    gated = BankBuildConfig.model_validate({**raw, 'topics': ['travel'],
        'content_policy': policy().model_dump(mode='json')})
    assert gated.content_policy == policy()
    cfg, paths = source_dictionary
    cfg.topics, cfg.content_policy = gated.topics, gated.content_policy
    targets, _, report = compile_curriculum(cfg, paths)
    assert targets and not report['excluded']
    assert all(t.content_policy == policy() for t in targets)


def test_opt_in_prompt_has_required_independent_topic_and_level_fields():
    data = {'content_policy': policy().model_dump(mode='json')}
    context, context_schema = render('context', data)
    judgment, judge_schema = render('judge', data)
    assert context_schema is ContextOutput and judge_schema is TopicJudgeOutput
    assert 'merely mentioning an anchor' in context
    assert 'actual meaning' in judgment
    assert {'topic_fit', 'b1_plausibility', 'everyday_situation_fit'} <= set(judge_schema.model_json_schema()['required'])
    assert 'instruction_context' in judgment
    assert 'alternative tense or different' in judgment
    assert 'generation_setting' in context and '8 to 20' in context
    assert 'supplied lemma, not another lexical host' in context
    assert 'nominative subject or predicate' in context
    assert 'correctly inflected noun lemma' in context
    assert 'past participle of the supplied lemma' in context
    with pytest.raises(ValueError):
        judge_schema.model_validate(JUDGMENT)


@pytest.mark.parametrize(('extra', 'expected', 'reason'), [
    ({'topic_fit': 'valid', 'b1_plausibility': 'valid'}, 'pass', None),
    ({'topic_fit': 'invalid', 'b1_plausibility': 'valid'}, 'fail', 'topic_mismatch'),
    ({'topic_fit': 'unknown', 'b1_plausibility': 'valid'}, 'abstain', 'insufficient_context'),
    ({'topic_fit': 'valid', 'b1_plausibility': 'unknown'}, 'abstain', 'insufficient_context'),
    ({'topic_fit': 'valid', 'b1_plausibility': 'invalid', 'reason_codes': ['b1_vocabulary']}, 'fail', 'b1_vocabulary'),
    ({'topic_fit': 'valid', 'b1_plausibility': 'invalid', 'reason_codes': ['b1_syntax']}, 'fail', 'b1_syntax'),
    ({'topic_fit': 'valid', 'b1_plausibility': 'valid', 'everyday_situation_fit': 'invalid'}, 'fail', 'everyday_situation_mismatch'),
    ({'topic_fit': 'valid', 'b1_plausibility': 'valid', 'everyday_situation_fit': 'unknown'}, 'abstain', 'insufficient_context'),
])
def test_independent_judge_content_verdicts_are_required(extra, expected, reason):
    seen = []
    class Client:
        def complete(self, *args):
            seen.append(args[-1])
            return TopicJudgeOutput.model_validate({**JUDGMENT, 'everyday_situation_fit': 'valid', **extra}), 'call', 'jud-model'
    from delearn.generation.models import Candidate, construct
    gated = with_policy()
    item, _ = construct(gated, Candidate(sentence=SENTENCE, source_kind='llm', sources=[], cluster_id='fixture'), 'item', 1000)
    judge = IndependentJudge(Client(), route('judge', 'jud'))
    result = judge(gated, item.answer_key, 'job', 'owner', 1)
    assert result.result == expected
    assert reason is None or reason in result.reason_codes
    assert result.evidence['topic_fit'] == extra['topic_fit']
    assert result.evidence['b1_plausibility'] == extra['b1_plausibility']
    assert seen[0]['content_policy'] == policy().model_dump(mode='json')
    assert seen[0]['instruction_context']['target_lemma_hint'] == gated.unit.lemma
    assert seen[0]['instruction_context']['required_answer_features'] == gated.constraint.expected_morph.model_dump(exclude_none=True)


def gated_setup(tmp_path, *, content=None, extra=None):
    requests = []
    def transport(payload):
        requests.append(payload)
        generating = payload['model'] == 'generator'
        return response('gen-model' if generating else 'jud-model',
            {'sentence': SENTENCE} if generating else {**JUDGMENT,
                'topic_fit': 'valid', 'b1_plausibility': 'valid', 'everyday_situation_fit': 'valid', **(extra or {})})
    service, ledger, _ = setup(tmp_path, transport=transport)
    service.analyzer.nlp = noun_role_fixture
    ledger.enqueue('gated', 'cohort', with_policy(content=content))
    return service, ledger, requests


def test_gated_admission_keeps_all_four_stages_and_records_content(tmp_path):
    service, ledger, requests = gated_setup(tmp_path)
    result = service.run('gated')
    assert result['status'] == 'ready'
    item = service.store.get_item(result['result_item_id'], 1)
    assert [s.stage for s in item.validation] == ['contract', 'analyzer', 'languagetool', 'judge']
    assert item.validation[0].revision == contract_revision(policy())
    assert item.validation[-1].revision == 'independent-judge-content-v2'
    assert len(service.analyzer.calls) == len(service.languagetool.calls) == 1
    assert item.answer_key.canonical_answer == 'geht'
    assert all('content_policy' in json.loads(r['messages'][0]['content'].split('INPUT_JSON:\n')[1]) for r in requests)
    assert {r['prompt_version'] for r in ledger.report('cohort')['records']} == {'context-content-v3', 'judge-content-v2'}


def test_anchor_failure_runs_key_preflight_but_stops_before_linguistic_calls(tmp_path):
    service, ledger, requests = gated_setup(tmp_path, content=policy(keyword_anchors=['Bahnhof']))
    prepared = []
    def prepare(target, item, exercise):
        prepared.append(item.answer_key.canonical_answer)
        return item, exercise
    service.prepare = prepare
    result = service.run('gated')
    assert result['status'] == 'pending' and result['reason'] == 'topic_keyword_missing'
    assert prepared == ['geht', 'geht']
    assert service.analyzer.calls == service.languagetool.calls == []
    assert len(requests) == 2 and all(r['model'] == 'generator' for r in requests)
    with service.store.connection() as db:
        evidence = [json.loads(row[0]) for row in db.execute('SELECT body FROM generation_evidence')]
    assert evidence and all(e['result']['evidence']['matched_keywords'] == [] for e in evidence)


@pytest.mark.parametrize('extra', [{'topic_fit': 'invalid'}, {'b1_plausibility': 'unknown'},
                                 {'everyday_situation_fit': 'unknown'}, {'everyday_situation_fit': 'invalid'}])
def test_content_judge_nonpass_cannot_publish(tmp_path, extra):
    service, _, _ = gated_setup(tmp_path, extra=extra)
    assert service.run('gated')['status'] == 'pending'
    assert len(service.analyzer.calls) == len(service.languagetool.calls) == 2
    with service.store.connection() as db:
        assert db.execute("SELECT COUNT(*) FROM active_items WHERE status='ready'").fetchone()[0] == 0


def test_gated_lookup_cannot_reuse_ungated_or_other_policy_item(tmp_path):
    service, ledger, _ = setup(tmp_path)
    assert service.run('job')['status'] == 'ready'
    assert service.bank(with_policy()) is None
    service, ledger, _ = gated_setup(tmp_path / 'other')
    assert service.run('gated')['status'] == 'ready'
    assert service.bank(with_policy()) is not None
    assert service.bank(with_policy(content=policy(field_description='A different requested field scope.'))) is None


def test_unavailable_topical_role_never_passes():
    result = check_content(policy(), SENTENCE)
    assert result.result == 'abstain' and result.reason_codes == ['topic_role_unknown']


@pytest.mark.parametrize(('change', 'reason'), [
    ('quoted', 'topic_role_missing'), ('verb', 'topic_role_missing'),
    ('metalinguistic', 'topic_role_missing'), ('disconnected', 'topic_role_missing'),
])
def test_incidental_keyword_is_not_a_topical_noun_role(change, reason):
    sentence = 'Er schreibt das Wort Stadt heute auf das Formular.'
    tokens = noun_role_fixture(sentence)
    anchor = next(token for token in tokens if token.text == 'Stadt')
    if change == 'quoted':
        sentence = sentence.replace('Stadt', '"Stadt"')
        tokens = noun_role_fixture(sentence)
    elif change == 'verb':
        anchor.pos_ = 'VERB'
    elif change == 'metalinguistic':
        anchor.ancestors.insert(0, SimpleNamespace(pos_='NOUN', lemma_='Wort'))
    else:
        anchor.ancestors = []
    result = check_content(policy(), sentence, nlp=lambda _: tokens)
    assert reason in result.reason_codes


@pytest.mark.parametrize(('sentence', 'reason'), [
    ('Die Polizei hat den Dieb heute am Bahnhof festgenommen.', 'harmful_content'),
    ('Am Bahnhof wurde gestern ein Mann mit einer Pistole erschossen.', 'harmful_content'),
    ('Der Arzt erklärt, er habest den Termin schon eingetragen.', 'konjunktiv_i'),
    ('Am Bahnhof steht sie und sagt, ihr seiet schon angemeldet.', 'konjunktiv_i'),
    ('Wir fahren zum Bahnhof. Dort kaufen wir heute die Fahrkarten.', 'multiple_sentences'),
    ('Wer in der Stadt Hilfe braucht, der muss zuerst sich selbst helfen.', 'literary_or_aphoristic'),
    ('Es war einmal ein König, der in dieser Stadt wohnte.', 'literary_or_aphoristic'),
    ('Er geht heute zuhause nach dem Termin in der Stadt arbeiten.', 'nonstandard_orthography'),
    ('Er arbeitet zu hause und fährt selten in die Stadt.', 'nonstandard_orthography'),
    ('Er geht heute über die Strasse zum Bahnhof in der Stadt.', 'nonstandard_orthography'),
    ('Die Stadt bearbeitet die Grundsatzgenehmigungsverfahrenszuständigkeit heute im Büro.', 'b1_word_too_long'),
])
def test_deterministic_content_rejections(sentence, reason):
    result = check_content(policy(keyword_anchors=['Stadt', 'Bahnhof', 'Arzt']), sentence, nlp=noun_role_fixture)
    assert result.result == 'fail' and reason in result.reason_codes
    assert result.evidence['reason_counts'][reason] == 1


@pytest.mark.parametrize('sentence', [
    'Er geht zu Hause nach dem Termin die Unterlagen für die Stadt durch.',
    'Er geht heute über die Straße zum Bahnhof in der Stadt.',
    'Sei bitte morgen pünktlich am Bahnhof und bring die Fahrkarten mit.',
    'Ihr werdet morgen am Bahnhof von einer Kollegin abgeholt.',
    'Dr. Weber wartet heute mit seiner Familie am Bahnhof.',
    'Der Termin im Bürgeramt für die Aufenthaltserlaubnis ist schon vereinbart.',
    'Wer eine Fahrkarte braucht, der kann sie am Bahnhof kaufen.',
    'Von der Stadt fährt ein Bus direkt zum Fluss.',
])
def test_standard_spelling_indicative_imperative_abbreviation_and_compounds_pass(sentence):
    result = check_content(policy(keyword_anchors=['Stadt', 'Bahnhof', 'Bürgeramt']), sentence, nlp=noun_role_fixture)
    assert result.result == 'pass', result.reason_codes


def test_parser_sentence_boundaries_take_precedence_over_abbreviation_fallback():
    class Parsed(list):
        def has_annotation(self, name):
            return name == 'SENT_START'
        @property
        def sents(self):
            return [object(), object()]
    result = check_content(policy(), SENTENCE, nlp=lambda text: Parsed(noun_role_fixture(text)))
    assert 'multiple_sentences' in result.reason_codes


def test_reported_present_subjunctive_rejected_but_indicative_is_not():
    sentence = 'Er sagt, er habe den Termin in der Stadt vergessen.'
    tokens = noun_role_fixture(sentence)
    verb = next(token for token in tokens if token.text == 'habe')
    verb.morph = {'Mood': ['Sub'], 'Tense': ['Pres'], 'VerbForm': ['Fin']}
    assert 'konjunktiv_i' in check_content(policy(), sentence, nlp=lambda _: tokens).reason_codes
    verb.morph['Mood'] = ['Ind']
    assert 'konjunktiv_i' not in check_content(policy(), sentence, nlp=lambda _: tokens).reason_codes


@pytest.mark.parametrize(('count', 'expected'), [(18, 'pass'), (20, 'pass'), (22, 'fail')])
def test_b1_whitespace_word_limit(count, expected):
    sentence = ' '.join(['Stadt'] + ['heute'] * (count - 2) + ['offen.'])
    result = check_content(policy(), sentence, nlp=noun_role_fixture)
    assert result.result == expected
    assert ('b1_sentence_too_long' in result.reason_codes) == (count > 20)


def test_authorities_requires_administrative_situation_and_rejects_police():
    content = policy(expected_topic='authorities', field_description='Everyday public administration.',
                     keyword_anchors=['Bürgeramt', 'Polizei'])
    good = 'Im Bürgeramt gibt sie den Antrag für ihren neuen Ausweis ab.'
    assert check_content(content, good, nlp=noun_role_fixture).result == 'pass'
    bad = check_content(content, 'Die Polizei wartet heute vor dem großen Haus.', nlp=noun_role_fixture)
    assert {'harmful_content', 'administrative_situation_missing'} <= set(bad.reason_codes)


def test_frozen_frequency_vocabulary_or_documented_length_fallback():
    sentence = 'Die Stadt bearbeitet neue Anträge und prüft alle Unterlagen.'
    known = {'die', 'stadt', 'bearbeitet', 'neue', 'und', 'prüft', 'alle'}
    result = check_content(policy(), sentence, nlp=noun_role_fixture, common_words=known)
    assert result.result == 'pass' and result.evidence['potentially_rare_words'] == ['anträge', 'unterlagen']
    result = check_content(policy(max_rare_words=1), sentence, nlp=noun_role_fixture, common_words=known)
    assert 'b1_rare_words' in result.reason_codes
    assert check_content(policy(), sentence, nlp=noun_role_fixture).evidence['vocabulary_check'] == 'word_length_heuristic'
    with pytest.raises(ValueError, match='Frequency vocabulary'):
        check_content(policy(), sentence, nlp=noun_role_fixture, common_words=set())


def test_compound_answer_stem_leakage_and_gap_exclusion():
    lexical = SimpleNamespace(unit=SimpleNamespace(lemma='nehmen'), constraint=SimpleNamespace(skill='partizip_ii'))
    sentence = 'Er hat am Bahnhof den festgenommenen Mann beim Wort genommen.'
    start = sentence.rindex('genommen')
    key = SimpleNamespace(canonical_answer='genommen', gap_span=SimpleNamespace(start=start, end=start + len('genommen')))
    result = check_content(policy(), sentence, nlp=noun_role_fixture, target=lexical, key=key)
    assert 'answer_stem_visible' in result.reason_codes
    assert 'festgenommenen' in result.evidence['visible_answer_stems']
    sentence = 'Er hat am Bahnhof seine Tasche und den Koffer genommen.'
    start = sentence.index('genommen')
    key = SimpleNamespace(canonical_answer='genommen', gap_span=SimpleNamespace(start=start, end=start + len('genommen')))
    assert check_content(policy(), sentence, nlp=noun_role_fixture, target=lexical, key=key).result == 'pass'
    lexical.constraint.skill = 'perfekt_aux'
    assert 'answer_stem_visible' not in check_content(policy(), sentence, nlp=noun_role_fixture, target=lexical, key=key).reason_codes


def test_generation_setting_is_optional_hashed_and_explicit():
    assert 'generation_setting' not in policy().model_dump(mode='json')
    changed = policy(generation_setting='Pay the local train fare at the station.')
    assert contract_revision(changed) != contract_revision(policy())
    assert with_policy(content=changed).identity != with_policy().identity
    with pytest.raises(ValueError, match='nonempty'):
        policy(generation_setting='  ')


def test_unavailable_topical_role_cannot_publish(tmp_path):
    service, ledger, _ = gated_setup(tmp_path)
    service.analyzer.nlp = None
    result = service.run('gated')
    assert result['status'] == 'pending' and result['reason'] == 'topic_role_unknown'
    assert service.analyzer.calls == service.languagetool.calls == []


@pytest.mark.parametrize('sentence', [
    'Dieses Problem wird wahrscheinlich auf der nächsten Besprechung behandelt.',
    'Tom kommt nicht darüber hinweg, wie Maria ihn behandelt hat.',
    'Freiheit ist ein Gut, dessen Dasein weniger Vergnügen bringt als seine Abwesenheit Schmerzen.',
])
def test_treatment_and_pain_mentions_do_not_establish_medical_situation(sentence):
    medical = policy(expected_topic='health', field_description='Medical appointments and treatment.',
                     keyword_anchors=['Arzt', 'Krankenhaus', 'Medikament', 'Praxis'])
    result = check_content(medical, sentence, nlp=noun_role_fixture)
    assert result.result == 'fail' and 'topic_keyword_missing' in result.reason_codes


def test_abstract_aphorism_rejected_even_when_an_incidental_anchor_matches():
    sentence = 'Freiheit ist ein Gut, dessen Dasein weniger Vergnügen bringt als seine Abwesenheit Schmerzen.'
    result = check_content(policy(keyword_anchors=['Schmerzen']), sentence, nlp=noun_role_fixture)
    assert 'literary_or_aphoristic' in result.reason_codes


def test_http_transport_timeout_default_environment_and_explicit_override(monkeypatch):
    from delearn.generation.llm import HTTPTransport
    monkeypatch.delenv('LLM_REQUEST_TIMEOUT', raising=False)
    kwargs = {'base_url': 'http://localhost:8000', 'api_key': 'authored-test-token'}
    assert HTTPTransport(**kwargs).timeout == 60
    monkeypatch.setenv('LLM_REQUEST_TIMEOUT', '180')
    assert HTTPTransport(**kwargs).timeout == 180
    assert HTTPTransport(**kwargs, timeout=30).timeout == 30
    monkeypatch.setenv('LLM_REQUEST_TIMEOUT', 'invalid')
    assert HTTPTransport(**kwargs, timeout=30).timeout == 30


@pytest.mark.parametrize('value', ['0', '-1', '301', 'nan', 'inf', 'invalid', ''])
def test_http_transport_invalid_environment_timeout_fails(monkeypatch, value):
    from delearn.generation.llm import HTTPTransport
    monkeypatch.setenv('LLM_REQUEST_TIMEOUT', value)
    with pytest.raises(ValueError):
        HTTPTransport(base_url='http://localhost:8000', api_key='authored-test-token')


@pytest.mark.parametrize(('sentence', 'source', 'skill', 'person', 'reason'), [
    ('Ich werde im Büro von meinem Kollegen gefunden.', 'llm', 'passive_aux', 1, 'llm_first_person_process_passive'),
    ('Wir werden heute im Büro freundlich begrüßt.', 'llm', 'passive_aux', 1, 'llm_first_person_process_passive'),
    ('Die Fahrkarte kostet heute nur fünf Dollar am Bahnhof.', 'tatoeba', None, None, 'corpus_foreign_currency'),
    ('Der Preis im Geschäft beträgt heute zehn Pfund.', 'tatoeba', None, None, 'corpus_foreign_currency'),
    ('Die Fahrkarte kostet am Bahnhof nur 300 Yen.', 'tatoeba', None, None, 'corpus_foreign_currency'),
    ('Die Wohnung kostet monatlich 500 $ ohne Heizung.', 'tatoeba', None, None, 'corpus_foreign_currency'),
    ('Kannst du diesen Satz im Unterricht noch einmal übersetzen?', 'tatoeba', None, None, 'corpus_meta_sentence'),
])
def test_source_specific_review_exclusions(sentence, source, skill, person, reason):
    from delearn.generation.content import check_source_content
    result = check_source_content(sentence, source_kind=source, skill=skill, person=person)
    assert result.result == 'fail' and reason in result.reason_codes


@pytest.mark.parametrize(('source', 'skill', 'person'), [
    ('tatoeba', 'passive_aux', 1), ('llm', 'passive_aux', 3), ('llm', 'perfekt_aux', 1),
])
def test_source_policy_keeps_other_sourced_constructions(source, skill, person):
    from delearn.generation.content import check_source_content
    assert check_source_content('Ich werde heute im Krankenhaus freundlich begrüßt.',
        source_kind=source, skill=skill, person=person).result == 'pass'


def test_first_person_llm_passive_miss_stops_before_dispatch(tmp_path):
    from tests.diagnosis_cases import all_tasks
    key, lexicon, answer, _ = all_tasks()['passive_aux'][0]
    constraint = key.tested_constraints[0]
    assert constraint.expected_morph.person == 1
    candidate = Target(target_id='first-person-passive', unit=key.target_units[0], constraint=constraint,
        cells=[lexicon.cell(cid) for cid in key.accepted_cell_ids], required_surface=answer,
        dictionary_manifest_sha256=lexicon.manifest_sha256, topics=['travel'],
        fixed_argument_facts={'auxiliary': 'werden'}, content_policy=policy())
    service, ledger, requests = gated_setup(tmp_path)
    ledger.enqueue('excluded-passive', 'cohort', candidate)
    result = service.run('excluded-passive')
    assert result['status'] == 'pending' and result['reason'] == 'llm_first_person_process_passive'
    assert result['retrieval_attempted'] == 1 and not result['corpus_hit']
    assert requests == [] and ledger.report('cohort')['calls'] == 0
