"""One refused example per kind of quota, through the real gate and the real exporter (nothing in either is patched).

Each case removes or changes entries of the packaged balanced bank so that exactly the named rule is broken, then expects
that rule among the failures of ``gate`` and among those of ``export_bundle``. Only the loader of the balanced file is
replaced with the changed bundle, so the exporter runs its own checks on it. The rules that look at other banks or at
model names go through ``gate`` alone.
"""
import json
from collections import Counter
from importlib.resources import files

import pytest

from delearn.api.models import BankBundle
from delearn.app_setup import bank_bundle
from delearn.app_setup.bank_balance import (QuotaViolation, _host, failures, gate, known_gaps, load_quotas, partizip_class, preposition_of, report,
                                            separable_lemmas)
from delearn.trust.standing import packaged_llm_authors


def packaged(name):
    return BankBundle.model_validate_json(files('delearn').joinpath('data/' + name).read_text(encoding='utf-8'))


def skill(e):
    return e.item.target_skill


def person(e):
    m = e.item.answer_key.tested_constraints[0].expected_morph
    return m.person, m.number


def morph(e):
    return e.item.answer_key.tested_constraints[0].expected_morph


def lemma(e):
    return e.item.answer_key.tested_constraints[0].target_lemma_id


WECHSEL = {'in', 'an', 'auf'}


def without(test):
    return lambda entries: [e for e in entries if not test(e)]


def only(test):
    return lambda entries: [e for e in entries if test(e)]


def top_lemma(entries, name):
    return Counter(lemma(e) for e in entries if skill(e) == name).most_common(1)[0][0]


def tatoeba_author(e):
    import re
    return next((m.group(2) for t in e.exercise.attribution if (m := re.match(r'Tatoeba sentence (\d+) by (\S+)', t))), None)


def keep_one_tatoeba_author(entries):
    chosen = Counter(tatoeba_author(e) for e in entries if skill(e) == 'prep_case' and tatoeba_author(e)).most_common(1)[0][0]
    return [e for e in entries if e.item.source_kind != 'tatoeba' or tatoeba_author(e) == chosen]


def only_top_lemma_perfekt(entries):
    top = top_lemma(entries, 'perfekt_aux')
    return [e for e in entries if skill(e) != 'perfekt_aux' or lemma(e) == top]


def prep_of(e):
    return preposition_of(e.item.answer_key)


def government_sentence(entries):
    """One 'auf' accusative entry gets a sentence whose verb governs the preposition."""
    target = next(e for e in entries if skill(e) == 'prep_case' and prep_of(e) == 'auf' and morph(e).case == 'Acc')
    key = target.item.answer_key
    answer = key.canonical_answer
    sentence = f'Am Montag warte ich auf {answer} Bus vor dem Amt.'
    start = sentence.index(f'auf {answer} ') + 4
    changed = key.model_copy(update={'canonical_sentence': sentence, 'gap_span': key.gap_span.model_copy(update={'start': start, 'end': start + len(answer)})})
    exercise = target.exercise.model_copy(update={'sentence_with_marker': changed.masked_sentence()})
    return [e.model_copy(update={'item': e.item.model_copy(update={'answer_key': changed}), 'exercise': exercise}) if e is target else e for e in entries]


# name -> (change to the balanced grammar entries, the rule that must fail)
CASES = {
    'skill floor': (without(lambda e: skill(e) == 'noun_gender'), 'skill.noun_gender'),
    'tense share': (without(lambda e: skill(e) == 'praeteritum_strong'), 'tense.praeteritum'),
    'surface maximum': (without(lambda e: skill(e) == 'passive_aux' and e.item.answer_key.canonical_answer.lower() != 'wird'), 'surface_max.passive_aux'),
    'sein share': (without(lambda e: skill(e) == 'perfekt_aux' and morph(e).auxiliary == 'sein'), 'perfekt_sein'),
    'gender spread': (without(lambda e: skill(e) == 'noun_gender' and morph(e).gender == 'Fem'), 'gender_grammar.die'),
    'preposition count': (without(lambda e: skill(e) == 'prep_case' and prep_of(e) in {'bei', 'von', 'zu', 'nach'}), 'prep.distinct'),
    'preposition share': (without(lambda e: skill(e) == 'prep_case' and prep_of(e) != 'mit'), 'prep.max_share'),
    'case class': (without(lambda e: skill(e) == 'prep_case' and prep_of(e) in WECHSEL), 'prep.class.Wechsel'),
    'person floor': (without(lambda e: skill(e) == 'praesens_form' and person(e) == (1, 'Sing')), 'person.praesens_form.1sg'),
    'person maximum': (without(lambda e: skill(e) == 'praesens_form' and person(e) != (3, 'Sing')), 'person_max.praesens_form'),
    'lemma share': (only_top_lemma_perfekt, 'lemma_max.perfekt_aux'),
    'topic floor': (without(lambda e: 'health' in e.exercise.topics), 'topic_min'),
    'topic maximum': (only(lambda e: 'work' in e.exercise.topics), 'topic_max'),
    'topic cell': (without(lambda e: skill(e) == 'praesens_form' and 'health' in e.exercise.topics), 'topic_cell_min'),
    'corpus author': (keep_one_tatoeba_author, 'author.tatoeba_max'),
    'case cell': (without(lambda e: skill(e) == 'prep_case' and prep_of(e) == 'in' and morph(e).case == 'Acc'),
                  'cell:de:OTHER:in|rule.prep.acc.v1'),
    'passive cell': (without(lambda e: skill(e) == 'passive_aux' and (morph(e).tense, morph(e).number) == ('Past', 'Plur')),
                     'cell:de:AUX:werden|rule.passive.past.p3.plur.v1'),
    'participle class': (without(lambda e: skill(e) == 'partizip_ii' and partizip_class(e) == 'separable'), 'partizip_class.separable'),
    'separable share': (without(lambda e: skill(e) in ('partizip_ii', 'perfekt_aux', 'praesens_form', 'praeteritum_strong', 'passive_aux')
                                and _host(e) in separable_lemmas()), 'separable_share'),
}


@pytest.fixture(scope='module')
def balanced():
    return packaged('balanced-bank.json').entries


@pytest.fixture(scope='module')
def others():
    return [e for n in ('translation-bank.json', 'lexical-bank.json', 'lexical-extra-bank.json') for e in packaged(n).entries]


def failed_by(entries, **kwargs):
    with pytest.raises(QuotaViolation) as caught:
        gate(entries, models=packaged_llm_authors(), **kwargs)
    return {f.metric for f in caught.value.failures}


@pytest.mark.parametrize('name', CASES)
def test_the_gate_refuses_a_bank_that_breaks_the_rule(name, balanced, others):
    change, metric = CASES[name]
    assert metric in failed_by(change(balanced) + others)


@pytest.mark.parametrize('name', CASES)
def test_the_exporter_refuses_a_bank_that_breaks_the_rule(name, balanced, tmp_path, monkeypatch):
    change, metric = CASES[name]
    monkeypatch.setattr(bank_bundle, 'packaged_balanced', lambda: BankBundle(entries=change(balanced)))
    with pytest.raises(QuotaViolation) as caught:
        bank_bundle.export_bundle(tmp_path / 'out.json', translation=True, lexical=True, balanced=True)
    assert metric in {f.metric for f in caught.value.failures}
    assert not (tmp_path / 'out.json').exists()


def test_the_gate_refuses_a_sentence_whose_verb_governs_the_preposition(balanced, others):
    # Through the gate alone: the exporter validates each entry's key hash first, so a rewritten sentence never reaches its quotas.
    assert 'government.fixed_pairs' in failed_by(government_sentence(balanced) + others)


def test_the_gate_refuses_a_missing_unit_kind(balanced, others):
    assert 'unit_kind.plural' in failed_by(balanced + [e for e in others if skill(e) != 'lex_plural'])


def test_the_gate_refuses_a_near_duplicate_sentence(balanced, others):
    first = next(e for e in balanced if skill(e) == 'prep_case')
    second = next(e for e in balanced if skill(e) == 'prep_case' and e is not first)
    copy = second.model_copy(update={'item': second.item.model_copy(update={'answer_key': second.item.answer_key.model_copy(
        update={'canonical_sentence': first.item.answer_key.canonical_sentence})})})
    assert 'near_duplicate.pairs' in failed_by([copy if e is second else e for e in balanced] + others)


def test_the_gate_refuses_a_sentence_outside_the_length_range(balanced, others):
    first = next(e for e in balanced if skill(e) == 'prep_case')
    long = first.item.answer_key.canonical_sentence + ' und noch ein sehr langer Zusatz mit vielen weiteren Wörtern dazu'
    changed = first.model_copy(update={'item': first.item.model_copy(update={'answer_key': first.item.answer_key.model_copy(
        update={'canonical_sentence': long})})})
    assert 'length.over_15' in failed_by([changed if e is first else e for e in balanced] + others)


def test_one_model_writing_almost_everything_is_measured_and_listed(balanced, others):
    # author.model_max is a known gap of the packaged bank (see its note), so the gate lists it instead of refusing; with the
    # mode set back to gate the same bank is refused.
    generated = {e.item.item_id: 'one-model' for e in balanced if e.item.source_kind == 'llm'}
    quotas = load_quotas()
    _, results = report(balanced + others, quotas, generated)
    assert 'author.model_max' in {r.metric for r in known_gaps(results)}
    for rule in quotas['rules']:
        if rule['metric'] == 'author.model_max':
            rule.pop('mode', None)
    _, results = report(balanced + others, quotas, generated)
    assert 'author.model_max' in {r.metric for r in failures(results)}


def test_the_gate_refuses_an_undeclared_topic(balanced, others):
    first = balanced[0]
    changed = first.model_copy(update={'exercise': first.exercise.model_copy(update={'topics': ['general']})})
    assert 'topic_undeclared' in failed_by([changed] + balanced[1:] + others)


def test_the_gate_refuses_a_served_family_far_from_its_share(balanced, others):
    served = {'served.family_deviation': .25, 'served.key_position_deviation': None}
    assert 'served.family_deviation' in failed_by(balanced + others, served=served)


def test_a_known_gap_is_listed_with_its_number_and_does_not_fail_the_gate(balanced, others):
    quotas = load_quotas()
    for rule in quotas['rules']:
        if rule['metric'] == 'skill.noun_gender':
            rule.update(mode='known_gap', min=10 ** 6, note='test')
    _, results = report(balanced + others, quotas)
    gaps = {r.metric: r for r in known_gaps(results)}
    assert 'skill.noun_gender' in gaps
    assert 'GAP ' in gaps['skill.noun_gender'].line() and '56' in gaps['skill.noun_gender'].line()
    assert 'skill.noun_gender' not in {r.metric for r in failures(results)}


# The permission and provenance checks of the exporter.
def mutated(balanced, change):
    return lambda: BankBundle(entries=[change(e) for e in balanced])


def test_admission_refuses_an_entry_that_is_not_ready_to_serve(balanced):
    bank_bundle.admit_balanced(balanced)
    changed = [e.model_copy(update={'item': e.item.model_copy(update={'status': 'pending'})}) if e is balanced[0] else e for e in balanced]
    with pytest.raises(ValueError, match='ready serving permission'):
        bank_bundle.admit_balanced(changed)


def test_admission_refuses_a_new_entry_judged_only_by_another_family_than_openai(balanced):
    new = set(json.loads(files('delearn').joinpath('data/balanced-bank.provenance.json').read_text(encoding='utf-8'))['authors'])
    target = next(e for e in balanced if e.item.item_id in new)
    changed = [e.model_copy(update={'item': e.item.model_copy(update={'judge_model_identity': 'deepseek-flash'})}) if e is target else e
               for e in balanced]
    with pytest.raises(ValueError, match='openai'):
        bank_bundle.admit_balanced(changed)


def test_the_exporter_runs_the_admission_after_the_gate(balanced, others, tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(bank_bundle, 'admit_balanced', lambda entries: called.append(len(entries)))
    bank_bundle.export_bundle(tmp_path / 'out.json', translation=True, lexical=True, balanced=True)
    assert called == [len(balanced) + len(others)]


def copy_data(tmp_path, crlf=False, tamper=False):
    data = tmp_path / 'data'
    data.mkdir()
    for name in ('balanced-bank.json', 'balanced-bank.provenance.json'):
        text = files('delearn').joinpath('data/' + name).read_text(encoding='utf-8')
        if name == 'balanced-bank.json':
            text = text.replace('\r\n', '\n')
            if crlf:
                text = text.replace('\n', '\r\n')
            if tamper:
                text = text.replace('ready', 'readx', 1)
        (data / name).write_bytes(text.encode('utf-8'))
    return data


def test_the_balanced_bank_is_refused_when_its_digest_differs(tmp_path):
    with pytest.raises(ValueError, match='provenance records'):
        bank_bundle.packaged_balanced(copy_data(tmp_path, tamper=True))


def test_the_digest_is_checked_after_normalizing_line_ends(tmp_path):
    assert len(bank_bundle.packaged_balanced(copy_data(tmp_path, crlf=True)).entries) == len(packaged('balanced-bank.json').entries)


def test_the_gate_refuses_a_passive_task_that_offers_a_form_of_sein(balanced, others):
    # Gate alone, like the verb-government case: the exporter checks each entry's distractor certificates first.
    target = next(e for e in balanced if skill(e) == 'passive_aux' and e.exercise.format == 'multiple_choice')
    choices = [c.model_copy(update={'text': 'sind'}) if i == 1 else c for i, c in enumerate(target.exercise.choices)]
    changed = target.model_copy(update={'exercise': target.exercise.model_copy(update={'choices': choices})})
    assert 'passive.valid_passive_choices' in failed_by([changed if e is target else e for e in balanced] + others)
