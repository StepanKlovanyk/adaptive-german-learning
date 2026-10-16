"""Certificates must survive reconstruction, not trust a stored label."""
import pytest

from delearn.domain.contracts import LearnerAnswer, Morph, TaggedDistractor
from delearn.diagnosis.distractors import (DistractorCertificate, attach_choices, build_choices,
                                          certify, verify_certificate)
from delearn.diagnosis.engine import diagnose, diagnose_text
from delearn.diagnosis.resources import EnumerationCertificate, FrozenLexicon
from delearn.diagnosis.rules import RuleBook
from tests.diagnosis_cases import SOURCE, all_tasks, cell
from tests.unit.test_diagnosis_contracts import (answer_for, custom_same_skill, malformed_rule, public, reseal)

TASKS = all_tasks()


@pytest.mark.parametrize('skill,index,key,lexicon,good,bad',
                         [(s, i, *row) for s, rows in TASKS.items() for i, row in enumerate(rows)])
def test_every_produced_choice_has_a_current_certificate(skill, index, key, lexicon, good, bad):
    choices = build_choices(key, lexicon)
    assert choices.format == 'multiple_choice'
    assert 2 <= len(choices.choices) <= 4
    assert len(choices.certificates) == len(choices.distractors) == len(choices.choices) - 1
    key = attach_choices(key, choices)
    exercise = public(key, choices.choices)
    certificates = {c.choice_id: c for c in choices.certificates}
    for tag, certificate in zip(choices.distractors, choices.certificates):
        assert DistractorCertificate.model_validate_json(certificate.model_dump_json()) == certificate
        verify_certificate(key, tag, certificate, lexicon)
        assert certificate.source_cells
        assert certificate.alternative_analyses or certificate.rule_id.startswith('approved-')
        answer = answer_for(key, kind='choice', choice_id=tag.choice_id)
        result = diagnose(key, answer, lexicon, exercise=exercise, certificates=certificates)
        assert result.outcome == 'incorrect' and result.evidence_kind == 'distractor_tag'
        assert result.certain_skills == [skill]
    correct = diagnose(key, answer_for(key, kind='choice', choice_id='accepted'), lexicon, exercise=exercise)
    assert correct.outcome == 'correct' and correct.evidence_kind == 'exact_key'


def test_no_certificate_for_accepted_or_licensed_alternative_or_partial():
    key, lexicon, good, _ = TASKS['praesens_form'][0]
    with pytest.raises(ValueError, match='incompatible'):
        certify(key, good, 'not-wrong', lexicon)
    key, lexicon = custom_same_skill([{'person': 3, 'number': 'Sing', 'tense': 'Pres'}])
    with pytest.raises(ValueError, match='incompatible'):
        certify(key, 'testform', 'not-wrong', lexicon)
    key, lexicon = custom_same_skill([{'person': 2, 'number': 'Sing', 'tense': 'Pres'}], complete=False)
    choices = build_choices(key, lexicon)
    assert choices.format == 'type_form' and not choices.choices and not choices.certificates


def test_competing_minimal_explanations_not_manufactured_as_choices():
    key, lexicon = custom_same_skill([{'person': 2, 'number': 'Sing', 'tense': 'Pres'},
                                    {'person': 3, 'number': 'Plur', 'tense': 'Pres'}])
    with pytest.raises(ValueError, match='single explanatory'):
        certify(key, 'testform', 'bad', lexicon)
    assert build_choices(key, lexicon).format == 'type_form'


def test_changed_certificate_hash_and_policy_rejected():
    key, lexicon, _, bad = TASKS['praesens_form'][0]
    tag, certificate = certify(key, bad, 'bad', lexicon)
    tampered = certificate.model_copy(update={'rulebook_sha256': 'f' * 64})
    with pytest.raises(ValueError, match='hash'):
        verify_certificate(key, tag, tampered, lexicon)
    stale = TaggedDistractor.model_validate({**tag.model_dump(), 'certificate_sha256': tampered.sha256})
    with pytest.raises(ValueError, match='stale'):
        verify_certificate(key, stale, tampered, lexicon)
    changed = reseal(key, key_id='new-key')
    with pytest.raises(ValueError, match='contract changed'):
        verify_certificate(changed, tag, certificate, lexicon)


def test_added_licensed_reading_invalidates_certificate():
    key, lexicon, _, bad = TASKS['praesens_form'][0]
    tag, certificate = certify(key, bad, 'bad', lexicon)
    c = key.tested_constraints[0]
    added = cell(c.lookup_lemma_ids[0], bad, c.expected_morph, 'new-licensed-reading')
    partial = FrozenLexicon(lexicon.cells(c.lookup_lemma_ids) + [added], lexicon.manifest_sha256, licenses=[lexicon.license(c)])
    new_coverage = EnumerationCertificate(scope_lemma_ids=c.lookup_lemma_ids, construction=c.construction,
                                         resource_manifest_sha256=lexicon.manifest_sha256,
                                         cells_sha256=partial.inventory_hash(c.lookup_lemma_ids), sources=[SOURCE],
                                         rationale='New reading added to the fixture inventory.')
    updated = FrozenLexicon(partial.cells(c.lookup_lemma_ids), lexicon.manifest_sha256, licenses=[lexicon.license(c)], enumeration=[new_coverage])
    assert diagnose_text(key, bad, updated).outcome == 'correct'
    with pytest.raises(ValueError, match='incompatible'):
        verify_certificate(key, tag, certificate, updated)


def test_selected_choice_missing_or_stale_certificate_abstains():
    key, lexicon, *_ = TASKS['praesens_form'][0]
    choices = build_choices(key, lexicon, max_choices=2)
    key = attach_choices(key, choices)
    exercise = public(key, choices.choices)
    answer = answer_for(key, kind='choice', choice_id=choices.distractors[0].choice_id)
    result = diagnose(key, answer, lexicon, exercise=exercise)
    assert result.outcome == 'unknown' and result.reason_code == 'missing_distractor_certificate'
    bad = choices.certificates[0].model_copy(update={'surface': 'changed'})
    result = diagnose(key, answer, lexicon, exercise=exercise, certificates={bad.choice_id: bad})
    assert result.outcome == 'unknown' and result.reason_code == 'stale_distractor_certificate'
    with pytest.raises(ValueError, match='public exercise'):
        diagnose(key, answer, lexicon)
    with pytest.raises(ValueError, match='Unknown choice'):
        diagnose(key, answer.model_copy(update={'choice_id': 'missing'}), lexicon, exercise=exercise)


def test_distractor_cannot_require_a_second_unassessed_agreement_error():
    key, lexicon, *_ = TASKS['passive_aux'][0]  # Ich werde bereits geimpft.
    assert diagnose_text(key, 'bist', lexicon).outcome == 'incorrect'
    with pytest.raises(ValueError, match='additional unassessed'):
        certify(key, 'bist', 'wrong-person-and-auxiliary', lexicon)
    tag, certificate = certify(key, 'bin', 'wrong-construction-only', lexicon)
    assert certificate.grammar_status == 'valid_other_construction'
    verify_certificate(key, tag, certificate, lexicon)


def test_rule_distractor_binds_exact_transformation_and_policy():
    key, lexicon, rule = malformed_rule()
    rules = RuleBook(rules=[rule])
    tag, cert = certify(key, rule.malformed_surface, 'bad', lexicon, rules=rules)
    assert cert.rule_id == rule.rule_id and cert.grammar_status == 'invalid'
    assert not cert.alternative_analyses and cert.source_cells
    verify_certificate(key, tag, cert, lexicon, rules=rules)
    with pytest.raises(ValueError):
        verify_certificate(key, tag, cert, lexicon, rules=RuleBook())


def test_certificate_sources_are_not_mutable_inventory_aliases():
    key, lexicon, _, bad = TASKS['praesens_form'][0]
    tag, cert = certify(key, bad, 'bad', lexicon)
    cert.source_cells[0].sources.clear()
    with pytest.raises(ValueError, match='hash'):
        verify_certificate(key, tag, cert, lexicon)
    assert lexicon.cells(key.tested_constraints[0].lookup_lemma_ids)[0].sources
