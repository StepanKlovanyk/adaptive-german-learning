"""Source, context, replay and resource-boundary regressions."""
from types import SimpleNamespace

import pytest

from delearn.domain.contracts import Constraint, Diagnosis, LearningEvent, Morph
from delearn.domain.evidence import credit
from delearn.domain.replay import event_hash, replay
from delearn.diagnosis.engine import diagnose, diagnose_text, validate_key
from delearn.diagnosis.resources import EnumerationCertificate, FrozenLexicon
from delearn.diagnosis.rules import APPROVED_EDITS, RuleBook, approved_rules
from delearn.repro import digest
from tests.diagnosis_cases import SOURCE, all_tasks, cell, task
from tests.unit.test_diagnosis_contracts import answer_for, public, reseal


def test_context_license_cannot_move_to_different_arguments():
    key, lexicon, *_ = all_tasks()['perfekt_aux'][0]
    moved = reseal(key, canonical_sentence='Anderer Kontext: ' + key.canonical_sentence,
                   gap_span={'start': key.gap_span.start + 17, 'end': key.gap_span.end + 17})
    with pytest.raises(ValueError, match='context changed'):
        validate_key(moved, lexicon)


def test_coverage_hash_and_resource_must_bind_the_actual_inventory():
    key, lexicon, *_ = all_tasks()['praesens_form'][0]
    c = key.tested_constraints[0]
    cert = lexicon._enumeration[0]
    with pytest.raises(ValueError, match='inventory'):
        FrozenLexicon(lexicon.cells(c.lookup_lemma_ids)[:-1], lexicon.manifest_sha256,
                      licenses=[lexicon.license(c)], enumeration=[cert])
    with pytest.raises(ValueError, match='resource'):
        FrozenLexicon(lexicon.cells(c.lookup_lemma_ids), 'f' * 64,
                      licenses=[lexicon.license(c)], enumeration=[cert])
    cells = lexicon.cells(c.lookup_lemma_ids)
    with pytest.raises(ValueError, match='Duplicate cell'):
        FrozenLexicon(cells + [cells[0]], lexicon.manifest_sha256)
    with pytest.raises(ValueError, match='Duplicate license'):
        FrozenLexicon(cells, lexicon.manifest_sha256, licenses=[lexicon.license(c), lexicon.license(c)])
    with pytest.raises(ValueError, match='Missing joint'):
        validate_key(key, FrozenLexicon(cells, lexicon.manifest_sha256))


def test_default_rule_inventory_is_narrow_and_standard_variants_not_errors():
    assert len(APPROVED_EDITS) == 7
    cells = []
    for index, (lemma, correct, _, _, _) in enumerate(APPROVED_EDITS):
        cells.append(cell('de:VERB:' + lemma, correct, Morph(pos='VERB'), str(index)))
    for lemma, past in [('wenden', 'wendete'), ('senden', 'sendete')]:
        cells.append(cell('de:VERB:' + lemma, past, Morph(pos='VERB', tense='Past'), 'past'))
    lexicon = FrozenLexicon(cells, digest('rule-source-fixture'))
    book = approved_rules(lexicon)
    assert len(book.rules) == 7
    assert all(r.lemma_id not in {'de:VERB:wenden', 'de:VERB:senden'} for r in book.rules)
    for rule in book.rules:
        rule.validate_sources(lexicon)
    assert RuleBook.model_validate_json(book.model_dump_json()).sha256 == book.sha256
    assert approved_rules(FrozenLexicon([], digest('empty'))).rules == []


@pytest.mark.parametrize(('lemma', 'forms'), [('bringen', ['brachte']), ('denken', ['dachte']), ('kennen', ['kannte']), ('wissen', ['wusste']), ('wenden', ['wandte', 'wendete']), ('senden', ['sandte', 'sendete'])])
def test_non_regular_past_dictionary_key_scope_and_standard_variants(lemma, forms):
    lemma_id = 'de:VERB:' + lemma
    morph = Morph(pos='VERB', person=1, number='Sing', tense='Past', mood='Ind', verb_form='Fin')
    cells = [cell(lemma_id, form, morph, str(i)) for i, form in enumerate(forms)]
    ids = [c.cell_id for c in cells]
    constraint = Constraint(constraint_id='non-regular-past-' + lemma, skill='praeteritum_strong', kind='paradigm_cell',
                            target_lemma_id=lemma_id, lookup_lemma_ids=[lemma_id], assessed_feature_names=['licensed_form'],
                            expected_cells=ids, expected_morph=morph, fixed_context_spans=[], construction='preterite', evidence_sources=[SOURCE])
    key, lexicon = task(cells, ids, constraint, sentence='Ich {gap} damals.')
    for form in forms:
        assert diagnose_text(key, form, lexicon).outcome == 'correct'


def test_new_method_rejects_missing_axes_offsets_or_uncertified_labels():
    key, lexicon, good, _ = all_tasks()['partizip_ii'][0]
    result = diagnose_text(key, good, lexicon)
    for changes in ({'unit_scoreable': None}, {'raw_to_normalized_offsets': []},
                    {'normalization_policy_sha256': None}, {'certain_skills': ['partizip_ii']}):
        with pytest.raises(ValueError):
            Diagnosis.model_validate({**result.model_dump(), **changes})
    with pytest.raises(ValueError, match='slot boundary'):
        diagnose_text(key, 'x' * 257, lexicon)


def test_feedback_replay_never_adds_second_dont_know_failure():
    key, lexicon, *_ = all_tasks()['partizip_ii'][0]
    answer = answer_for(key, kind='dont_know')
    result = diagnose(key, answer, lexicon)
    atoms = credit(answer, result, key, public(key))
    common = dict(answer_id=answer.answer_id, diagnosis_id=result.diagnosis_id,
                  item_id=key.exercise_id, item_revision=key.revision, format='type_form',
                  supersedes_event_id=None, model_policy_version='authored-replay-v1')
    scored = LearningEvent(event_id='score', sequence=1, occurred_at_ms=100, recorded_at_ms=100,
                           kind='answer_scored', atoms=atoms, exposure_unit_ids=[],
                           previous_event_sha256=None, event_sha256='0' * 64, **common)
    scored = scored.model_copy(update={'event_sha256': event_hash(scored)})
    feedback = LearningEvent(event_id='feedback', sequence=2, occurred_at_ms=200, recorded_at_ms=200,
                             kind='feedback_received', atoms=[], exposure_unit_ids=[key.target_units[0].unit_id],
                             previous_event_sha256=scored.event_sha256, event_sha256='0' * 64, **common)
    feedback = feedback.model_copy(update={'event_sha256': event_hash(feedback)})
    checkpoint = replay([scored, feedback])
    assert len(checkpoint.units) == 1
    assert checkpoint.units[0].failures == 1 and checkpoint.units[0].successes == 0
    assert checkpoint.units[0].last_exposure_at_ms == 200
    assert checkpoint.pending_feedback_answer_ids == []
    assert replay([scored, feedback]) == checkpoint


def test_grammatical_alternative_requires_fixed_agreement_but_syncretism_is_existential():
    key, lexicon, *_ = all_tasks()['passive_aux'][0]  # Ich werde bereits geimpft.
    assert diagnose_text(key, 'bin', lexicon).grammaticality == 'valid'
    assert diagnose_text(key, 'sind', lexicon).grammaticality == 'undetermined'
    plural_key, plural_lexicon, *_ = all_tasks()['passive_aux'][3]  # Wir werden ...
    assert diagnose_text(plural_key, 'sind', plural_lexicon).grammaticality == 'valid'
    c = key.tested_constraints[0]
    wrong_person = next(x for x in lexicon.cells(c.lookup_lemma_ids) if x.surface == 'bist')
    license = lexicon.license(c).model_copy(update={'grammatical_alternative_cell_ids': [wrong_person.cell_id]})
    changed = FrozenLexicon(lexicon.cells(c.lookup_lemma_ids), lexicon.manifest_sha256,
                            licenses=[license], enumeration=lexicon._enumeration)
    with pytest.raises(ValueError, match='fixed context'):
        validate_key(key, changed)


def test_public_mask_mismatch_is_invalid_not_a_learner_failure():
    key, lexicon, good, _ = all_tasks()['partizip_ii'][0]
    wrong_exercise = public(key).model_copy(update={'sentence_with_marker': 'Anders {gap}'})
    result = diagnose(key, answer_for(key, good), lexicon, exercise=wrong_exercise)
    assert result.outcome == 'invalid_item' and not result.unit_scoreable
