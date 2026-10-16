"""Handcrafted, offline storage probes; no corpus content or model-quality claims."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from uuid import uuid4

from delearn.domain.boundaries import contract_hash, template_hash
from delearn.domain.contracts import (AnswerKey, Constraint, Diagnosis, Exercise, LearnerAnswer, Morph,
                                      Span, TaskBankItem, UnitRef, ValidationStage)
from delearn.domain.supporting import Presentation, SchedulerDecision
from delearn.repro import digest
from delearn.storage.database import migrate
from delearn.storage.repository import Conflict, Store, payload_hash

FIXTURE_HASH = digest({'kind': 'handcrafted storage example', 'version': 1})


def example() -> tuple[TaskBankItem, Exercise, Presentation, SchedulerDecision, LearnerAnswer, Diagnosis]:
    """Authored nominal example, intentionally unrelated to research datasets."""
    presentation_id = str(uuid4())
    morph = Morph(pos='NOUN', gender='Masc', case='Nom', number='Sing')
    unit = UnitRef(unit_id='de:NOUN:Termin|article.nom.sg.v1', lemma_id='de:NOUN:Termin', lemma='Termin', form_id='article.nom.sg.v1', form=morph)
    constraint = Constraint(constraint_id='gender', skill='noun_gender', kind='noun_gender', target_lemma_id=unit.lemma_id,
                            lookup_lemma_ids=['de:DET:definite'], assessed_feature_names=['gender'], expected_cells=['article.nom.masc.sg'],
                            expected_morph=Morph(pos='DET', gender='Masc', case='Nom', number='Sing'), fixed_context_spans=[Span(start=4, end=10)],
                            construction='nominal', evidence_sources=[])
    key = AnswerKey(key_id='key-example', exercise_id='example', revision=1, canonical_sentence='Der Termin passt.',
                    gap_span=Span(start=0, end=3), canonical_answer='Der', accepted_answers=['Der'], accepted_cell_ids=['article.nom.masc.sg'],
                    target_units=[unit], tested_constraints=[constraint], incidental_skills=[], distractors=[],
                    dictionary_manifest_sha256=FIXTURE_HASH, contract_sha256='0' * 64)
    key = AnswerKey.model_validate({**key.model_dump(), 'contract_sha256': contract_hash(key)})
    exercise = Exercise(exercise_id='example', revision=1, presentation_id=presentation_id, format='type_form', sentence_with_marker='{gap} Termin passt.',
                        instruction_code='fill_gender', target_lemma='Termin', choices=[], topics=['appointments'], attribution=['Handcrafted storage example'], estimated_seconds=10.0, expires_at_ms=None)
    stages = [ValidationStage(item_revision=1, contract_sha256=key.contract_sha256, resource_manifest_sha256=FIXTURE_HASH, exercise_template_sha256=template_hash(exercise), stage=s, revision='authored-example-v1', result='pass', reason_codes=['handcrafted_fixture'], elapsed_ms=0, llm_call_id=None, evidence_artifact_sha256=FIXTURE_HASH)
              for s in ('contract', 'analyzer', 'languagetool', 'judge')]
    item = TaskBankItem(item_id='example', revision=1, exercise_template_sha256=template_hash(exercise), answer_key=key,
                        source_kind='curated_fixture', sources=[], status='ready', validation=stages, target_skill='noun_gender', topics=['appointments'],
                        source_sentence_cluster_id='authored-example', generator_call_id=None, judge_model_identity='handcrafted-not-live', created_at_ms=1000, updated_at_ms=1000, quarantine_reason=None)
    decision = SchedulerDecision(id='decision-example', session_id='session-example', state_revision=0, candidate_item_ids=['example'], chosen_item_id='example',
                                 retention_target=0.85, horizon_at_ms=86400000, remaining_seconds=60.0, estimated_cost_seconds=10.0, predicted_gain=0.1, priority_score=0.01,
                                 new_time_remaining=30.0, backlog_seconds=0.0, constraint_reasons=[], predictor_artifact_sha256=FIXTURE_HASH, seed=1729)
    presentation = Presentation(id=presentation_id, item_id='example', revision=1, presented_at_ms=1000, status='open', scheduler_decision_id=decision.id,
                                model_revision=0, expires_at_ms=None)
    answer = LearnerAnswer(answer_id='answer-example', presentation_id=presentation.id, exercise_id='example', exercise_revision=1, submitted_at_ms=2000,
                           kind='text', raw_text='Der', choice_id=None, elapsed_ms=1000, idempotency_key='request-example', payload_sha256='0' * 64)
    answer = LearnerAnswer.model_validate({**answer.model_dump(), 'payload_sha256': payload_hash(answer)})
    diagnosis = Diagnosis(diagnosis_id='diagnosis-example', answer_id=answer.answer_id, method_version='handcrafted-example-v1', resource_manifest_sha256=FIXTURE_HASH,
                          normalized_answer='Der', outcome='correct', task_compatibility='compatible', grammaticality='valid', candidate_cell_ids=['article.nom.masc.sg'],
                          violations=[], evidence_kind='exact_key', advisory_llm_call_id=None, scoreable=True, reason_code='exact_key')
    return item, exercise, presentation, decision, answer, diagnosis


def initialize(path: Path):
    migrate(path)
    store = Store(path)
    item, exercise, presentation, decision, answer, diagnosis = example()
    store.put_item(item, exercise)
    store.activate_item(item.item_id, item.revision)
    store.put_decision(decision)
    store.present(presentation)
    return store, item, answer, diagnosis


def duplicate_probe(path: Path, count: int = 100) -> dict:
    store, item, answer, diagnosis = initialize(path)
    gate = Barrier(count)

    def submit(_):
        gate.wait(timeout=30)
        return store.submit(answer, diagnosis, expected_contract_hash=item.answer_key.contract_sha256,
                            model_policy_version='handcrafted-storage-v1', recorded_at_ms=2001)[2].event_id

    with ThreadPoolExecutor(max_workers=count) as pool:
        outcomes = list(pool.map(submit, range(count)))
    if len(set(outcomes)) != 1:
        raise ValueError('Duplicate submissions returned different outcomes')
    acknowledgement_gate = Barrier(count)

    def ack(_):
        acknowledgement_gate.wait(timeout=30)
        return store.acknowledge_feedback(answer.answer_id, received_at_ms=3000, recorded_at_ms=3001).event_id

    with ThreadPoolExecutor(max_workers=count) as pool:
        acknowledgements = list(pool.map(ack, range(count)))
    if len(set(acknowledgements)) != 1:
        raise ValueError('Feedback acknowledgement duplicated')
    changed = LearnerAnswer.model_validate({**answer.model_dump(), 'raw_text': 'Die'})
    changed = LearnerAnswer.model_validate({**changed.model_dump(), 'payload_sha256': payload_hash(changed)})
    try:
        store.submit(changed, diagnosis, expected_contract_hash=item.answer_key.contract_sha256,
                     model_policy_version='handcrafted-storage-v1', recorded_at_ms=4000)
    except Conflict:
        conflict = True
    else:
        raise ValueError('Changed payload did not conflict')
    return {'concurrent_requests': count, 'unique_answer_outcomes': len(set(outcomes)), 'unique_feedback_outcomes': len(set(acknowledgements)),
            'changed_payload_conflict': conflict, 'fixture_kind': 'handcrafted storage example; no live validators or model predictions'}
