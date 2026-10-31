"""Learner-answer diagnosis with current choice-certificate verification."""
from __future__ import annotations

from delearn.domain.contracts import AnswerKey, Diagnosis, Exercise, LearnerAnswer, hint_lemma, require
from delearn.domain.normalization import check_collisions, normalize_answer
from delearn.diagnosis.resources import FrozenLexicon
from delearn.diagnosis.rules import RuleBook
from delearn.diagnosis.text import (METHOD_VERSION, POLICY_SHA256, _base, compare,
                                   diagnose_text, hard_status, minimal_sets, validate_key)
from delearn.diagnosis.distractors import verify_certificate


def diagnose(key: AnswerKey, answer: LearnerAnswer, lexicon: FrozenLexicon, *,
             exercise: Exercise | None = None, rules: RuleBook | None = None,
             certificates: dict | None = None) -> Diagnosis:
    """Backend boundary. Presentation lifecycle validation also belongs to storage.

    Wrong revisions and stale certificates fail closed; malformed resource/key
    artifacts raise ValueError rather than being interpreted as learner errors.
    """
    validate_key(key, lexicon)
    base = _base(key, answer.answer_id, answer.raw_text or '', lexicon)
    if (answer.exercise_id, answer.exercise_revision) != (key.exercise_id, key.revision):
        return Diagnosis(**{**base, 'outcome': 'invalid_item', 'reason_code': 'item_revision_mismatch'})
    if exercise is not None:
        if (exercise.exercise_id, exercise.revision, exercise.presentation_id) != (answer.exercise_id, answer.exercise_revision, answer.presentation_id):
            return Diagnosis(**{**base, 'outcome': 'invalid_item', 'reason_code': 'presentation_mismatch'})
        if exercise.sentence_with_marker != key.masked_sentence() or exercise.target_lemma not in {u.lemma for u in key.target_units} | {hint_lemma(key)}:
            return Diagnosis(**{**base, 'outcome': 'invalid_item', 'reason_code': 'exercise_key_mismatch'})
        if exercise.expires_at_ms is not None and answer.submitted_at_ms >= exercise.expires_at_ms:
            return Diagnosis(**{**base, 'outcome': 'invalid_item', 'reason_code': 'presentation_expired'})
        require(exercise.format == ('multiple_choice' if answer.kind == 'choice' else 'type_form') or answer.kind == 'dont_know', 'Answer kind/format mismatch')
    if answer.kind == 'dont_know':
        return Diagnosis(**{**base, 'outcome': 'incorrect', 'evidence_kind': 'explicit_dont_know',
                            'unit_scoreable': True, 'reason_code': 'explicit_dont_know'})
    if answer.kind == 'text':
        return diagnose_text(key, answer.raw_text, lexicon, answer_id=answer.answer_id, rules=rules)
    require(exercise is not None, 'Choice diagnosis needs public exercise')
    choices = {c.choice_id: c.text for c in exercise.choices}
    require(answer.choice_id in choices, 'Unknown choice')
    check_collisions(list(choices.values()), key.normalization_policy)
    require(sum(normalize_answer(text, key.normalization_policy)[0] in key.accepted_answers for text in choices.values()) == 1, 'MC requires exactly one accepted choice')
    raw = choices[answer.choice_id]
    surface = normalize_answer(raw, key.normalization_policy)[0]
    if surface in key.accepted_answers:
        return diagnose_text(key, raw, lexicon, answer_id=answer.answer_id, rules=rules)
    tags = [d for d in key.distractors if d.choice_id == answer.choice_id]
    cert = (certificates or {}).get(answer.choice_id)
    if len(tags) != 1 or cert is None:
        return Diagnosis(**{**_base(key, answer.answer_id, raw, lexicon), 'reason_code': 'missing_distractor_certificate'})
    try:
        verify_certificate(key, tags[0], cert, lexicon, rules=rules)
    except ValueError:
        return Diagnosis(**{**_base(key, answer.answer_id, raw, lexicon), 'reason_code': 'stale_distractor_certificate'})
    result = diagnose_text(key, raw, lexicon, answer_id=answer.answer_id, rules=rules)
    return Diagnosis.model_validate({**result.model_dump(), 'evidence_kind': 'distractor_tag'})
