"""Build, never infer, a key from approved dictionary cells and a fixed slot."""
from delearn.domain.boundaries import contract_hash
from delearn.domain.contracts import AnswerKey, Constraint, Span, UnitRef, require
from delearn.domain.normalization import DEFAULT_POLICY, NormalizationPolicy, normalize_answer, check_collisions
from delearn.diagnosis.engine import validate_key
from delearn.diagnosis.resources import FrozenLexicon


def build_key(*, key_id: str, exercise_id: str, revision: int, sentence_with_marker: str,
              canonical_cell_id: str, accepted_cell_ids: list[str], target_unit: UnitRef,
              constraints: list[Constraint], lexicon: FrozenLexicon,
              normalization: NormalizationPolicy = DEFAULT_POLICY) -> AnswerKey:
    require(sentence_with_marker.count('{gap}') == 1, 'Exactly one gap required')
    require(canonical_cell_id in accepted_cell_ids, 'Canonical cell must be accepted')
    check_collisions(sorted({lexicon.cell(cid).surface for cid in accepted_cell_ids}), normalization)
    canonical = normalize_answer(lexicon.cell(canonical_cell_id).surface, normalization)[0]
    accepted = sorted({normalize_answer(lexicon.cell(cid).surface, normalization)[0] for cid in accepted_cell_ids})
    start = sentence_with_marker.index('{gap}')
    key = AnswerKey(key_id=key_id, exercise_id=exercise_id, revision=revision,
                    canonical_sentence=sentence_with_marker.replace('{gap}', canonical),
                    gap_span=Span(start=start, end=start + len(canonical)), canonical_answer=canonical,
                    accepted_answers=accepted, accepted_cell_ids=accepted_cell_ids, target_units=[target_unit],
                    tested_constraints=constraints, incidental_skills=[], distractors=[],
                    dictionary_manifest_sha256=lexicon.manifest_sha256, contract_sha256='0' * 64,
                    normalization_policy_id=normalization.policy_id, normalization_policy_sha256=normalization.sha256,
                    normalization_policy=normalization)
    key = AnswerKey.model_validate({**key.model_dump(), 'contract_sha256': contract_hash(key)})
    validate_key(key, lexicon)
    return key
