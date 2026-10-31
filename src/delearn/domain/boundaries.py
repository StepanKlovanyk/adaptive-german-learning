"""Cross-record checks that require immutable external records, not JSON alone."""
from collections.abc import Callable, Mapping

from delearn.domain.contracts import (AnswerKey, Choice, Diagnosis, Exercise, FormCell, LearnerAnswer, TaskBankItem, hint_lemma, normalized, require)
from delearn.domain.kinds import LATEST as KINDS
from delearn.repro import digest
from delearn.domain.normalization import normalize_answer, check_collisions


def contract_hash(key: AnswerKey) -> str:
    return digest(key.model_dump(mode='json', exclude={'contract_sha256'}))


def template_hash(exercise: Exercise) -> str:
    return digest(exercise.model_dump(mode='json', exclude={'presentation_id', 'expires_at_ms'}))


def validate_choices(public: list[Choice], key: AnswerKey) -> None:
    """Multiple-choice alternatives against the key: one accepted choice, one matching distractor tag per wrong choice."""
    choices = {c.choice_id: c.text for c in public}
    check_collisions(list(choices.values()), key.normalization_policy)
    accepted = {cid for cid, text in choices.items() if normalize_answer(text, key.normalization_policy)[0] in key.accepted_answers}
    require(len(accepted) == 1, 'MC requires exactly one accepted choice')
    require({d.choice_id for d in key.distractors} == set(choices) - accepted, 'Every incorrect choice needs a certificate')
    require(len(key.distractors) == len(choices) - 1, 'Duplicate distractor certificates')
    require(all(choices[d.choice_id] == d.surface for d in key.distractors), 'Distractor surface differs from public choice')


def validate_pair(exercise: Exercise, item: TaskBankItem) -> None:
    key = item.answer_key
    require(exercise.exercise_id == item.item_id and exercise.revision == item.revision, 'Exercise/item revision mismatch')
    require(key.masked_sentence() == exercise.sentence_with_marker, 'Mask does not reconstruct public sentence')
    kind = KINDS.slot(item.target_skill)
    require(exercise.instruction_code == kind.instruction_code, 'Public instruction differs from tested skill')
    require(exercise.target_lemma == (hint_lemma(key) if kind.lemma_hint else None), 'Public lexical host differs from target unit')
    require(contract_hash(key) == key.contract_sha256, 'Key contract hash mismatch')
    require(template_hash(exercise) == item.exercise_template_sha256, 'Public template hash mismatch')
    if exercise.format == 'multiple_choice':
        validate_choices(exercise.choices, key)


def validate_submission(answer: LearnerAnswer, diagnosis: Diagnosis, key: AnswerKey, exercise: Exercise) -> None:
    """The same answer-surface checks apply on admission and saved evidence."""
    require(diagnosis.answer_id == answer.answer_id, 'Diagnosis belongs to another answer')
    require((exercise.format == 'type_form' and answer.kind != 'choice') or (exercise.format == 'multiple_choice' and answer.kind != 'text'), 'Submission kind differs from exercise format')
    choices = {c.choice_id: c.text for c in exercise.choices}
    require(answer.choice_id is None or answer.choice_id in choices, 'Unknown choice')
    raw = answer.raw_text if answer.kind == 'text' else choices[answer.choice_id] if answer.kind == 'choice' else ''
    surface = normalize_answer(raw, key.normalization_policy)[0]
    require(diagnosis.normalized_answer == surface, 'Diagnosis does not describe the submitted surface')
    if diagnosis.scoreable and diagnosis.outcome == 'correct' and diagnosis.evidence_kind == 'exact_key':
        require(surface in key.accepted_answers, 'Exact-key diagnosis is not an accepted surface')


def validate_lexicon(key: AnswerKey, cells: Mapping[str, FormCell], manifest_hash: str,
                     licensed: Callable[[str, AnswerKey], bool]) -> None:
    """Generation must call this with a pinned lexicon and contextual licensing rules.

    A dictionary lookup alone is intentionally insufficient for contextual correctness.
    Storage checks hashes and revisions, never impersonates the linguistic validator.
    """
    require(key.dictionary_manifest_sha256 == manifest_hash, 'Lexicon manifest changed')
    for constraint in key.tested_constraints:
        for cell_id in constraint.expected_cells:
            require(cell_id in cells, 'Expected cell absent from pinned lexicon')
            cell = cells[cell_id]
            require(cell.lemma_id in constraint.lookup_lemma_ids, 'Expected cell belongs to another lemma')
            require(all(name == 'licensed_form' or getattr(cell.morph, name) == getattr(constraint.expected_morph, name)
                        for name in constraint.assessed_feature_names), 'Expected cell contradicts assessed morphology')
    require(all(cid in cells for cid in key.accepted_cell_ids), 'Accepted cell absent from lexicon')
    require(all(licensed(surface, key) for surface in key.accepted_answers), 'Accepted answer lacks contextual license')
