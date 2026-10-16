"""Cross-record checks that require immutable external records, not JSON alone."""
from collections.abc import Callable, Mapping

from delearn.domain.contracts import (AnswerKey, Exercise, FormCell, TaskBankItem, require)
from delearn.repro import digest


def contract_hash(key: AnswerKey) -> str:
    return digest(key.model_dump(mode='json', exclude={'contract_sha256'}))


def template_hash(exercise: Exercise) -> str:
    return digest(exercise.model_dump(mode='json', exclude={'presentation_id', 'expires_at_ms'}))


def validate_pair(exercise: Exercise, item: TaskBankItem) -> None:
    key = item.answer_key
    require(exercise.exercise_id == item.item_id and exercise.revision == item.revision, 'Exercise/item revision mismatch')
    require(key.masked_sentence() == exercise.sentence_with_marker, 'Mask does not reconstruct public sentence')
    instructions = {'noun_gender': 'fill_gender', 'prep_case': 'fill_case', 'perfekt_aux': 'fill_perfekt_aux',
                    'partizip_ii': 'fill_participle', 'praeteritum_strong': 'fill_preterite',
                    'praesens_form': 'fill_present', 'passive_aux': 'fill_process_passive_aux'}
    require(exercise.instruction_code == instructions[item.target_skill], 'Public instruction differs from tested skill')
    require(exercise.target_lemma in {u.lemma for u in key.target_units}, 'Public lexical host differs from target unit')
    require(contract_hash(key) == key.contract_sha256, 'Key contract hash mismatch')
    require(template_hash(exercise) == item.exercise_template_sha256, 'Public template hash mismatch')
    if exercise.format == 'multiple_choice':
        choices = {c.choice_id: c.text for c in exercise.choices}
        accepted = {cid for cid, text in choices.items() if text in key.accepted_answers}
        require(len(accepted) == 1, 'MC requires exactly one accepted choice')
        require({d.choice_id for d in key.distractors} == set(choices) - accepted, 'Every incorrect choice needs a certificate')
        require(len(key.distractors) == len(choices) - 1, 'Duplicate distractor certificates')
        require(all(choices[d.choice_id] == d.surface for d in key.distractors), 'Distractor surface differs from public choice')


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
            require(all(getattr(cell.morph, name) == getattr(constraint.expected_morph, name)
                        for name in constraint.assessed_feature_names), 'Expected cell contradicts assessed morphology')
    require(all(cid in cells for cid in key.accepted_cell_ids), 'Accepted cell absent from lexicon')
    require(all(licensed(surface, key) for surface in key.accepted_answers), 'Accepted answer lacks contextual license')
