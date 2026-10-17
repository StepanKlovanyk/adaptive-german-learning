"""Deterministic slot diagnosis over all viable dictionary analyses."""
from __future__ import annotations

from delearn.domain.boundaries import contract_hash
from delearn.domain.contracts import (AnswerKey, Constraint, Diagnosis, Exercise,
                                      FormCell, LearnerAnswer, Morph, Violation, require)
from delearn.domain.normalization import check_collisions, normalize_answer
from delearn.diagnosis.resources import FrozenLexicon
from delearn.diagnosis.rules import RuleBook, approved_rules
from delearn.repro import digest

METHOD_VERSION = 'paradigm_sets_v2'
POLICY_SHA256 = digest({'method': METHOD_VERSION, 'consensus': 'all_viable_intersection',
                        'negative': 'enumeration_required', 'unresolved': 'abstain',
                        'grammar': 'separate_axis',
                        'case_candidates': 'exact_first_scoped_lowercase_retrieval_abstention_only'})


def minimal_sets(sets: list[set[str]]) -> list[list[str]]:
    family = {frozenset(s) for s in sets if s}
    return [sorted(s) for s in sorted(family, key=lambda s: tuple(sorted(s)))
            if not any(t < s for t in family)]


def hard_status(cell: FormCell, constraint: Constraint) -> str:
    hard = constraint.hard_context_morph
    if hard is None:
        return 'satisfied'
    unknown = False
    for name, expected in hard.model_dump().items():
        if name == 'pos' or expected is None:
            continue
        observed = getattr(cell.morph, name)
        if observed is None:
            unknown = True
        elif observed != expected:
            return 'contradicted'
    return 'unknown' if unknown else 'satisfied'


def compare(cell: FormCell, constraint: Constraint) -> tuple[set[str], bool]:
    """Individually supported assessed contradictions, and affirmative license."""
    if cell.lemma_id not in constraint.lookup_lemma_ids or not cell.sources:
        return set(), False
    contradicted = set()
    affirmative = hard_status(cell, constraint) == 'satisfied' and cell.morph.pos == constraint.expected_morph.pos
    for name, expected in constraint.expected_morph.model_dump().items():
        if name == 'pos' or expected is None:
            continue
        observed = getattr(cell.morph, name)
        if observed != expected:
            affirmative = False
            if observed is not None and name in constraint.assessed_feature_names:
                contradicted.add(name)
    return contradicted, affirmative


def validate_key(key: AnswerKey, lexicon: FrozenLexicon) -> None:
    """Validate every accepted joint variant; fail closed before exact-key use."""
    require(contract_hash(key) == key.contract_sha256, 'Key contract hash mismatch')
    require(key.dictionary_manifest_sha256 == lexicon.manifest_sha256, 'Dictionary manifest changed')
    require(len(key.target_units) == 1, 'Initial bank requires one target unit')
    check_collisions(key.accepted_answers, key.normalization_policy)
    expected_ids = set()
    for c in key.tested_constraints:
        license = lexicon.license(c, digest(key.masked_sentence()))
        for cid in license.grammatical_alternative_cell_ids:
            alternative = lexicon.cell(cid)
            require(alternative.lemma_id in c.lookup_lemma_ids and bool(alternative.sources), 'Unsourced grammatical alternative')
            require(all(getattr(alternative.morph, name) == value for name, value in c.expected_morph.model_dump().items()
                        if name not in c.assessed_feature_names and value is not None), 'Grammatical alternative violates fixed context')
        expected_ids.update(c.expected_cells)
        for cid in c.expected_cells:
            require(compare(lexicon.cell(cid), c)[1], 'Expected cell lacks joint construction license')
    require(set(key.accepted_cell_ids) == expected_ids, 'Accepted/expected cell inventory differs')
    cells = [lexicon.cell(cid) for cid in key.accepted_cell_ids]
    check_collisions(sorted({c.surface for c in cells}), key.normalization_policy)
    for cell in cells:
        require(all(compare(cell, c)[1] for c in key.tested_constraints), 'Accepted cell violates joint assessed tuple')
        require(normalize_answer(cell.surface, key.normalization_policy)[0] in key.accepted_answers, 'Accepted cell has no accepted surface')
    for surface in key.accepted_answers:
        require(any(normalize_answer(c.surface, key.normalization_policy)[0] == surface for c in cells), 'Accepted surface lacks a dictionary-built cell')


def _base(key: AnswerKey, answer_id: str, raw: str, lexicon: FrozenLexicon) -> dict:
    normalized, offsets = normalize_answer(raw, key.normalization_policy)
    return dict(diagnosis_id=digest([answer_id, key.contract_sha256, raw, METHOD_VERSION]),
                answer_id=answer_id, method_version=METHOD_VERSION,
                resource_manifest_sha256=lexicon.manifest_sha256,
                normalized_answer=normalized, raw_answer=raw, raw_to_normalized_offsets=offsets,
                outcome='unknown', task_compatibility='undetermined', grammaticality='undetermined',
                candidate_cell_ids=[], violations=[], evidence_kind='abstention',
                advisory_llm_call_id=None, unit_scoreable=False, skill_scoreable=False,
                reason_code='no_supported_analysis',
                hard_filter_fact_ids=[f for c in key.tested_constraints for f in c.hard_context_source_ids],
                assessed_comparison_ids=[c.constraint_id + ':' + f for c in key.tested_constraints for f in c.assessed_feature_names],
                normalization_policy_sha256=key.normalization_policy_sha256)


def _correct(base: dict, evidence: str, cells: list[str]) -> Diagnosis:
    # A correct slot does not certify the grammar of the complete sentence.
    return Diagnosis(**{**base, 'outcome': 'correct', 'task_compatibility': 'compatible',
                       'candidate_cell_ids': cells, 'evidence_kind': evidence,
                       'unit_scoreable': True, 'skill_scoreable': True, 'reason_code': evidence})


def diagnose_text(key: AnswerKey, raw: str, lexicon: FrozenLexicon, *,
                  answer_id: str = 'surface-check', rules: RuleBook | None = None) -> Diagnosis:
    """Stable generation/evaluation boundary; no parser, model or network calls."""
    require(isinstance(raw, str) and len(raw) <= 256, 'Answer surface exceeds slot boundary')
    validate_key(key, lexicon)
    rules = rules if rules is not None else approved_rules(lexicon)
    base = _base(key, answer_id, raw, lexicon)
    surface = base['normalized_answer']
    # Even partial enumeration permits positively sourced exact key acceptance.
    if surface in key.accepted_answers:
        return _correct(base, 'exact_key', key.accepted_cell_ids)
    constraints = key.tested_constraints
    scope = sorted({lemma for c in constraints for lemma in c.lookup_lemma_ids})
    require(len({c.construction for c in constraints}) == 1, 'Conflicting slot constructions')
    lookup = lexicon.lookup(surface, scope, constraints[0].construction, key.normalization_policy)
    base.update(coverage_certificate_sha256=lookup.coverage_certificate_sha256,
                enumeration_status=lookup.enumeration_status)
    if not lookup.cells:
        case_cells = lexicon.case_candidates(surface, scope, key.normalization_policy)
        if case_cells:
            # Lexical retrieval is not answer normalization. Preserve the raw
            # spelling, offsets and exact lookup/coverage contract; neither a
            # matching tuple nor a contextual alternative licenses its case.
            base['candidate_cell_ids'] = [c.cell_id for c in case_cells]
            return Diagnosis(**{**base, 'reason_code': 'case_variant_analysis_only'})
    cells = [cell for cell in lookup.cells if all(hard_status(cell, c) != 'contradicted' for c in constraints)]
    base['candidate_cell_ids'] = [c.cell_id for c in cells]
    comparisons = [[compare(cell, c) for c in constraints] for cell in cells]
    for cell, row in zip(cells, comparisons):
        if all(affirmative for _, affirmative in row):
            return _correct(base, 'licensed_variant', [cell.cell_id])
    atom_sets = [{c.constraint_id + ':' + f for c, (features, _) in zip(constraints, row) for f in features}
                 for row in comparisons]
    base['analysis_sets'] = [sorted(s) for s in atom_sets]
    base['minimal_violation_sets'] = minimal_sets(atom_sets)
    # An empty contradiction family entry can still have unknown required facts.
    if any(not s for s in atom_sets):
        return Diagnosis(**{**base, 'reason_code': 'incomplete_dictionary_evidence'})
    if cells and lookup.enumeration_status != 'enumerated':
        return Diagnosis(**{**base, 'reason_code': 'incomplete_lookup_enumeration'})
    if cells:
        skills = [{c.skill for c, (features, _) in zip(constraints, row) if features} for row in comparisons]
        certain_skills = set.intersection(*skills)
        features = [{f for c, (fs, _) in zip(constraints, row) for f in fs} for row in comparisons]
        certain_features = set.intersection(*features)
        if not certain_skills:
            return Diagnosis(**{**base, 'outcome': 'ambiguous', 'reason_code': 'competing_violation_sets'})
        violations = []
        for index, c in enumerate(constraints):
            local = set.intersection(*(row[index][0] for row in comparisons))
            if c.skill not in certain_skills:
                continue
            violations.append(Violation(
                constraint_id=c.constraint_id, skill=c.skill, expected_cell_ids=c.expected_cells,
                candidate_cell_ids=[cell.cell_id for cell in cells], expected=c.expected_morph,
                observed_candidates=[cell.morph for cell in cells], rule_id=None, certainty='unique',
                explanation_fact_codes=['assessed_skill_incompatibility'],
                assessed_feature_names=sorted(local), certain_features=sorted(local),
                certain_skills=[c.skill], violated_assessment_names=sorted(local)))
        # Only a sourced contextual alternative certifies valid-other-construction.
        alternatives = set.intersection(*(set(lexicon.license(c).grammatical_alternative_cell_ids) for c in constraints))
        grammar = 'valid' if any(cell.cell_id in alternatives for cell in cells) else 'undetermined'
        return Diagnosis(**{**base, 'outcome': 'incorrect', 'task_compatibility': 'incompatible',
                            'grammaticality': grammar, 'violations': violations, 'evidence_kind': 'dictionary',
                            'unit_scoreable': True, 'skill_scoreable': True,
                            'certain_features': sorted(certain_features), 'certain_skills': sorted(certain_skills),
                            'reason_code': 'certain_assessed_incompatibility'})
    if lookup.cells:
        return Diagnosis(**{**base, 'reason_code': 'only_unassessed_context_mismatches'})
    # A scoped approved rule can establish only its explicit malformed-form atom,
    # independently of exhaustive dictionary absence. Never override a viable cell.
    matches = [(c, rule) for c in constraints if 'licensed_form' in c.assessed_feature_names
               for rule in rules.matches(surface, c.target_lemma_id, c.skill, lexicon)]
    supported_diagnoses = {(c.constraint_id, c.skill, rule.supported_atom) for c, rule in matches}
    if len(supported_diagnoses) == 1:
        # Corroborating rules do not create an artificial ambiguity. Persist one
        # deterministic supporting artifact; certificates bind the full rulebook.
        c, rule = min(matches, key=lambda pair: pair[1].rule_id)
        violation = Violation(constraint_id=c.constraint_id, skill=c.skill, expected_cell_ids=c.expected_cells,
                              candidate_cell_ids=[], expected=c.expected_morph, observed_candidates=[],
                              rule_id=rule.rule_id, certainty='unique', explanation_fact_codes=['malformed_licensed_form'],
                              certain_features=[], certain_skills=[c.skill], violated_assessment_names=['licensed_form'],
                              source_cells=rule.source_cell_ids, rule_sha256=rule.sha256,
                              approved_expected_history_targets=rule.approved_expected_history_targets)
        return Diagnosis(**{**base, 'outcome': 'incorrect', 'task_compatibility': 'incompatible',
                            'grammaticality': 'invalid', 'violations': [violation], 'evidence_kind': 'error_rule',
                            'certain_skills': [c.skill], 'unit_scoreable': True,
                            'skill_scoreable': True, 'reason_code': 'approved_malformed_form'})
    return Diagnosis(**{**base, 'outcome': 'ambiguous' if len(supported_diagnoses) > 1 else 'unknown',
                        'reason_code': 'competing_error_rules' if len(supported_diagnoses) > 1 else 'no_supported_analysis'})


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
        if exercise.sentence_with_marker != key.masked_sentence() or exercise.target_lemma not in {u.lemma for u in key.target_units}:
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
    from delearn.diagnosis.distractors import verify_certificate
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
