"""The single, deterministic credit policy for explicitly assessed evidence."""
from delearn.diagnosis.articles import ARTICLE_LEMMA_ID, feature_observable, resolved_contrasts, resolved_reading
from delearn.domain.contracts import AnswerKey, Constraint, Diagnosis, EvidenceAtom, Exercise, LearnerAnswer, require
from delearn.repro import digest


def assessed_features(constraints: list[Constraint]) -> dict[tuple[str, str], list[str]]:
    """Only observable declared contrasts can support skill evidence."""
    assessed = {}
    for c in constraints:
        contrasts = resolved_contrasts(c)
        reading = resolved_reading(c) if ARTICLE_LEMMA_ID in c.lookup_lemma_ids else c.expected_morph
        for feature in c.assessed_feature_names:
            if feature == 'licensed_form':
                continue
            if ARTICLE_LEMMA_ID in c.lookup_lemma_ids and not feature_observable(reading, feature, contrasts.get(feature)):
                continue
            assessed.setdefault((c.skill, feature), []).append(c.constraint_id)
    return assessed


def credit(answer: LearnerAnswer, diagnosis: Diagnosis, key: AnswerKey, exercise: Exercise) -> list[EvidenceAtom]:
    require(diagnosis.answer_id == answer.answer_id, 'Diagnosis belongs to another answer')
    if diagnosis.outcome == 'invalid_item':
        return []
    require(len(key.target_units) == 1, 'Current credit policy requires exactly one assessed unit')
    unit = key.target_units[0]
    reason = (answer.acceptance.reason_code if answer.acceptance is not None
              and answer.acceptance.reason_code not in {'diagnosis_correct', 'diagnosis_incorrect'}
              else diagnosis.reason_code)
    constraints = {c.constraint_id: c for c in key.tested_constraints}
    for violation in diagnosis.violations:
        require(violation.constraint_id in constraints, 'Violation not assessed by this key')
        c = constraints[violation.constraint_id]
        require(violation.skill == c.skill and violation.expected == c.expected_morph and violation.expected_cell_ids == c.expected_cells, 'Violation differs from frozen constraint')
    if answer.kind == 'dont_know':
        require(not diagnosis.skill_scoreable, 'Do-not-know cannot assert a grammatical diagnosis')
        unit_outcome, weight = 'failure', 1.0
    elif (answer.acceptance is not None and answer.acceptance.outcome != 'not_accepted') or (diagnosis.unit_scoreable and diagnosis.outcome == 'correct'):
        unit_outcome = 'success'
        weight = 1.0 if exercise.format == 'type_form' else 1.0 - 1.0 / len(exercise.choices)
    elif answer.acceptance is not None or (diagnosis.unit_scoreable and diagnosis.outcome == 'incorrect'):
        unit_outcome, weight = 'failure', 1.0
    else:
        unit_outcome, weight = 'neutral', 0.0
    atoms = [EvidenceAtom(atom_id=digest([answer.answer_id, unit.unit_id, 'unit']), unit_id=unit.unit_id,
                          skill=None, outcome=unit_outcome, weight=weight, constraint_ids=sorted(constraints),
                          reason_code=reason,
                          assessment_id=sorted(constraints)[0], assessed_atom_name='unit_recall')]
    if diagnosis.evidence_kind == 'explicit_dont_know':
        return atoms
    # One atom per skill/feature, so multi-feature failures never invent blame.
    assessed = assessed_features(key.tested_constraints)
    violated = set()
    if unit_outcome == 'failure' and answer.kind != 'dont_know':
        for v in diagnosis.violations:
            c = constraints[v.constraint_id]
            if diagnosis.method_version in {'paradigm_sets_v1', 'paradigm_sets_v2'}:
                names = list(v.certain_features)
                require(v.skill in diagnosis.certain_skills, 'Failure requires a certified skill')
                if v.approved_expected_history_targets:
                    require(v.rule_sha256 is not None and v.rule_id is not None and v.violated_assessment_names == ['licensed_form']
                            and c.skill == 'partizip_ii' and c.expected_morph.verb_form == 'Part', 'Unapproved rule history mapping')
                    names.append('verb_form')
            else:
                names = v.assessed_feature_names or (c.assessed_feature_names if len(c.assessed_feature_names) == 1 else [])
                require(bool(names), 'Unique failure must identify assessed features')
            require(set(names) <= set(c.assessed_feature_names), 'Failure outside assessed features')
            violated.update((v.skill, name) for name in names
                            if v.constraint_id in assessed.get((v.skill, name), []))
        for skill in diagnosis.certain_skills:
            if not any(s == skill for s, _ in violated):
                supporting = [c for c in constraints.values() if c.skill == skill]
                # Skill-only incompatibility cannot restore filtered feature blame.
                if any(c.constraint_id not in assessed.get((skill, feature), [])
                       for c in supporting for feature in c.assessed_feature_names if feature != 'licensed_form'):
                    continue
                ids = [c.constraint_id for c in supporting]
                atoms.append(EvidenceAtom(atom_id=digest([answer.answer_id, unit.unit_id, skill, 'skill']),
                                          unit_id=unit.unit_id, skill=skill, outcome='failure', weight=1.0,
                                          constraint_ids=ids, reason_code=reason,
                                          assessment_id=ids[0], assessed_atom_name='skill_incompatibility'))
    for (skill, feature), ids in sorted(assessed.items()):
        outcome = 'success' if unit_outcome == 'success' else 'failure' if (skill, feature) in violated else 'neutral'
        atoms.append(EvidenceAtom(atom_id=digest([answer.answer_id, unit.unit_id, skill, feature]), unit_id=unit.unit_id,
                                  skill=skill, outcome=outcome, weight=weight if outcome != 'neutral' else 0.0,
                                  constraint_ids=ids, reason_code=reason, assessed_feature_names=[feature],
                                  assessment_id=ids[0], assessed_atom_name=feature))
    return atoms
