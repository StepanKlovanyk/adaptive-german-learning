"""The single, deterministic credit policy for explicitly assessed evidence."""
from delearn.domain.contracts import AnswerKey, Diagnosis, EvidenceAtom, Exercise, LearnerAnswer, require
from delearn.repro import digest


def credit(answer: LearnerAnswer, diagnosis: Diagnosis, key: AnswerKey, exercise: Exercise) -> list[EvidenceAtom]:
    require(diagnosis.answer_id == answer.answer_id, 'Diagnosis belongs to another answer')
    if diagnosis.outcome == 'invalid_item':
        return []
    require(len(key.target_units) == 1, 'Current credit policy requires exactly one assessed unit')
    unit = key.target_units[0]
    constraints = {c.constraint_id: c for c in key.tested_constraints}
    for violation in diagnosis.violations:
        require(violation.constraint_id in constraints, 'Violation not assessed by this key')
        c = constraints[violation.constraint_id]
        require(violation.skill == c.skill and violation.expected == c.expected_morph and violation.expected_cell_ids == c.expected_cells, 'Violation differs from frozen constraint')
    if answer.kind == 'dont_know':
        require(not diagnosis.scoreable, 'Do-not-know cannot assert a grammatical diagnosis')
        unit_outcome, weight = 'failure', 1.0
    elif diagnosis.scoreable and diagnosis.outcome == 'correct':
        unit_outcome = 'success'
        weight = 1.0 if exercise.format == 'type_form' else 1.0 - 1.0 / len(exercise.choices)
    elif diagnosis.scoreable and diagnosis.outcome == 'incorrect':
        unit_outcome, weight = 'failure', 1.0
    else:
        unit_outcome, weight = 'neutral', 0.0
    atoms = [EvidenceAtom(atom_id=digest([answer.answer_id, unit.unit_id, 'unit']), unit_id=unit.unit_id,
                          skill=None, outcome=unit_outcome, weight=weight, constraint_ids=sorted(constraints), reason_code=diagnosis.reason_code)]
    # One atom per skill/feature, so multi-feature failures never invent blame.
    assessed = {}
    for c in constraints.values():
        for feature in c.assessed_feature_names:
            assessed.setdefault((c.skill, feature), []).append(c.constraint_id)
    violated = set()
    if unit_outcome == 'failure' and answer.kind != 'dont_know':
        for v in diagnosis.violations:
            c = constraints[v.constraint_id]
            names = v.assessed_feature_names or (c.assessed_feature_names if len(c.assessed_feature_names) == 1 else [])
            require(bool(names) and set(names) <= set(c.assessed_feature_names), 'Unique failure must identify assessed features')
            violated.update((v.skill, name) for name in names)
    for (skill, feature), ids in sorted(assessed.items()):
        outcome = 'success' if unit_outcome == 'success' else 'failure' if (skill, feature) in violated else 'neutral'
        atoms.append(EvidenceAtom(atom_id=digest([answer.answer_id, unit.unit_id, skill, feature]), unit_id=unit.unit_id,
                                  skill=skill, outcome=outcome, weight=weight if outcome != 'neutral' else 0.0,
                                  constraint_ids=ids, reason_code=diagnosis.reason_code, assessed_feature_names=[feature]))
    return atoms
