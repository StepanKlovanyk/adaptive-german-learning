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
        require(not diagnosis.skill_scoreable, 'Do-not-know cannot assert a grammatical diagnosis')
        unit_outcome, weight = 'failure', 1.0
    elif diagnosis.unit_scoreable and diagnosis.outcome == 'correct':
        unit_outcome = 'success'
        weight = 1.0 if exercise.format == 'type_form' else 1.0 - 1.0 / len(exercise.choices)
    elif diagnosis.unit_scoreable and diagnosis.outcome == 'incorrect':
        unit_outcome, weight = 'failure', 1.0
    else:
        unit_outcome, weight = 'neutral', 0.0
    atoms = [EvidenceAtom(atom_id=digest([answer.answer_id, unit.unit_id, 'unit']), unit_id=unit.unit_id,
                          skill=None, outcome=unit_outcome, weight=weight, constraint_ids=sorted(constraints), reason_code=diagnosis.reason_code,
                          assessment_id=sorted(constraints)[0], assessed_atom_name='unit_recall')]
    if diagnosis.evidence_kind == 'explicit_dont_know':
        return atoms
    # One atom per skill/feature, so multi-feature failures never invent blame.
    assessed = {}
    for c in constraints.values():
        for feature in c.assessed_feature_names:
            if feature != 'licensed_form':
                assessed.setdefault((c.skill, feature), []).append(c.constraint_id)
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
            violated.update((v.skill, name) for name in names)
        for skill in diagnosis.certain_skills:
            if not any(s == skill for s, _ in violated):
                ids = [c.constraint_id for c in constraints.values() if c.skill == skill]
                atoms.append(EvidenceAtom(atom_id=digest([answer.answer_id, unit.unit_id, skill, 'skill']),
                                          unit_id=unit.unit_id, skill=skill, outcome='failure', weight=1.0,
                                          constraint_ids=ids, reason_code=diagnosis.reason_code,
                                          assessment_id=ids[0], assessed_atom_name='skill_incompatibility'))
    for (skill, feature), ids in sorted(assessed.items()):
        outcome = 'success' if unit_outcome == 'success' else 'failure' if (skill, feature) in violated else 'neutral'
        atoms.append(EvidenceAtom(atom_id=digest([answer.answer_id, unit.unit_id, skill, feature]), unit_id=unit.unit_id,
                                  skill=skill, outcome=outcome, weight=weight if outcome != 'neutral' else 0.0,
                                  constraint_ids=ids, reason_code=diagnosis.reason_code, assessed_feature_names=[feature],
                                  assessment_id=ids[0], assessed_atom_name=feature))
    return atoms
