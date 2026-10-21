"""Ukrainian templates quote frozen constraints and exact saved rule artifacts."""

from delearn.api.models import OUTCOMES, SKILL_LABELS
from delearn.domain.contracts import require

FEATURES = {
    "case": "відмінок",
    "gender": "рід",
    "number": "число",
    "person": "особа",
    "tense": "час",
    "mood": "спосіб",
    "verb_form": "форма дієслова",
    "auxiliary": "допоміжне дієслово",
    "separable": "відокремлюваність",
    "licensed_form": "форма слова",
}
VALUES = {
    "Nom": "називний",
    "Acc": "знахідний",
    "Dat": "давальний",
    "Gen": "родовий",
    "Masc": "чоловічий",
    "Fem": "жіночий",
    "Neut": "середній",
    "Sing": "однина",
    "Plur": "множина",
    "Pres": "Präsens",
    "Past": "Präteritum",
    "Part": "Partizip II",
    "Inf": "інфінітив",
    "Fin": "особова форма",
    1: "1-ша особа",
    2: "2-га особа",
    3: "3-тя особа",
    "Ind": "дійсний спосіб",
    "Sub": "кон'юнктив (Konjunktiv)",
    "Imp": "наказовий спосіб",
}
RULES = {
    "weak_past_regularization": "неправильне дієслово відмінювано за слабким зразком",
    "participle_affix": "хибно утворено форму Partizip II",
    "present_ending": "хибно утворено форму Präsens",
}


def feature_value(value):
    return "так" if value is True else "ні" if value is False else str(VALUES.get(value, value))


def feedback_features(key, diagnosis):
    """Project only certified disagreements and positively supported agreements."""
    features = []
    for constraint in key.tested_constraints:
        observations = []
        if (
            diagnosis.outcome == "incorrect"
            and diagnosis.evidence_kind in {"dictionary", "distractor_tag"}
            and diagnosis.enumeration_status == "enumerated"
        ):
            # Dictionary violations save every viable reading for this constraint.
            observations = [
                morph
                for violation in diagnosis.violations
                if violation.constraint_id == constraint.constraint_id
                for morph in violation.observed_candidates
            ]
        for feature in constraint.assessed_feature_names:
            if feature == "licensed_form":
                continue
            expected = getattr(constraint.expected_morph, feature)
            status = "unknown"
            if feature in diagnosis.certain_features:
                status = "error"
            elif diagnosis.outcome == "correct" or (
                observations
                and all(getattr(morph, feature) == expected for morph in observations)
            ):
                status = "ok"
            features.append(
                {"feature": FEATURES[feature], "expected": feature_value(expected), "status": status}
            )
    return features


def feedback_facts(key, diagnosis, material, acceptance=None):
    outcome = OUTCOMES[diagnosis.outcome]
    note = None
    if acceptance is not None:
        if acceptance.outcome == 'accepted_with_note':
            outcome = 'Зараховано з приміткою.'
            note = 'Правильне написання: ' + acceptance.proper_spelling
        elif acceptance.reason_code in {'answer_mismatch', 'noun_case'}:
            outcome = 'Не зараховано. Правильна відповідь: ' + key.canonical_answer + '.'
            note = ('Іменники пишуться з великої літери' if acceptance.reason_code == 'noun_case' else
                    'Яку саме ознаку порушено, визначити не вдалося; навичку не змінено.')
    facts = [
        {"fact_id": "outcome", "statement": outcome},
        {
            "fact_id": "key",
            "statement": "Очікувана форма: «" + key.canonical_answer + "».",
        },
        {
            "fact_id": "target",
            "statement": "Навичка в завданні: "
            + SKILL_LABELS[key.tested_constraints[0].skill]
            + ".",
        },
    ]
    if note is not None:
        facts.append({'fact_id': 'acceptance', 'statement': note})
    for index, constraint in enumerate(key.tested_constraints):
        expected = []
        dictionary_form = False
        for feature in constraint.assessed_feature_names:
            if feature == "licensed_form":
                # The expected form itself is already stated by the "key" fact.
                dictionary_form = True
                continue
            value = getattr(constraint.expected_morph, feature)
            if value is not None:
                expected.append(
                    FEATURES[feature]
                    + " — "
                    + feature_value(value)
                )
        if expected or dictionary_form:
            facts.append(
                {
                    "fact_id": "constraint-" + str(index),
                    "statement": (
                        "Очікувані граматичні ознаки: " + "; ".join(expected) + "."
                        if expected
                        else "Форма має збігатися зі словниковою."
                    ),
                    "constraint_id": constraint.constraint_id,
                    "source_cell_ids": constraint.expected_cells,
                    "sources": [
                        s.model_dump(mode="json") for s in constraint.evidence_sources
                    ],
                }
            )
    if diagnosis.certain_features:
        facts.append(
            {
                "fact_id": "certain",
                "statement": "Відповідь розходиться з очікуваною за ознаками: "
                + ", ".join(FEATURES[f] for f in diagnosis.certain_features)
                + ".",
            }
        )
    rules = {rule.rule_id: rule for rule in material.rules.rules}
    for index, violation in enumerate(diagnosis.violations):
        if violation.rule_id is None:
            continue
        rule = rules.get(violation.rule_id)
        require(
            rule is not None and rule.sha256 == violation.rule_sha256,
            "Explanation rule differs from saved diagnosis",
        )
        facts.append(
            {
                "fact_id": "rule-" + str(index),
                "statement": "Схоже, що "
                + RULES[rule.transformation]
                + ": «"
                + rule.malformed_surface
                + "» замість «"
                + rule.source_surface
                + "». Це підказка лише для цієї форми, а не перевірка правопису загалом.",
                "rule_id": rule.rule_id,
                "rule_sha256": rule.sha256,
                "source_cell_ids": violation.source_cells,
                "sources": [s.model_dump(mode="json") for s in rule.sources],
            }
        )
    return " ".join(f["statement"] for f in facts), facts
