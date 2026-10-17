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
    "Ind": "дійсний спосіб",
    "Sub": "кон'юнктив (Konjunktiv)",
    "Imp": "наказовий спосіб",
}
RULES = {
    "weak_past_regularization": "неправильне дієслово відмінювано за слабким зразком",
    "participle_affix": "хибно утворено форму Partizip II",
    "present_ending": "хибно утворено форму Präsens",
}


def feedback_facts(key, diagnosis, material):
    facts = [
        {"fact_id": "outcome", "statement": OUTCOMES[diagnosis.outcome]},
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
                    + (
                        "так"
                        if value is True
                        else "ні"
                        if value is False
                        else str(VALUES.get(value, value))
                    )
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
