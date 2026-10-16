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
    "licensed_form": "ліцензована словникова форма",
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
    "Ind": "індикатив",
    "Sub": "кон'юнктив",
    "Imp": "імператив",
}
RULES = {
    "weak_past_regularization": "застосування слабкого утворення Präteritum до заданого неправильного дієслова",
    "participle_affix": "хибне утворення заданої форми Partizip II",
    "present_ending": "хибне утворення заданої форми Präsens",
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
            "statement": "Завдання перевіряє: "
            + SKILL_LABELS[key.tested_constraints[0].skill]
            + ".",
        },
    ]
    for index, constraint in enumerate(key.tested_constraints):
        expected = []
        for feature in constraint.assessed_feature_names:
            value = (
                key.canonical_answer
                if feature == "licensed_form"
                else getattr(constraint.expected_morph, feature)
            )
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
        if expected:
            facts.append(
                {
                    "fact_id": "constraint-" + str(index),
                    "statement": "У заданій конструкції очікується: "
                    + "; ".join(expected)
                    + ".",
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
                "statement": "Підтверджені суперечності: "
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
                "statement": "Розпізнано "
                + RULES[rule.transformation]
                + ": «"
                + rule.malformed_surface
                + "»; словникова форма — «"
                + rule.source_surface
                + "». Це вузьке правило для заданої парадигми, не загальна перевірка правопису.",
                "rule_id": rule.rule_id,
                "rule_sha256": rule.sha256,
                "source_cell_ids": violation.source_cells,
                "sources": [s.model_dump(mode="json") for s in rule.sources],
            }
        )
    return " ".join(f["statement"] for f in facts), facts
