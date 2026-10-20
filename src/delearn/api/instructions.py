"""Public task wording derived from immutable constraints, never answer surfaces."""

from delearn.api.facts import FEATURES, feature_value
from delearn.diagnosis.articles import ARTICLE_LEMMA_ID
from delearn.domain.contracts import AnswerKey, Constraint


def constraint_instruction(constraint: Constraint) -> str:
    morph = constraint.expected_morph
    if constraint.kind in {"noun_gender", "governed_case"}:
        article = (
            "означений артикль"
            if set(constraint.lookup_lemma_ids) == {ARTICLE_LEMMA_ID}
            else "артикль"
        )
        context = "за родом іменника" if constraint.kind == "noun_gender" else "після прийменника"
        base = f"Укажіть {article} {context}."
        # Do not reveal the noun gender or governed case being tested. Other
        # bound nominal features make the requested article slot explicit.
        features = [f for f in ("case", "gender", "number") if f not in constraint.assessed_feature_names]
    elif constraint.kind in {"perfect_auxiliary", "process_passive_auxiliary"}:
        construction = (
            "Perfekt" if constraint.construction == "perfect"
            else "пасиві дії (Vorgangspassiv)"
        )
        base = f"Укажіть допоміжне дієслово в {construction}."
        features = ["tense", "person", "number", "mood"]
    elif morph.verb_form == "Part":
        base = "Уведіть Partizip II."
        features = []
    else:
        base = f"Укажіть форму {feature_value(morph.tense)}." if morph.tense else "Укажіть форму слова."
        features = ["person", "number", "mood"]
    labels = (
        {**FEATURES, "tense": "час допоміжного дієслова"}
        if constraint.kind in {"perfect_auxiliary", "process_passive_auxiliary"}
        else FEATURES
    )
    restrictions = [
        f"{labels[feature]} — {feature_value(getattr(morph, feature))}"
        for feature in features if getattr(morph, feature) is not None
    ]
    return base + (" Умови: " + "; ".join(restrictions) + "." if restrictions else "")


def instruction(key: AnswerKey) -> str:
    return " ".join(dict.fromkeys(constraint_instruction(c) for c in key.tested_constraints))
