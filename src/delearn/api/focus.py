"""Explicit catalog aliases with a visible remainder for unsupported requests."""

import re

from delearn.api.models import SKILL_LABELS


SKILL_ALIASES = {
    "noun_gender": ("Genus", "noun gender", "рід іменника"),
    "prep_case": ("Präpositionen", "prepositional case", "прийменники"),
    "perfekt_aux": ("Perfekt Hilfsverb", "perfect auxiliary"),
    "partizip_ii": ("Partizip II", "past participle", "дієприкметник II"),
    "praeteritum_strong": ("Präteritum", "strong preterite"),
    "praesens_form": ("Präsens", "present tense", "теперішній час"),
    "passive_aux": ("Passiv", "passive", "пасив", "пасивний стан"),
}
TOPIC_ALIASES = {
    "general": "general", "appointments": "appointments",
    "arzt": "appointments", "termine": "appointments", "зустрічі": "appointments",
    "work": "work", "jobcenter": "work", "arbeit": "work", "робота": "work",
    "housing": "housing", "wohnen": "housing", "житло": "housing",
    "shopping": "shopping", "einkaufen": "shopping", "покупки": "shopping",
    "travel": "travel", "reisen": "travel", "подорож": "travel", "подорожі": "travel",
    "authorities": "authorities", "ämter und behörden": "authorities",
    "ämter": "authorities", "behörden": "authorities", "bürgeramt": "authorities",
    "органи влади": "authorities", "державні установи": "authorities",
    "health": "health", "gesundheit": "health", "здоров’я": "health",
    "здоров'я": "health", "здоровʼя": "health", "лікарня": "health",
    "job_search": "job_search", "arbeitssuche": "job_search", "пошук роботи": "job_search",
    "education": "education", "aus- und weiterbildung": "education",
    "освіта та підвищення кваліфікації": "education", "освіта": "education",
    "finance": "finance", "banken und versicherungen": "finance",
    "банки та страхування": "finance", "фінанси": "finance",
    "children": "children", "betreuung und ausbildung der kinder": "children",
    "догляд та освіта дітей": "children", "догляд і навчання дітей": "children", "діти": "children",
    "media": "media", "mediennutzung": "media", "використання медіа": "media", "медіа": "media",
    "lessons": "lessons", "unterricht": "lessons", "заняття": "lessons", "уроки": "lessons",
    "mobility": "mobility", "mobilität": "mobility", "мобільність": "mobility", "транспорт": "mobility",
}


def parse_focus(text):
    aliases = {
        alias.casefold(): ("skills", skill)
        for skill, names in SKILL_ALIASES.items()
        for alias in (skill, SKILL_LABELS[skill], *names)
    }
    aliases.update({alias: ("topics", topic) for alias, topic in TOPIC_ALIASES.items()})
    pattern = re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(alias) for alias in sorted(aliases, key=len, reverse=True)) + r")(?!\w)",
        re.IGNORECASE,
    )
    found = {"topics": set(), "skills": set()}

    def recognize(match):
        alias = match.group().casefold()
        # Unicode regex case equivalence can be broader than catalog casefolding
        # (for example dotted I). Such input remains an unsupported fragment.
        if alias not in aliases:
            return match.group()
        kind, value = aliases[alias]
        found[kind].add(value)
        return " "

    remainder = pattern.sub(recognize, " ".join(text.split()))
    if any(found.values()):
        # These are request modifiers/connectors, not additional catalog tags.
        remainder = re.sub(r"\b(?:more|mehr|більше|and|und|та|і)\b", " ", remainder, flags=re.IGNORECASE)
    fragments = [part.strip(" .!? ") for part in re.split(r"[,;]+", remainder)]
    fragments = [" ".join(part.split()) for part in fragments if part.strip(" .!? ")]
    return {**{kind: sorted(values) for kind, values in found.items()},
            "unrecognized_fragments": fragments, "unresolved": bool(fragments)}
