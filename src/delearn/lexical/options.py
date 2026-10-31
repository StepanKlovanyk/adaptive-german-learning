"""Options of the lexical tasks: how a wrong option is built, and how a certificate proves it wrong.

An option is right (the dictionary key) or wrong by exactly one certain violation, named by its rule. Rules that
build a form write the form from the same inputs the certificate embeds, so ``verify_option`` can rebuild it.
Fewer options than ``MAX_OPTIONS`` exist only where the fact has fewer values.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable

from delearn.domain.contracts import Choice
from delearn.lexical.models import DOMAINS, MAX_OPTIONS, OptionCertificate, preposition_class
from delearn.repro import digest
from delearn.translation.check import normalize_uk

UMLAUT = {"a": "ä", "o": "ö", "u": "ü"}


def _umlaut(word: str) -> str | None:
    """The word with its last a/o/u umlauted, or None without one."""
    for i in range(len(word) - 1, -1, -1):
        if word[i] in UMLAUT:
            return word[:i] + UMLAUT[word[i]] + word[i + 1:]
    return None


def stem(infinitive: str) -> str:
    return infinitive[:-2] if infinitive.endswith("en") else infinitive[:-1] if infinitive.endswith("n") else infinitive


def split_participle(infinitive: str, participle: str) -> tuple[str, str]:
    """(prefix before the participle's ge, the rest of the infinitive); an inseparable verb has no ge to split at."""
    for i in range(len(infinitive) + 1):
        if participle[i:i + 2] == "ge" and infinitive[:i] == participle[:i]:
            return infinitive[:i], infinitive[i:]
    return "", infinitive


def _plural(base: list[str], rule: str) -> str | None:
    (singular,) = base
    last, um = singular[-1], _umlaut(singular)
    return {
        "plural_e": None if last == "e" else singular + "e",
        "plural_en": None if last == "e" else singular + "en",
        "plural_n": singular + "n" if last in "elr" else None,
        "plural_s": singular + "s",
        "plural_er": None if last == "e" else singular + "er",
        "plural_umlaut_e": um + "e" if um and last != "e" else None,
        "plural_umlaut_er": um + "er" if um and last != "e" else None,
        "plural_umlaut": um,
        "plural_nen": singular + "nen" if singular.endswith("in") else None,
        "plural_drop_e_en": singular[:-1] + "en" if last == "e" else None,
        "plural_drop_e_er": singular[:-1] + "er" if last == "e" else None,
    }[rule]


def _participle(base: list[str], rule: str) -> str | None:
    infinitive, key = base
    prefix, rest = split_participle(infinitive, key)
    s = stem(rest)
    return {
        "part2_ge_t": prefix + "ge" + s + "t",
        "part2_ge_ent": prefix + "ge" + rest + "t",
        "part2_ge_en": prefix + "ge" + rest,
        "part2_t": prefix + s + "t",
        "part2_ge_et": prefix + "ge" + s + "et",
        "part2_no_prefix": "ge" + s + "t" if prefix else None,
        "part2_en": prefix + s + "en",
    }[rule]


def _preterite(base: list[str], rule: str) -> str | None:
    infinitive, key = base
    particle = key.split(" ", 1)[1] if " " in key else ""
    s = stem(infinitive[len(particle):])
    tail = " " + particle if particle else ""
    return {
        "praet_te": s + "te" + tail,
        "praet_ete": s + "ete" + tail,
        "praet_ge_t": "ge" + s + "t" + tail,
        "praet_ate": s + "ate" + tail,
        "praet_tte": s + "tte" + tail,
        "praet_t": s + "t" + tail,
    }[rule]


def _present(base: list[str], rule: str) -> str | None:
    """Wrong third-person forms of a stem-changing verb: the stem with another vowel change, or a past-tense ending."""
    infinitive, key = base
    particle = key.split(" ", 1)[1] if " " in key else ""
    s = stem(infinitive[len(particle):])
    tail = " " + particle if particle else ""
    um = _umlaut(s)
    e = s.rfind("e")
    swapped = {"i": s[:e] + "i" + s[e + 1:], "ie": s[:e] + "ie" + s[e + 1:]} if e >= 0 else {}
    form = {
        "praes_t": s + "t",
        "praes_te": s + "te",
        "praes_umlaut_t": None if um is None else um + "t",
        "praes_umlaut_te": None if um is None else um + "te",
        "praes_i_t": None if "i" not in swapped else swapped["i"] + "t",
        "praes_ie_t": None if "ie" not in swapped else swapped["ie"] + "t",
        "praes_i_te": None if "i" not in swapped else swapped["i"] + "te",
        "praes_ie_te": None if "ie" not in swapped else swapped["ie"] + "te",
    }[rule]
    return None if form is None else form + tail


FORM_RULES: dict[str, Callable[[list[str], str], str | None]] = {"plural": _plural, "part2": _participle, "praet": _preterite, "praes": _present}
FORM_ENDINGS = {
    "plural": ("plural_e", "plural_en", "plural_n", "plural_s", "plural_er", "plural_umlaut_e", "plural_umlaut_er", "plural_umlaut",
               "plural_nen", "plural_drop_e_en", "plural_drop_e_er"),
    "part2": ("part2_ge_t", "part2_ge_en", "part2_t", "part2_ge_et", "part2_ge_ent", "part2_no_prefix", "part2_en"),
    "praet": ("praet_te", "praet_ete", "praet_ge_t", "praet_ate", "praet_tte", "praet_t"),
    "praes": ("praes_t", "praes_te", "praes_umlaut_t", "praes_umlaut_te", "praes_i_t", "praes_ie_t", "praes_i_te", "praes_ie_te"),
}


def built_form(fact: str, rule: str, base: list[str]) -> str | None:
    return FORM_RULES[fact](base, rule)


def form_foils(fact: str, base: list[str], key: str, known: set[str], need: int) -> list[tuple[str, str]]:
    """Up to ``need`` (rule, form) pairs of wrong forms: built by rule, never the key or a form the dictionary lists."""
    found: dict[str, str] = {}
    for rule in FORM_ENDINGS[fact]:
        form = built_form(fact, rule, base)
        if form and form != key and form not in known and form not in found.values():
            found[rule] = form
    return list(found.items())[:need]


def choice_id(slot_id: str, sub_id: str | None, fact: str, surface: str) -> str:
    """Neutral and stable: the id says nothing about right or wrong."""
    return "o" + digest([slot_id, sub_id, fact, surface])[:12]


def option(slot_id: str, sub_id: str | None, fact: str, surface: str, *, correct: bool, rule_id: str,
           evidence: dict[str, list[str]], facts_sha256: str) -> OptionCertificate:
    return OptionCertificate(slot_id=slot_id, sub_id=sub_id, choice_id=choice_id(slot_id, sub_id, fact, surface), surface=surface,
                             fact=fact, correct=correct, rule_id=rule_id, evidence=evidence, facts_sha256=facts_sha256)


def shuffled(options: list[OptionCertificate], salt: str) -> list[OptionCertificate]:
    """Deterministic order that does not follow right or wrong."""
    return sorted(options, key=lambda o: digest([salt, o.choice_id]))


def public(options: list[OptionCertificate]) -> list[Choice]:
    return [Choice(choice_id=o.choice_id, text=o.surface) for o in options]


def _one(evidence: dict[str, list[str]], name: str) -> str:
    found = evidence.get(name)
    if found is None or len(found) != 1:
        raise ValueError(f"Option evidence {name!r} needs exactly one value")
    return found[0]


def verify_option(cert: OptionCertificate) -> None:
    """Recompute the certificate from its own evidence; raises on any difference."""
    expected = _one(cert.evidence, "expected")
    if cert.correct:
        if cert.rule_id != "dictionary_key" or cert.surface != expected:
            raise ValueError(f"{cert.surface!r}: a correct option is the dictionary key")
        return
    if cert.surface == expected:
        raise ValueError(f"{cert.surface!r}: a wrong option cannot be the key")
    if cert.rule_id == "closed_domain_foil":
        domain = cert.evidence.get("domain")
        if domain != list(DOMAINS[cert.fact]) or cert.surface not in domain or expected not in domain:
            raise ValueError(f"{cert.surface!r}: not another value of the closed domain")
    elif cert.rule_id in FORM_ENDINGS.get(cert.fact, ()):
        known = set(cert.evidence.get("known_forms", ()))
        if built_form(cert.fact, cert.rule_id, cert.evidence.get("base", [])) != cert.surface or cert.surface in known or expected not in known:
            raise ValueError(f"{cert.surface!r}: not the form {cert.rule_id} builds, or a form the dictionary lists")
    elif cert.rule_id == "preposition_foil":
        reading = _one(cert.evidence, "class")
        if (cert.surface not in cert.evidence.get("not_accepted", ()) or cert.evidence.get("provenance") != ["ai"] or len(cert.evidence.get("judge", ())) != 1
                or preposition_class(cert.surface) != reading or preposition_class(expected) != reading):
            raise ValueError(f"{cert.surface!r}: not a listed wrong preposition of the key's class")
    elif cert.rule_id == "meaning_foil":
        target = {normalize_uk(t) for t in cert.evidence.get("target_translations", ())}
        other = {normalize_uk(t) for t in cert.evidence.get("option_translations", ())}
        if (not target or not other or target & other or cert.evidence.get("option_lemma") != [cert.surface]
                or _one(cert.evidence, "pos") != _one(cert.evidence, "target_pos")):
            raise ValueError(f"{cert.surface!r}: translations are empty, shared, or of another part of speech")
    else:
        raise ValueError(f"Unknown option rule {cert.rule_id!r}")


def composition_problems(options: list[OptionCertificate]) -> list[str]:
    """Rule violations of one option list (the options of one slot or sub-choice)."""
    if not options:
        return ["no options"]
    fact = options[0].fact
    problems = []
    if {o.fact for o in options} != {fact}:
        problems.append("options of different facts")
    if Counter(o.correct for o in options)[True] != 1:
        problems.append("exactly one correct option required")
    if len({o.surface for o in options}) != len(options):
        problems.append("duplicate option surfaces")
    if len({tuple(o.evidence.get("expected", ())) for o in options}) != 1:
        problems.append("options disagree on the key")
    wanted = len(DOMAINS[fact]) if fact in DOMAINS else MAX_OPTIONS
    if len(options) != wanted:
        problems.append(f"{fact} needs {wanted} options, has {len(options)}")
    for o in options:
        try:
            verify_option(o)
        except ValueError as error:
            problems.append(str(error))
    return problems
