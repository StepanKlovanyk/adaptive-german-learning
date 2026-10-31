"""Balance report of a grammar bank against the quota file ``data/bank-quotas.json``.

``measure`` turns a list of bank entries into flat, named numbers; ``evaluate`` compares them with the rules of the
quota file; ``report`` never fails and runs on any bank; ``gate`` raises when a gating rule is violated and is meant for
the balanced bank files and the build profile that produces them, not for the older packaged banks.

A rule has a mode. ``gate`` (the default) fails the gate. ``known_gap`` is a plan threshold the bank does not meet yet:
it is measured and shown with its number on every run but never fails the gate. ``report`` only shows a number.
Served balance (what a learner was actually asked) is read from an app database or a simulation result by
``bank_served`` and added to the same metrics, so the same rules and the same output apply to it.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

from delearn.api.models import BankBundle, BankEntry
from delearn.app_setup.bank_diversity import _ngrams, _words
from delearn.app_setup.bank_passive import valid_passive_choices
from delearn.app_setup.bank_rekey import ARTICLE, preposition_of
from delearn.domain.contracts import require

GRAMMAR_SKILLS = ("noun_gender", "partizip_ii", "passive_aux", "perfekt_aux", "praesens_form", "praeteritum_strong", "prep_case")
VERB_SKILLS = ("partizip_ii", "passive_aux", "perfekt_aux", "praesens_form", "praeteritum_strong")
TATOEBA = re.compile(r"Tatoeba sentence (\d+) by (\S+)")
MODES = ("gate", "known_gap", "report")
PARTIZIP_CLASSES = ("ge-t", "ge-en", "no-ge", "separable")
PERSONS = ("1sg", "2sg", "3sg", "1pl", "2pl", "3pl")


@dataclass(frozen=True)
class Result:
    metric: str
    value: float | None
    minimum: float | None
    maximum: float | None
    ok: bool
    note: str = ""
    mode: str = "gate"

    def line(self) -> str:
        shown = "n/a" if self.value is None else (f"{self.value:.3f}" if isinstance(self.value, float) else str(self.value))
        bounds = " ".join(x for x in (f">= {self.minimum}" if self.minimum is not None else "",
                                      f"<= {self.maximum}" if self.maximum is not None else "") if x)
        tag = "info" if self.mode == "report" else ("ok  " if self.ok else "GAP " if self.mode == "known_gap" else "FAIL")
        return f"{tag} {self.metric} = {shown} ({bounds})"


class QuotaViolation(ValueError):
    """The bank breaks the quotas named in ``failures``."""

    def __init__(self, failures: list[Result]):
        self.failures = failures
        super().__init__("Bank quotas violated: " + "; ".join(f.line() for f in failures))


def load_quotas(path: Path | None = None) -> dict:
    source = path.read_text(encoding="utf-8") if path else files("delearn").joinpath("data/bank-quotas.json").read_text(encoding="utf-8")
    quotas = json.loads(source)
    for rule in quotas["rules"]:
        require("metric" in rule and rule.get("mode", "gate") in MODES, "A quota rule needs a metric and a known mode")
        require(rule.get("mode", "gate") == "report" or "min" in rule or "max" in rule, "A gating quota rule needs a bound")
        require(rule.get("mode", "gate") != "known_gap" or rule.get("note"), "A known gap names its reason")
    return quotas


def _share(counter: Counter, total: int) -> float | None:
    return counter.most_common(1)[0][1] / total if total else None


def _constraint(entry: BankEntry):
    return entry.item.answer_key.tested_constraints[0]


def _tense_class(entry: BankEntry) -> str | None:
    skill = entry.item.target_skill
    if skill == "praesens_form":
        return "praesens"
    if skill in ("perfekt_aux", "partizip_ii"):
        return "perfekt"
    if skill == "praeteritum_strong":
        return "praeteritum"
    if skill == "passive_aux":
        return "passiv" if _constraint(entry).expected_morph.tense in ("Pres", "Past") else None
    return None


def _person(entry: BankEntry) -> str:
    morph = _constraint(entry).expected_morph
    return f"{morph.person}{'sg' if morph.number == 'Sing' else 'pl'}"


def _host(entry: BankEntry) -> str:
    return _constraint(entry).target_lemma_id.split(":", 2)[2]


@lru_cache(maxsize=1)
def separable_lemmas() -> frozenset[str]:
    """Verbs whose dictionary entry lists a finite form with a split-off particle ("gibt ab"), from the packaged facts."""
    from delearn.lexicon.facts import load_facts
    pronouns = {"ich", "du", "er/sie/es", "wir", "ihr", "sie", "man", "es", "er", "sich", "mich", "dich", "uns", "euch"}
    found = set()
    for forms in load_facts().lemmas:
        if forms.pos != "VERB":
            continue
        for form in forms.known_forms:
            words = form.split()
            if len(words) == 2 and words[0].lower() not in pronouns and forms.lemma.startswith(words[1]) and len(words[1]) < len(forms.lemma):
                found.add(forms.lemma)
    return frozenset(found)


@lru_cache(maxsize=1)
def inventory_lemmas() -> frozenset[str]:
    from delearn.lexicon.facts import packaged_text
    return frozenset(x["lemma"] for x in json.loads(packaged_text("lexical-inventory.json"))["lemmas"])


def partizip_class(entry: BankEntry) -> str:
    answer = entry.item.answer_key.canonical_answer.lower()
    if _host(entry) in separable_lemmas():
        return "separable"
    if answer.startswith("ge") and answer.endswith("en"):
        return "ge-en"
    return "ge-t" if answer.startswith("ge") and answer.endswith("t") else "no-ge"


def slot_units(entry: BankEntry) -> list:
    """Every unit the entry asks about: the anchor's, and the slots of a stacked lexical task."""
    units = list(entry.item.answer_key.target_units)
    if entry.composite is not None:
        units += [slot.unit for slot in entry.composite.task.slots]
    return units


def _key_position(entry: BankEntry) -> int | None:
    key = entry.item.answer_key.canonical_answer
    texts = [c.text for c in entry.exercise.choices]
    return texts.index(key) if entry.exercise.format == "multiple_choice" and key in texts else None


def _near_duplicates(grammar: list[BankEntry], rule: dict) -> int:
    five = [_ngrams(_words(e.item.answer_key.canonical_sentence), rule["shingle"]) for e in grammar]
    run = [_ngrams(_words(e.item.answer_key.canonical_sentence), rule["exact_run"]) for e in grammar]
    duplicates = 0
    for i in range(len(grammar)):
        for j in range(i):
            union = five[i] | five[j]
            if run[i] & run[j] or (union and len(five[i] & five[j]) / len(union) >= rule["similarity"]):
                duplicates += 1
    return duplicates


@lru_cache(maxsize=1)
def _government_check():
    from delearn.generation.checks import GovernmentCheck
    return GovernmentCheck()


def government_violations(entries: list[BankEntry]) -> list[tuple[str, list[str], str]]:
    """Entries of a preposition cell whose case the cell decides whose verb governs the preposition: ``(item id, verbs, sentence)``."""
    hits = []
    for e in entries:
        key = e.item.answer_key
        if not key.target_units or ".prep." not in key.target_units[0].unit_id or not key.target_units[0].unit_id.startswith("de:OTHER:"):
            continue
        result = _government_check().evaluate(key)
        if result.result == "fail":
            hits.append((e.item.item_id, [p["verb"] for p in result.evidence["pairs"]], key.canonical_sentence))
    return hits


def measure(entries: list[BankEntry], quotas: dict, models: Mapping[str, str] | None = None) -> dict[str, float | int | None]:
    """Flat metrics of the grammar entries (and of the lexical gender entries) of a bank."""
    models = models or {}
    grammar = [e for e in entries if e.item.target_skill in GRAMMAR_SKILLS]
    n = len(grammar)
    by_skill = {s: [e for e in grammar if e.item.target_skill == s] for s in GRAMMAR_SKILLS}
    m: dict[str, float | int | None] = {"entries": len(entries), "grammar_entries": n}
    for skill, group in by_skill.items():
        m[f"skill.{skill}"] = len(group)
    tensed = Counter(c for c in map(_tense_class, grammar) if c)
    for name in ("praesens", "perfekt", "praeteritum", "passiv"):
        m[f"tense.{name}"] = tensed[name] / sum(tensed.values()) if tensed else None
    for skill, group in by_skill.items():
        m[f"surface_max.{skill}"] = _share(Counter(e.item.answer_key.canonical_answer.lower() for e in group), len(group))
        m[f"lemma_max.{skill}"] = _share(Counter(_constraint(e).target_lemma_id for e in group), len(group))
    m["lemma_max"] = _share(Counter(_constraint(e).target_lemma_id for e in grammar), n)
    perfekt = by_skill["perfekt_aux"]
    m["perfekt_sein"] = (sum(_constraint(e).expected_morph.auxiliary == "sein" for e in perfekt) / len(perfekt)) if perfekt else None
    for skill in ("praesens_form", "perfekt_aux", "praeteritum_strong", "passive_aux"):
        group = by_skill[skill]
        persons = Counter(_person(e) for e in group)
        for label in PERSONS:
            m[f"person.{skill}.{label}"] = persons[label] / len(group) if group else None
        m[f"person_max.{skill}"] = _share(persons, len(group))
    passive = by_skill["passive_aux"]
    for label, test in (("pres", lambda e: _constraint(e).expected_morph.tense == "Pres"), ("past", lambda e: _constraint(e).expected_morph.tense == "Past"),
                        ("sing", lambda e: _constraint(e).expected_morph.number == "Sing"), ("plur", lambda e: _constraint(e).expected_morph.number == "Plur")):
        m[f"passive.{label}"] = sum(map(test, passive)) / len(passive) if passive else None
    gender = Counter(ARTICLE[_constraint(e).expected_morph.gender] for e in by_skill["noun_gender"] if _constraint(e).expected_morph.gender)
    lex = Counter(e.item.answer_key.canonical_answer.lower() for e in entries if e.item.target_skill == "lex_gender")
    for article in ("der", "die", "das"):
        m[f"gender_grammar.{article}"] = gender[article] / sum(gender.values()) if gender else None
        m[f"gender_lex.{article}"] = lex[article] / sum(lex.values()) if lex else None
    preps = Counter(preposition_of(e.item.answer_key) for e in by_skill["prep_case"])
    wechsel, accusative = set(quotas["wechsel_prepositions"]), set(quotas["accusative_prepositions"])
    classes = Counter("Wechsel" if p in wechsel else "Acc" if p in accusative else "Dat" for p in preps.elements())
    n_prep = sum(preps.values())
    m["government.fixed_pairs"] = len(government_violations(by_skill["prep_case"]))
    m["passive.valid_passive_choices"] = sum(bool(valid_passive_choices(e)) for e in by_skill["passive_aux"])
    m["prep.distinct"] = len(preps)
    m["prep.max_share"] = _share(preps, n_prep)
    for name in ("Acc", "Dat", "Wechsel"):
        m[f"prep.class.{name}"] = classes[name] / n_prep if n_prep else None
    # Topic shares divide by the entries, not by the labels, so an entry with two labels counts once in each share.
    declared = quotas["topics"]
    counts = Counter(t for e in grammar for t in e.exercise.topics)
    m["topic_undeclared"] = sum(c for t, c in counts.items() if t not in declared)
    m["topic_min"] = min(counts.get(t, 0) for t in declared) / n if n else None
    m["topic_max"] = max(counts.values()) / n if counts and n else None
    big = [s for s, group in by_skill.items() if len(group) >= 60]
    cells = Counter((s, t) for s in big for e in by_skill[s] for t in e.exercise.topics)
    m["topic_cell_min"] = min((cells.get((s, t), 0) for s in big for t in declared), default=None)
    authors = Counter(a.group(2) for e in grammar if e.item.source_kind == "tatoeba"
                      for text in e.exercise.attribution if (a := TATOEBA.match(text)))
    m["author.tatoeba_max"] = _share(authors, sum(authors.values()))
    generated = [e for e in grammar if e.item.source_kind == "llm"]
    named = Counter(models[e.item.item_id] for e in generated if e.item.item_id in models)
    m["author.model_max"] = _share(named, len(generated)) if generated and sum(named.values()) == len(generated) else None
    lengths = [len(_words(e.item.answer_key.canonical_sentence)) for e in grammar]
    m["length.over_15"], m["length.under_6"] = sum(x > 15 for x in lengths), sum(x < 6 for x in lengths)
    m["near_duplicate.pairs"] = _near_duplicates(grammar, quotas["near_duplicate"])
    # Partizip II classes (share of the Partizip II entries) and the separable share of all verb entries.
    participles = by_skill["partizip_ii"]
    classed = Counter(partizip_class(e) for e in participles)
    for name in PARTIZIP_CLASSES:
        m[f"partizip_class.{name}"] = classed[name] / len(participles) if participles else None
    verbs = [e for e in grammar if e.item.target_skill in VERB_SKILLS]
    m["separable_share"] = sum(_host(e) in separable_lemmas() for e in verbs) / len(verbs) if verbs else None
    # Supply by unit kind over every slot of every entry (the standalone lexical entries and the slots of stacked ones).
    kinds: dict[str, set[str]] = {}
    for entry in entries:
        for unit in slot_units(entry):
            kinds.setdefault(unit.form_id.split(".")[0], set()).add(unit.unit_id)
    for kind, units in kinds.items():
        m[f"unit_kind.{kind}"] = len(units)
    # Report-only aspects.
    keyed = [(len(e.exercise.choices), _key_position(e)) for e in entries if _key_position(e) is not None]
    groups = Counter(k for k, _ in keyed)
    spreads = [max(abs(sum(1 for kk, p in keyed if kk == k and p == i) / total - 1 / k) for i in range(k)) for k, total in groups.items() if total >= 30]
    m["key_position.max_deviation"] = max(spreads) if spreads else None
    wrong = {s: Counter(frozenset(c.text for c in e.exercise.choices) - {e.item.answer_key.canonical_answer}
                        for e in entries if e.item.target_skill == s and e.exercise.format == "multiple_choice")
             for s in {e.item.target_skill for e in entries}}
    reuse = [max(c.values()) / sum(c.values()) for c in wrong.values() if sum(c.values()) >= 20]
    m["distractor_reuse_max"] = max(reuse) if reuse else None
    m["inventory_share"] = sum(_host(e) in inventory_lemmas() for e in grammar) / n if n else None
    formats: dict[str, set[str]] = {}
    for entry in entries:
        formats.setdefault(entry.item.answer_key.target_units[0].unit_id, set()).add(entry.exercise.format)
    m["format.units"] = len(formats)
    m["format.typed_only_share"] = sum(f == {"type_form"} for f in formats.values()) / len(formats) if formats else None
    units = Counter(e.item.answer_key.target_units[0].unit_id for e in grammar)
    for rule in quotas["rules"]:
        if rule["metric"].startswith("cell:"):
            m[rule["metric"]] = units[rule["metric"][5:]]
    return m


def evaluate(metrics: Mapping[str, float | int | None], quotas: dict) -> list[Result]:
    """One result per rule. A metric that cannot be computed fails a rule with a minimum and is n/a for a maximum."""
    results = []
    for rule in quotas["rules"]:
        value, low, high, mode = metrics.get(rule["metric"]), rule.get("min"), rule.get("max"), rule.get("mode", "gate")
        if value is None:
            ok = low is None
        else:
            ok = (low is None or value >= low - 1e-9) and (high is None or value <= high + 1e-9)
        results.append(Result(rule["metric"], value, low, high, ok, rule.get("note", ""), mode))
    return results


def report(entries: list[BankEntry], quotas: dict | None = None, models: Mapping[str, str] | None = None,
           served: Mapping[str, float | int | None] | None = None) -> tuple[dict, list[Result]]:
    """Never fails: the measured numbers and the verdict of every rule."""
    quotas = quotas or load_quotas()
    metrics = {**measure(entries, quotas, models), **(served or {})}
    return metrics, evaluate(metrics, quotas)


def failures(results: list[Result]) -> list[Result]:
    return [r for r in results if not r.ok and r.mode == "gate"]


def known_gaps(results: list[Result]) -> list[Result]:
    """The plan thresholds the bank does not meet yet, with their measured numbers."""
    return [r for r in results if not r.ok and r.mode == "known_gap"]


def gate(entries: list[BankEntry], quotas: dict | None = None, models: Mapping[str, str] | None = None,
         served: Mapping[str, float | int | None] | None = None) -> list[Result]:
    """Raise ``QuotaViolation`` when a gating rule fails; used for the balanced bank files and their build profile only."""
    _, results = report(entries, quotas, models, served)
    failed = failures(results)
    if failed:
        raise QuotaViolation(failed)
    return results


def render(metrics: Mapping, results: list[Result]) -> str:
    lines = [f"entries {metrics['entries']} (grammar {metrics['grammar_entries']})"]
    lines += [r.line() for r in results]
    gated = [r for r in results if r.mode != "report"]
    failed, gaps = len(failures(results)), len(known_gaps(results))
    lines.append(f"{len(gated) - failed - gaps} of {len(gated)} rules hold; {gaps} known gaps; {failed} failing")
    return "\n".join(lines)


def load_entries(paths: list[Path]) -> list[BankEntry]:
    """Entries of one or several bank files, without the cross-bank checks of combine_bundles."""
    return [e for p in paths for e in BankBundle.model_validate_json(p.read_text(encoding="utf-8")).entries]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, nargs="+", required=True, help="bank bundle files; their entries are measured together")
    parser.add_argument("--models", type=Path, help="JSON {item_id: generating model} for generated entries")
    parser.add_argument("--quotas", type=Path, help="quota file (default: the packaged one)")
    parser.add_argument("--database", type=Path, help="app database: the balance of what was actually presented is measured as well")
    parser.add_argument("--simulation", type=Path, help="simulation result file (stacked simulation output): units and time per day")
    parser.add_argument("--dose-shares", type=Path, help="dose share file for the served families (default: the packaged one)")
    parser.add_argument("--check", action="store_true", help="exit 1 when a gating rule fails (default: report only)")
    parser.add_argument("--json", action="store_true", help="print the metrics as JSON")
    args = parser.parse_args(argv)
    models = json.loads(args.models.read_text(encoding="utf-8")) if args.models else None
    entries = load_entries(args.bank)
    served: dict = {}
    if args.database or args.simulation:
        from delearn.app_setup import bank_served
        shares = bank_served.load_shares(args.dose_shares)
        if args.database:
            served.update(bank_served.measure_database(args.database, shares))
        if args.simulation:
            served.update(bank_served.measure_simulation(args.simulation, shares))
    metrics, results = report(entries, load_quotas(args.quotas), models, served)
    print(json.dumps(metrics, ensure_ascii=False, indent=1, sort_keys=True) if args.json else render(metrics, results))
    return 1 if args.check and failures(results) else 0


if __name__ == "__main__":
    sys.exit(main())
