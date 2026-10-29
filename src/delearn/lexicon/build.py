"""Build, validate and report the lexical inventory of the bank's noun and verb lemmas."""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import get_args

from delearn.api.models import BankBundle
from delearn.lexicon.models import (
    PROVENANCE_KINDS, Curation, Evidence, Fact, Inventory, Lemma, NounFacts, Provenance, ReflexiveCase, Sense, VerbFacts,
)
from delearn.lexicon.sources import DEWIKTIONARY, RUWIKTIONARY, fetch, page_url
from delearn.repro import ROOT

DEFAULT_CACHE = ROOT / "data/lexical-cache"
DEFAULT_OUTPUT = ROOT / "src/delearn/data/lexical-inventory.json"
AI = Provenance(kind="ai", ai_family="anthropic", ai_model="claude-sonnet-5-5")
LICENSE = "CC-BY-SA-4.0 OR GFDL-1.2-or-later; this distribution selects CC BY-SA 4.0"
ATTRIBUTION = (
    "Wiktionary contributors (German and Russian editions), via Kaikki/Wiktextract per-word extracts; "
    "each fact names its source page. Facts marked ai were written by the named model."
)
ARTICLE = {"Masc": "der", "Fem": "die", "Neut": "das"}
GENDER_TAG = {"masculine": "Masc", "feminine": "Fem", "neuter": "Neut"}
WIKTIONARY_POS = {"NOUN": "noun", "VERB": "verb"}


@dataclass(frozen=True)
class BankLemma:
    """What the bank says about a lemma: the Perfekt auxiliaries its Perfekt-auxiliary answer keys declare
    and the ids of the bank items that target it."""

    auxiliaries: frozenset[str]
    items: frozenset[str]


BankLemmas = dict[tuple[str, str], BankLemma]


def bank_lemmas(bundles: list[BankBundle]) -> BankLemmas:
    """Noun and verb lemmas of the bank, each with its auxiliaries and the bank items that target it."""
    auxiliaries: dict[tuple[str, str], set[str]] = {}
    items: dict[tuple[str, str], set[str]] = {}
    for bundle in bundles:
        for entry in bundle.entries:
            for unit in entry.item.answer_key.target_units:
                if unit.form.pos in ("NOUN", "VERB"):
                    key = (unit.form.pos, unit.lemma)
                    items.setdefault(key, set()).add(entry.item.item_id)
                    found = auxiliaries.setdefault(key, set())
                    if unit.form_id.startswith("perfekt.aux") and unit.form.auxiliary:
                        found.add(unit.form.auxiliary)
    return {key: BankLemma(frozenset(auxiliaries[key]), frozenset(items[key])) for key in items}


def packaged_bundles() -> list[BankBundle]:
    return [
        BankBundle.model_validate_json(files("delearn").joinpath(f"data/{name}.json").read_text(encoding="utf-8"))
        for name in ("work-bank", "dtz-bank")
    ]


def load_curation() -> list[Curation]:
    raw = json.loads(files("delearn").joinpath("data/lexical-curation.json").read_text(encoding="utf-8"))
    return [Curation.model_validate(item) for item in raw]


def clean_words(word: str) -> list[str]:
    """Split Wiktionary variant lists and drop stress marks; unbalanced fragments are discarded."""
    word = unicodedata.normalize("NFC", unicodedata.normalize("NFD", word).replace("́", ""))
    if "(" in word or ")" in word:
        return []
    return [part.strip() for part in word.split(" / ") if part.strip()]


def russian_key(word: str) -> str:
    return re.split(r"\s*[(;,/]", word)[0].strip()


def select_entry(records: list[dict], curation: Curation) -> dict:
    entries = [
        r for r in records
        if r.get("lang_code") == "de" and r.get("pos") == WIKTIONARY_POS[curation.pos] and "form-of" not in (r.get("tags") or [])
    ]
    if curation.entry >= len(entries):
        raise ValueError(f"{curation.lemma}: no German Wiktionary {curation.pos} entry number {curation.entry}")
    return entries[curation.entry]


def pinned_sense(entry: dict, curation: Curation) -> str:
    """The gloss of the curated dictionary sense; the build fails when it is not the one the curation pinned."""
    glosses = {str(s.get("sense_index")): (s.get("glosses") or [""])[0] for s in entry.get("senses", [])}
    gloss = glosses.get(curation.de_sense)
    if gloss is None:
        raise ValueError(f"{curation.lemma}#{curation.gloss}: the selected entry has no sense {curation.de_sense}")
    if not gloss.startswith(curation.de_gloss):
        raise ValueError(
            f"{curation.lemma}#{curation.gloss}: sense {curation.de_sense} of the selected entry reads {gloss!r}, "
            f"the curation pinned {curation.de_gloss!r}"
        )
    return gloss


def _forms(entry: dict, *tags: str) -> list[str]:
    return [f["form"] for f in entry.get("forms", []) if set(tags) <= set(f.get("tags", []))]


def _exact_forms(entry: dict, tags: list[str]) -> list[str]:
    return [f["form"] for f in entry.get("forms", []) if f.get("tags") == tags]


def _wiktionary(lemma: str) -> Provenance:
    return Provenance(kind="wiktionary-de", source=page_url(DEWIKTIONARY, lemma))


def noun_facts(entry: dict, curation: Curation) -> NounFacts:
    lemma = curation.lemma
    genders = [GENDER_TAG[t] for t in entry.get("tags", []) if t in GENDER_TAG]
    if len(genders) != 1:
        raise ValueError(f"{lemma}: expected one grammatical gender, found {genders}")
    plurals = _forms(entry, "nominative", "plural")
    if curation.plural:
        plural = Fact(value=curation.plural, provenance=AI)
    elif plurals:
        plural = Fact(value=plurals[0], provenance=_wiktionary(lemma))
    else:
        raise ValueError(f"{lemma}: no plural in the dictionary and none curated")
    return NounFacts(gender=Fact(value=genders[0], provenance=_wiktionary(lemma)), plural=plural)


def _regular_present(forms: list[str]) -> bool:
    ich, *rest = (form.split()[0] for form in forms)
    stem = ich[:-1] if ich.endswith("e") else ich
    return all(form in {stem + "st", stem + "est", stem + "t", stem + "et"} for form in rest)


def verb_facts(entry: dict, curation: Curation, bank_aux: frozenset[str]) -> VerbFacts:
    lemma = curation.lemma
    listed = list(dict.fromkeys(f for f in _forms(entry, "auxiliary") if f in ("haben", "sein")))
    if not listed:
        raise ValueError(f"{lemma}: the dictionary lists no Perfekt auxiliary")
    if curation.aux:
        if curation.aux not in listed:
            raise ValueError(f"{lemma}: curated auxiliary {curation.aux} is not among {listed}")
        aux = Fact(value=curation.aux, provenance=Provenance(kind="curated", source=page_url(DEWIKTIONARY, lemma)))
    elif len(listed) == 1:
        aux = Fact(value=listed[0], provenance=_wiktionary(lemma))
    else:
        raise ValueError(f"{lemma}: the dictionary lists {listed}; curate one")
    if bank_aux and bank_aux != {aux.value}:
        raise ValueError(f"{lemma}: bank answer keys use {sorted(bank_aux)}, inventory has {aux.value}")
    participles, past = _forms(entry, "participle-2"), _exact_forms(entry, ["past"])
    if not participles or not past:
        raise ValueError(f"{lemma}: the dictionary lacks Partizip II or Präteritum")
    present = _exact_forms(entry, ["present"])[:3]
    stem_change = None
    if curation.praesens:
        stem_change = Fact(value=curation.praesens, provenance=AI)
    elif not curation.no_stem_change and len(present) == 3 and not _regular_present(present):
        stem_change = Fact(value=", ".join(dict.fromkeys(present[1:])), provenance=_wiktionary(lemma))
    return VerbFacts(
        perfekt_aux=aux, partizip_ii=Fact(value=participles[0], provenance=_wiktionary(lemma)),
        praeteritum=Fact(value=past[0], provenance=_wiktionary(lemma)), praesens_stem_change=stem_change,
    )


def translation_candidates(entry: dict, curation: Curation, cache: Path):
    """Ukrainian of the German entry per sense, Russian of the chosen sense, and the Russian-pivot Ukrainian."""
    uk_by_sense: dict[str, list[str]] = {}
    for t in entry.get("translations", []):
        if t.get("lang_code") == "uk":
            uk_by_sense.setdefault(str(t.get("sense_index")), []).extend(clean_words(t["word"]))
    ru_words = list(dict.fromkeys(
        russian_key(t["word"]) for t in entry.get("translations", [])
        if t.get("lang_code") == "ru" and str(t.get("sense_index")) == curation.de_sense
    ))
    pivot: dict[str, list[str]] = {}
    for ru in filter(None, ru_words):
        found = [
            word for record in fetch(RUWIKTIONARY, ru, cache)
            if record.get("lang_code") == "ru" and record.get("pos") == WIKTIONARY_POS[curation.pos]
            for t in record.get("translations", []) if t.get("lang_code") == "uk" for word in clean_words(t["word"])
        ]
        pivot[ru] = list(dict.fromkeys(found))
    return uk_by_sense, ru_words, pivot


def word_provenance(
    word: str, lemma: str, sense: str | None, uk_by_sense: dict[str, list[str]], pivot: dict[str, list[str]],
) -> Provenance:
    """A written word is dictionary-sourced only when the selected dictionary sense offers it, otherwise AI."""
    if sense is not None and word in uk_by_sense.get(sense, []):
        return _wiktionary(lemma)
    for ru, words in pivot.items():
        if word in words:
            return Provenance(kind="ru-pivot", source=f"{page_url(DEWIKTIONARY, lemma)} > {page_url(RUWIKTIONARY, ru)}")
    return AI


def reflexive_fact(curation: Curation) -> Fact | None:
    if curation.reflexive_case is None:
        return None
    return Fact(value=curation.reflexive_case, provenance=Provenance(kind="curated", source=page_url(DEWIKTIONARY, curation.lemma)))


def build_sense(entry: dict, curation: Curation, construction: Fact, items: list[str], cache: Path) -> Sense:
    lemma = curation.lemma
    uk_by_sense, ru_words, pivot = translation_candidates(entry, curation, cache)
    default = uk_by_sense.get(curation.de_sense) or [w for words in pivot.values() for w in words]
    answers = curation.answers or list(dict.fromkeys(default))
    if not answers:
        raise ValueError(f"{lemma}#{curation.gloss}: no dictionary translation; write answers")
    prompts = curation.prompts or answers[:1]
    evidence = []
    if curation.de_sense is not None:
        label = f"{curation.de_sense}: {pinned_sense(entry, curation)}"[:120]
        if uk_by_sense.get(curation.de_sense):
            evidence.append(Evidence(source=page_url(DEWIKTIONARY, lemma), sense=f"de-uk {label}", words=uk_by_sense[curation.de_sense]))
        if ru_words:
            evidence.append(Evidence(source=page_url(DEWIKTIONARY, lemma), sense=f"de-ru {label}", words=ru_words))
        evidence += [
            Evidence(source=page_url(RUWIKTIONARY, ru), sense=f"ru-uk {ru}", words=words) for ru, words in pivot.items() if words
        ]

    def facts(words: list[str]) -> list[Fact]:
        return [Fact(value=w, provenance=word_provenance(w, lemma, curation.de_sense, uk_by_sense, pivot)) for w in words]

    return Sense(
        sense_id=f"{lemma}#{curation.gloss}", lemma=lemma, pos=curation.pos, construction=construction,
        reflexive_case=reflexive_fact(curation),
        uk_to_de_prompts=facts(prompts), de_to_uk_answers=facts(answers), bank_items=items, evidence=evidence,
    )


def construction_fact(curation: Curation, row: Lemma) -> Fact:
    """The bare headword (with article for nouns) comes from the dictionary; anything longer is written."""
    headword = f"{ARTICLE[row.noun.gender.value]} {curation.lemma}" if row.noun else curation.lemma
    text = curation.construction or headword
    return Fact(value=text, provenance=_wiktionary(curation.lemma) if text == headword else AI)


def build_inventory(curations: list[Curation], bank: BankLemmas, cache: Path) -> Inventory:
    curated = {(c.pos, c.lemma) for c in curations}
    if curated != set(bank):
        raise ValueError(f"Curation and bank lemmas differ: missing {sorted(set(bank) - curated)}, unknown {sorted(curated - set(bank))}")
    lemmas: dict[tuple[str, str], Lemma] = {}
    senses = []
    records = Counter((c.pos, c.lemma) for c in curations)
    for curation in curations:
        key = (curation.pos, curation.lemma)
        entry = select_entry(fetch(DEWIKTIONARY, curation.lemma, cache), curation)
        if key not in lemmas:
            lemmas[key] = (
                Lemma(pos="NOUN", lemma=curation.lemma, noun=noun_facts(entry, curation)) if curation.pos == "NOUN"
                else Lemma(pos="VERB", lemma=curation.lemma, verb=verb_facts(entry, curation, bank[key].auxiliaries))
            )
        elif curation.entry or curation.aux or curation.plural or curation.praesens or curation.no_stem_change:
            raise ValueError(f"{curation.lemma}: lemma-level fields belong to its first curation record")
        if curation.items is not None:
            items = sorted(curation.items)
        elif records[key] == 1:
            items = sorted(bank[key].items)
        else:
            raise ValueError(f"{curation.lemma}#{curation.gloss}: a lemma with several senses lists the bank items of each")
        senses.append(build_sense(entry, curation, construction_fact(curation, lemmas[key]), items, cache))
    return Inventory(
        license=LICENSE, attribution=ATTRIBUTION,
        lemmas=sorted(lemmas.values(), key=lambda r: (r.pos, r.lemma)), senses=sorted(senses, key=lambda s: s.sense_id),
    )


def inventory_facts(inventory: Inventory) -> list[Fact]:
    """Every key field of the inventory."""
    facts = [sense.construction for sense in inventory.senses]
    facts += [sense.reflexive_case for sense in inventory.senses if sense.reflexive_case]
    for row in inventory.lemmas:
        group = row.noun or row.verb
        facts += [getattr(group, name) for name in type(group).model_fields if getattr(group, name) is not None]
    for sense in inventory.senses:
        facts += [*sense.uk_to_de_prompts, *sense.de_to_uk_answers]
    return facts


def validate_inventory(inventory: Inventory, bank: BankLemmas) -> None:
    """Cross-record invariants; the presence of provenance on every fact is enforced by the models."""
    errors = [f"duplicate lemma row {key}" for key, n in Counter((r.pos, r.lemma) for r in inventory.lemmas).items() if n > 1]
    lemmas = {(row.pos, row.lemma): row for row in inventory.lemmas}
    if set(lemmas) != set(bank):
        errors.append(f"lemma set differs from the bank: missing {sorted(set(bank) - set(lemmas))}, extra {sorted(set(lemmas) - set(bank))}")
    errors += [f"duplicate sense id {i}" for i, n in Counter(s.sense_id for s in inventory.senses).items() if n > 1]
    errors += [f"blank or padded value {fact.value!r}" for fact in inventory_facts(inventory) if fact.value != fact.value.strip() or not fact.value]
    covered = {(s.pos, s.lemma) for s in inventory.senses}
    errors += [f"lemma without a sense: {key}" for key in lemmas if key not in covered]
    for key, row in lemmas.items():
        declared = bank[key].auxiliaries if key in bank else frozenset()
        if row.verb and declared and declared != {row.verb.perfekt_aux.value}:
            errors.append(f"{row.lemma}: bank answer keys use {sorted(declared)}, inventory has {row.verb.perfekt_aux.value}")
    for sense in inventory.senses:
        row = lemmas.get((sense.pos, sense.lemma))
        if row is None or not sense.sense_id.startswith(sense.lemma + "#"):
            errors.append(f"{sense.sense_id}: not attached to a lemma")
            continue
        if sense.lemma.lower() not in sense.construction.value.lower():
            errors.append(f"{sense.sense_id}: construction {sense.construction.value!r} lacks the lemma")
        if row.noun and sense.construction.value.split()[0] != ARTICLE[row.noun.gender.value]:
            errors.append(f"{sense.sense_id}: article does not match the gender")
        known = bank[(sense.pos, sense.lemma)].items if (sense.pos, sense.lemma) in bank else frozenset()
        errors += [f"{sense.sense_id}: bank item {item} does not target the lemma" for item in sorted(set(sense.bank_items) - known)]
    for key, entry in bank.items():
        owners = Counter(item for s in inventory.senses if (s.pos, s.lemma) == key for item in set(s.bank_items))
        errors += [f"{key[1]}: bank item {item} has {owners[item]} senses, expected exactly 1" for item in sorted(entry.items) if owners[item] != 1]
    if errors:
        raise ValueError("Inventory validation failed:\n" + "\n".join(errors))


def report(inventory: Inventory) -> str:
    """Key fields per provenance and the usable sense-translation pairs per direction."""
    facts = inventory_facts(inventory)
    fields = Counter(fact.provenance.kind for fact in facts)
    lines = ["Key fields per provenance: " + _counts(fields) + f" (total {len(facts)})"]
    directions = {
        "uk->de": {s.sense_id: [f.provenance.kind for f in s.uk_to_de_prompts] for s in inventory.senses},
        "de->uk": {s.sense_id: [f.provenance.kind for f in s.de_to_uk_answers] for s in inventory.senses},
    }
    for name, by_sense in directions.items():
        pairs = Counter(kind for kinds in by_sense.values() for kind in kinds)
        best = Counter(min(kinds, key=PROVENANCE_KINDS.index) for kinds in by_sense.values() if kinds)
        lines.append(f"{name} usable sense-translation pairs: {_counts(pairs)} (total {sum(pairs.values())})")
        lines.append(f"{name} senses by best provenance, {sum(best.values())}/{len(by_sense)}: {_counts(best)}")
        lines.append(f"{name} senses written only by AI: {sum(1 for kinds in by_sense.values() if set(kinds) == {'ai'})}")
    translated = {s.lemma for s in inventory.senses if s.uk_to_de_prompts and s.de_to_uk_answers}
    missing = sorted(row.lemma for row in inventory.lemmas if row.lemma not in translated)
    cases = Counter(s.reflexive_case.value for s in inventory.senses if s.reflexive_case)
    lines.append("Reflexive senses by case of sich: " + ", ".join(f"{case} {cases[case]}" for case in get_args(ReflexiveCase)))
    lines.append(f"Lemmas without any translation: {len(missing)}" + (": " + ", ".join(missing) if missing else ""))
    return "\n".join(lines)


def _counts(counter: Counter) -> str:
    return ", ".join(f"{kind} {counter[kind]}" for kind in PROVENANCE_KINDS)


def write_inventory(inventory: Inventory, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(inventory.model_dump_json(indent=2) + "\n")
