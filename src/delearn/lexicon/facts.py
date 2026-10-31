"""Facts the lexical tasks need beyond the inventory: governed prepositions, per-sense auxiliaries and dictionary form lists.

They live in ``lexical-facts.json`` next to the inventory, so the inventory bytes (and everything pinned to their
digest) stay as they are. The file is derived from the packaged inventory, the cached Wiktionary extracts and the
hand-written ``lexical-frames.json``; it is checked against the inventory digest on every load.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from importlib.resources import files
from pathlib import Path
from typing import Literal

from pydantic import model_validator

from delearn.lexical.models import FIXED, TWO_WAY, FrameCase, preposition_class
from delearn.lexicon.build import AI, _exact_forms, _forms, load_curation, select_entry, pinned_sense
from delearn.lexicon.models import Fact, Inventory, Lemma, Provenance, Sense, Strict
from delearn.lexicon.sources import DEWIKTIONARY, page_url
from delearn.repro import ROOT

DEFAULT_OUTPUT = ROOT / "src/delearn/data/lexical-facts.json"
FRAME = re.compile(r"(\S+) \+ (Akk|Dat)\b")
PRONOUN = re.compile(r"^(?:ich|du|er/sie/es|wir|ihr|sie|Sie)\s+")



class Frame(Strict):
    """The preposition and case a verb sense governs, read from its construction; the not-accepted prepositions are model-written."""

    preposition: str
    case: FrameCase
    provenance: Provenance  # of the construction the frame is read from
    not_accepted: list[Fact]

    @model_validator(mode="after")
    def _consistent(self) -> Frame:
        reading = preposition_class(self.preposition)
        if reading != "two_way" and reading != self.case:
            raise ValueError(f"{self.preposition} governs {reading}, not {self.case}")
        for fact in self.not_accepted:
            if fact.provenance.kind != "ai":
                raise ValueError("Not-accepted prepositions are model-written")
            if preposition_class(fact.value) != reading or fact.value == self.preposition:
                raise ValueError(f"{fact.value} is no foil of {self.preposition}: it must differ and sit in the same class")
        if len({f.value for f in self.not_accepted}) != len(self.not_accepted):
            raise ValueError("Duplicate not-accepted preposition")
        return self


class AuxResolution(Strict):
    """The Perfekt auxiliary of one sense of a verb whose dictionary entry lists both; or why none is served."""

    value: Literal["haben", "sein"] | None
    exclusion: str | None
    provenance: Provenance | None
    note: str

    @model_validator(mode="after")
    def _one_outcome(self) -> AuxResolution:
        if (self.value is None) == (self.exclusion is None) or (self.value is None) != (self.provenance is None):
            raise ValueError("An auxiliary resolution has a value with its provenance, or an exclusion")
        return self


class SenseFacts(Strict):
    sense_id: str
    aux: AuxResolution | None  # set exactly for verbs whose entry lists both auxiliaries
    frame: Frame | None


class LemmaForms(Strict):
    """Dictionary form lists of a lemma: the variants of the key forms and every token of the entry, so that a form
    of the lemma is never offered as a wrong option."""

    pos: Literal["NOUN", "VERB"]
    lemma: str
    listed_auxiliaries: list[str]
    plural_variants: list[str]
    participle_variants: list[str]
    preterite_variants: list[str]
    known_forms: list[str]


class LexicalFacts(Strict):
    schema_version: Literal["1.0"] = "1.0"
    inventory_sha256: str
    license: str
    attribution: str
    lemmas: list[LemmaForms]
    senses: list[SenseFacts]


class AuxCuration(Strict):
    value: Literal["haben", "sein"] | None = None
    exclude: str | None = None
    source: str
    note: str


class FrameCuration(Strict):
    schema_version: Literal["1.0"] = "1.0"
    not_accepted: dict[str, list[str]]  # sense id -> prepositions that are wrong for the sense (written by the model named in the build)
    auxiliaries: dict[str, AuxCuration]  # sense id -> resolution for a verb whose entry lists both


def inventory_sha256(data: bytes) -> str:
    """SHA-256 of the inventory text with LF line ends, as the translation bank pins it."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def packaged_text(name: str) -> str:
    return files("delearn").joinpath(f"data/{name}").read_text(encoding="utf-8")


def load_frame_curation() -> FrameCuration:
    return FrameCuration.model_validate_json(packaged_text("lexical-frames.json"))


def load_facts() -> LexicalFacts:
    return LexicalFacts.model_validate_json(packaged_text("lexical-facts.json"))


def read_extract(cache: Path, word: str) -> list[dict]:
    """Records of a cached German Wiktionary extract; no network, a missing file stops the build."""
    path = cache / DEWIKTIONARY / f"{word}.jsonl"
    if not path.is_file():
        raise ValueError(f"{word}: no cached extract at {path}; build the inventory first or fetch the cache")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def form_tokens(entry: dict, lemma: str) -> list[str]:
    """Every form of the entry without the pronoun, and every word of it."""
    found = {unicodedata.normalize("NFC", lemma)}
    for form in entry.get("forms", []):
        text = unicodedata.normalize("NFC", form["form"]).strip().rstrip("!")
        if not text or text == "…" or "(" in text:
            continue
        found.add(text)
        found.add(PRONOUN.sub("", text))
        found.update(word for word in re.split(r"[\s/]+", text) if word)
    return sorted(found)


def parse_frame(sense: Sense) -> tuple[str, FrameCase] | None:
    """The governed preposition and case of a verb construction; the constructions that only look like one yield None."""
    if sense.pos != "VERB":
        return None
    found = FRAME.search(sense.construction.value)
    if found is None or found.group(1) not in (*TWO_WAY, *FIXED):
        return None
    return found.group(1), found.group(2)


def lemma_forms(row: Lemma, entry: dict) -> LemmaForms:
    plural = _forms(entry, "nominative", "plural") if row.pos == "NOUN" else []
    return LemmaForms(
        pos=row.pos, lemma=row.lemma,
        listed_auxiliaries=list(dict.fromkeys(f for f in _forms(entry, "auxiliary") if f in ("haben", "sein"))) if row.pos == "VERB" else [],
        plural_variants=list(dict.fromkeys(plural)),
        participle_variants=list(dict.fromkeys(_forms(entry, "participle-2"))) if row.pos == "VERB" else [],
        preterite_variants=list(dict.fromkeys(_exact_forms(entry, ["past"]))) if row.pos == "VERB" else [],
        known_forms=form_tokens(entry, row.lemma),
    )


def build_facts(inventory: Inventory, inventory_bytes: bytes, curation: FrameCuration, cache: Path) -> LexicalFacts:
    loaded = load_curation()
    curations = {(c.pos, c.lemma, c.gloss): c for c in loaded}
    entries: dict[tuple[str, str], dict] = {}
    lemmas = []
    for row in inventory.lemmas:
        first = next(c for c in loaded if (c.pos, c.lemma) == (row.pos, row.lemma))
        entries[(row.pos, row.lemma)] = select_entry(read_extract(cache, row.lemma), first)
        lemmas.append(lemma_forms(row, entries[(row.pos, row.lemma)]))
    listed = {(f.pos, f.lemma): f.listed_auxiliaries for f in lemmas}
    senses = []
    for sense in inventory.senses:
        aux = None
        if sense.pos == "VERB" and len(listed[("VERB", sense.lemma)]) > 1:
            aux = resolve_aux(sense, curation, listed[("VERB", sense.lemma)], entries[("VERB", sense.lemma)], curations)
        frame = None
        parsed = parse_frame(sense)
        if parsed is not None:
            frame = Frame(preposition=parsed[0], case=parsed[1], provenance=sense.construction.provenance,
                          not_accepted=[Fact(value=p, provenance=AI) for p in curation.not_accepted[sense.sense_id]])
        senses.append(SenseFacts(sense_id=sense.sense_id, aux=aux, frame=frame))
    facts = LexicalFacts(inventory_sha256=inventory_sha256(inventory_bytes), license=inventory.license,
                         attribution=inventory.attribution, lemmas=sorted(lemmas, key=lambda f: (f.pos, f.lemma)),
                         senses=sorted(senses, key=lambda s: s.sense_id))
    validate_facts(inventory, inventory_bytes, facts, curation)
    return facts


def resolve_aux(sense: Sense, curation: FrameCuration, listed: list[str], entry: dict, curations: dict) -> AuxResolution:
    found = curation.auxiliaries.get(sense.sense_id)
    if found is None:
        raise ValueError(f"{sense.sense_id}: the dictionary lists {listed}; curate the auxiliary of the sense")
    source = curations[("VERB", sense.lemma, sense.sense_id.split("#", 1)[1])]
    if source.de_sense is not None:
        pinned_sense(entry, source)  # the curated sense is still the sense the curation pinned
    if (found.value is None) == (found.exclude is None):
        raise ValueError(f"{sense.sense_id}: curate either an auxiliary or an exclusion")
    if found.value is not None and found.value not in listed:
        raise ValueError(f"{sense.sense_id}: curated auxiliary {found.value} is not among {listed}")
    provenance = Provenance(kind="curated", source=found.source) if found.value is not None else None
    return AuxResolution(value=found.value, exclusion=found.exclude, provenance=provenance, note=found.note)


def validate_facts(inventory: Inventory, inventory_bytes: bytes, facts: LexicalFacts, curation: FrameCuration) -> None:
    errors = []
    if facts.inventory_sha256 != inventory_sha256(inventory_bytes):
        errors.append("the facts were built from another inventory")
    if [s.sense_id for s in facts.senses] != sorted(s.sense_id for s in inventory.senses):
        errors.append("facts and inventory differ in senses")
    if [(f.pos, f.lemma) for f in facts.lemmas] != sorted((r.pos, r.lemma) for r in inventory.lemmas):
        errors.append("facts and inventory differ in lemmas")
    framed = {s.sense_id for s in facts.senses if s.frame is not None}
    errors += [f"{i}: not-accepted prepositions curated for a sense without a frame" for i in sorted(set(curation.not_accepted) - framed)]
    errors += [f"{i}: frame without curated not-accepted prepositions" for i in sorted(framed - set(curation.not_accepted))]
    resolved = {s.sense_id for s in facts.senses if s.aux is not None}
    errors += [f"{i}: curated auxiliary for a verb whose entry lists one" for i in sorted(set(curation.auxiliaries) - resolved)]
    by_lemma = {(f.pos, f.lemma): f for f in facts.lemmas}
    for row in inventory.lemmas:
        forms = by_lemma[(row.pos, row.lemma)]
        if row.noun and (row.noun.plural.value not in forms.plural_variants and row.noun.plural.value != "(no plural)"):
            errors.append(f"{row.lemma}: plural {row.noun.plural.value} is not a dictionary variant")
        if row.verb and (row.verb.partizip_ii.value not in forms.participle_variants
                         or row.verb.praeteritum.value not in forms.preterite_variants):
            errors.append(f"{row.lemma}: participle or preterite is not a dictionary variant")
    if errors:
        raise ValueError("Lexical facts validation failed:\n" + "\n".join(errors))


def report(facts: LexicalFacts) -> str:
    frames = [s.frame for s in facts.senses if s.frame is not None]
    aux = Counter("excluded: " + s.aux.exclusion if s.aux.exclusion else s.aux.value for s in facts.senses if s.aux is not None)
    readings = Counter(preposition_class(f.preposition) for f in frames)
    variants = [f.lemma for f in facts.lemmas if len(f.plural_variants) > 1 or len(f.participle_variants) > 1 or len(f.preterite_variants) > 1]
    return "\n".join([
        f"Frames: {len(frames)} (two-way {readings['two_way']}, fixed Akk {readings['Akk']}, fixed Dat {readings['Dat']})",
        "Per-sense auxiliaries: " + ", ".join(f"{k} {v}" for k, v in sorted(aux.items())),
        "Lemmas with form variants: " + ", ".join(sorted(variants)),
    ])


def write_facts(facts: LexicalFacts, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(facts.model_dump_json(indent=2) + "\n")
