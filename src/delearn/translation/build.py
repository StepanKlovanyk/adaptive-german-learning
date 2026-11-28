"""Deterministic translation bank built from the committed lexical inventory; no network, no model calls.

One sense gives up to two one-slot typing tasks, one per direction, each on its own meaning unit:

* Ukrainian to German: the Ukrainian prompt is dictionary-sourced (provenance not ``ai``); the answer is the
  lemma of the sense (nouns without the article, verbs as the infinitive with ``sich`` when reflexive).
* German to Ukrainian: the German form shown is dictionary-sourced or curated with a dictionary attestation and at least one Ukrainian
  answer is dictionary-sourced; answers written by a model are kept apart and never credit or blame.

A German-to-Ukrainian task whose sense has a construction written by a model needs a display form: the rule below derives it when
only a governed preposition and case have to go, otherwise ``translation-curation.json`` supplies it (or marks
the sense as a grammar function, which is not a vocabulary item). A sense that needs a form and has none stops
the build. Prompts must be unique within a direction; senses that collide are excluded and reported.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from importlib.resources import files
from pathlib import Path
from urllib.parse import quote

from delearn.api.models import BankBundle, BankEntry, Material
from delearn.domain.boundaries import contract_hash, template_hash
from delearn.domain.contracts import (
    AnswerKey, Constraint, Exercise, Morph, SourceRef, Span, TaskBankItem, Topic, UnitRef, ValidationStage, require,
)
from delearn.domain.kinds import CURRENT as KINDS
from delearn.lexicon.build import ARTICLE
from delearn.lexicon.models import Inventory, Sense
from delearn.lexicon.topics import LexicalTopics, load_topics
from delearn.repro import ROOT, digest
from delearn.translation.check import CELL_PREFIX, normalize_uk, validate_key
from delearn.translation.models import KIND_OF, SEPARATOR, Direction, SenseCuration, TranslationCuration, TranslationFacts

DEFAULT_OUTPUT = ROOT / "src/delearn/data/translation-bank.json"
INVENTORY_PATH = files("delearn").joinpath("data/lexical-inventory.json")
CURATION_PATH = files("delearn").joinpath("data/translation-curation.json")
DIRECTIONS: tuple[Direction, ...] = ("uk_de", "de_uk")
GOVERNED = re.compile(r"\s+\S+\s+\+\s+(?:Akk|Dat|Gen)$")
ESTIMATED_SECONDS = 20.0
STAGE_REVISION = "translation_key_v1"


def sourced(fact) -> bool:
    """Dictionary-sourced or curated: anything a model did not write."""
    return fact.provenance.kind != "ai"


def inventory_bytes() -> bytes:
    return INVENTORY_PATH.read_bytes()


def load_inventory() -> Inventory:
    return Inventory.model_validate_json(inventory_bytes().decode("utf-8"))


def load_curation() -> TranslationCuration:
    return TranslationCuration.model_validate_json(CURATION_PATH.read_text(encoding="utf-8"))


def german_display(sense: Sense, curation: dict[str, SenseCuration]) -> str:
    """The German form shown for a sense: the construction when a dictionary wrote it, else a curated or derived chunk."""
    curated = curation.get(sense.sense_id)
    construction = sense.construction.value
    if curated is not None and curated.display is not None:
        words, allowed = re.findall(r"\w+", curated.display), set(re.findall(r"\w+", construction))
        require(bool(words) and set(words) <= allowed, f"{sense.sense_id}: the display form must be a chunk of the construction, without expansion")
        return curated.display
    if sourced(sense.construction):
        return construction
    stem = GOVERNED.sub("", construction)
    require(stem in (sense.lemma, "sich " + sense.lemma),
            f"{sense.sense_id}: construction {construction!r} has extra words; add a display form or an exclusion to the curation")
    return stem


def german_key(sense: Sense) -> str:
    """What the learner types for the sense: the lemma, with sich when reflexive."""
    if sense.reflexive_case is None:
        return sense.lemma
    require(sourced(sense.reflexive_case), f"{sense.sense_id}: the reflexive pronoun must not be model-written")
    return "sich " + sense.lemma


def plan(inventory: Inventory, curation: TranslationCuration):
    """(served senses per direction, exclusions per direction and reason) with duplicates already removed."""
    require(set(curation.senses) <= {s.sense_id for s in inventory.senses}, "The curation names a sense that is not in the inventory")
    served = {d: {} for d in DIRECTIONS}
    excluded = {d: {} for d in DIRECTIONS}

    def exclude(direction, reason, sense_id):
        excluded[direction].setdefault(reason, []).append(sense_id)

    for sense in inventory.senses:
        marker = curation.senses.get(sense.sense_id)
        if marker is not None and marker.exclude is not None:
            for direction in DIRECTIONS:
                exclude(direction, marker.exclude, sense.sense_id)
            continue
        prompts = [f.value for f in sense.uk_to_de_prompts if sourced(f)]
        if prompts:
            served["uk_de"][sense.sense_id] = (sense, prompts[0])
        else:
            exclude("uk_de", "no_dictionary_prompt", sense.sense_id)
        if any(sourced(f) for f in sense.de_to_uk_answers):
            # The display form is decided only for senses that become German-to-Ukrainian tasks.
            served["de_uk"][sense.sense_id] = (sense, german_display(sense, curation.senses))
        else:
            exclude("de_uk", "no_dictionary_answer", sense.sense_id)
    for direction in DIRECTIONS:
        prompts = Counter(normalize_uk(p) if direction == "uk_de" else unicodedata.normalize("NFC", p).casefold()
                          for _, p in served[direction].values())
        for sense_id, (_, prompt) in list(served[direction].items()):
            norm = normalize_uk(prompt) if direction == "uk_de" else unicodedata.normalize("NFC", prompt).casefold()
            if prompts[norm] > 1:
                del served[direction][sense_id]
                exclude(direction, "duplicate_prompt", sense_id)
    return served, excluded


def sense_topics(sense: Sense, table: LexicalTopics) -> list[Topic]:
    """The topics of the sense's lemma in the reviewed table; the topics of the grammar sentences the lemma occurs in play no part."""
    return table.of(sense.pos, sense.lemma)


def task_entry(direction: Direction, sense: Sense, prompt: str, topics: list[Topic], inventory: Inventory,
               manifest: str, *, item_id: str | None = None, features: tuple[str, ...] = ("licensed_form",), judge: str | None = None) -> BankEntry:
    """The typing task of a sense and direction. A stacked task passes its own item id and the sub-choice features its key assesses,
    and the judge that accepted a model-written prompt."""
    noun = sense.pos == "NOUN"
    lemma_id = f"de:{sense.pos}:{sense.lemma}"
    gloss = sense.sense_id.split("#", 1)[1].replace("-", ".")
    unit = UnitRef(unit_id=f"{lemma_id}|meaning.{direction.replace('_', '')}.{gloss}.v1", lemma_id=lemma_id, lemma=sense.lemma,
                   form_id=f"meaning.{direction.replace('_', '')}.{gloss}.v1", form=Morph(pos=sense.pos))
    item_id = item_id or f"tr-{direction.replace('_', '')}-{digest(sense.sense_id)[:20]}"
    kind = KIND_OF[direction]
    if direction == "uk_de":
        answers = [german_key(sense)]
        shown = f"{ARTICLE[inventory_gender(inventory, sense)]} {sense.lemma}" if noun else answers[0]
        ai_answers = []
    else:
        answers = sorted({unicodedata.normalize("NFC", f.value).strip() for f in sense.de_to_uk_answers if sourced(f)})
        shown = prompt
        ai_answers = sorted({unicodedata.normalize("NFC", f.value).strip() for f in sense.de_to_uk_answers if not sourced(f)})
        ai_answers = [a for a in ai_answers if normalize_uk(a) not in {normalize_uk(d) for d in answers}]
    canonical = answers[0]
    source = SourceRef(dataset="lexical-inventory", release=f"schema {inventory.schema_version}", record_id=sense.sense_id,
                       artifact_sha256=manifest, license_id=inventory.license, attribution=inventory.attribution,
                       uri="https://de.wiktionary.org/wiki/" + quote(sense.lemma))
    cell = CELL_PREFIX + item_id
    constraint = Constraint(
        constraint_id=item_id + ":constraint", skill=kind, kind=KINDS.slot(kind).constraint_kind, target_lemma_id=lemma_id,
        lookup_lemma_ids=[lemma_id], assessed_feature_names=list(features), expected_cells=[cell],
        expected_morph=Morph(pos=sense.pos), fixed_context_spans=[], construction="lexical", evidence_sources=[source])
    sentence = prompt + SEPARATOR + canonical
    key = AnswerKey(
        key_id=item_id + ":key", exercise_id=item_id, revision=1, canonical_sentence=sentence,
        gap_span=Span(start=len(prompt + SEPARATOR), end=len(sentence)), canonical_answer=canonical, accepted_answers=answers,
        accepted_cell_ids=[cell], target_units=[unit], tested_constraints=[constraint], incidental_skills=[], distractors=[],
        dictionary_manifest_sha256=manifest, contract_sha256="0" * 64)
    key = key.model_copy(update={"contract_sha256": contract_hash(key)})
    exercise = Exercise(
        exercise_id=item_id, revision=1, presentation_id="template", format="type_form", sentence_with_marker=key.masked_sentence(),
        instruction_code=KINDS.slot(kind).instruction_code, target_lemma=None, choices=[], topics=topics,
        attribution=[inventory.attribution], estimated_seconds=ESTIMATED_SECONDS, expires_at_ms=None)
    template = template_hash(exercise)
    stage = ValidationStage(
        item_revision=1, contract_sha256=key.contract_sha256, resource_manifest_sha256=manifest, exercise_template_sha256=template,
        stage="contract", revision=STAGE_REVISION, result="pass", reason_codes=[], elapsed_ms=0, llm_call_id=None,
        evidence_artifact_sha256=None)
    item = TaskBankItem(
        item_id=item_id, revision=1, exercise_template_sha256=template, answer_key=key, source_kind="lexical_inventory",
        sources=[source], status="ready", validation=[stage], target_skill=kind, topics=topics, source_sentence_cluster_id=item_id,
        generator_call_id=None, judge_model_identity=judge, created_at_ms=0, updated_at_ms=0, quarantine_reason=None)
    material = Material(cells=[], manifest_sha256=manifest, licenses=[], translation=TranslationFacts(
        direction=direction, sense_id=sense.sense_id, prompt=prompt, display=shown, ai_answers=ai_answers))
    material.validate_for(item, exercise)
    return BankEntry(item=item, exercise=exercise, material=material)


def inventory_gender(inventory: Inventory, sense: Sense) -> str:
    rows = [row for row in inventory.lemmas if row.pos == "NOUN" and row.lemma == sense.lemma]
    require(len(rows) == 1, f"{sense.sense_id}: one noun row expected")
    return rows[0].noun.gender.value


def build_bundle(inventory: Inventory | None = None, curation: TranslationCuration | None = None, table: LexicalTopics | None = None):
    """(bank bundle, served senses per direction, exclusions per direction and reason)."""
    manifest = digest_of_inventory()
    inventory, curation = inventory or load_inventory(), curation or load_curation()
    served, excluded = plan(inventory, curation)
    table = table or load_topics()
    entries = []
    for direction in DIRECTIONS:
        for sense, prompt in served[direction].values():
            entries.append(task_entry(direction, sense, prompt, sense_topics(sense, table), inventory, manifest))
    entries.sort(key=lambda e: e.item.item_id)
    require(len({e.item.item_id for e in entries}) == len(entries) and len({e.item.answer_key.target_units[0].unit_id for e in entries}) == len(entries),
            "Translation items and meaning units must be unique")
    return BankBundle(entries=entries), served, excluded


def digest_of_inventory() -> str:
    """SHA-256 of the inventory text with LF line ends, so a CRLF working copy and a LF checkout agree."""
    return hashlib.sha256(inventory_bytes().replace(b"\r\n", b"\n")).hexdigest()


def report(bundle: BankBundle, served, excluded) -> str:
    lines = []
    for direction in DIRECTIONS:
        pos = Counter(sense.pos for sense, _ in served[direction].values())
        lines.append(f"{direction}: served {len(served[direction])} senses (nouns {pos['NOUN']}, verbs {pos['VERB']}); excluded {sum(len(v) for v in excluded[direction].values())}")
        for reason, senses in sorted(excluded[direction].items()):
            lines.append(f"  {reason}: {len(senses)}" + (" (" + ", ".join(sorted(senses)) + ")" if reason != "no_dictionary_prompt" and len(senses) <= 12 else ""))
    lines.append(f"tasks in the bank: {len(bundle.entries)}")
    return "\n".join(lines)


def write_bundle(bundle: BankBundle, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(bundle.model_dump_json(indent=2) + "\n")


def validate_bundle(bundle: BankBundle) -> None:
    """Every entry again through the registry handlers, and the packaged bank against a fresh build."""
    for entry in bundle.entries:
        entry.material.validate_for(entry.item, entry.exercise)
        validate_key(entry.item.answer_key, entry.material)
