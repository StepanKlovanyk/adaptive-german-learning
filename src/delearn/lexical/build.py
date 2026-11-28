"""Deterministic bank of stacked lexical tasks, built from the packaged inventory and lexical facts; no network, no model calls.

Units and tasks:

* gender, plural, auxiliary, Partizip II, Präteritum: one plain item per noun or verb lemma (the auxiliary per sense
  when the dictionary lists both for the lemma), shown as a choice and derivable as typing;
* frame: one item per verb sense that governs a preposition (typing) with a one-slot task whose controls are the
  preposition and, for a two-way preposition, the case;
* article + noun and verb meaning + frame: a two-slot task on a translation anchor; the anchor's controls are the
  lexeme (and for a verb whether ``sich`` stands), the attached slot is the article or the frame.

A noun or sense that cannot be served safely is excluded with a named reason; nothing is served unchecked.
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from importlib.resources import files
from pathlib import Path
from urllib.parse import quote

from delearn.api.models import BankBundle, BankEntry, Material
from delearn.domain.boundaries import contract_hash, template_hash
from delearn.domain.contracts import (
    AnswerKey, Constraint, Exercise, Morph, SourceRef, Span, TaggedDistractor, TaskBankItem, ValidationStage, UnitRef, require,
)
from delearn.domain.kinds import LATEST
from delearn.domain.task import ONE_SLOT_ID, Slot, SubChoice, Task, task_from_bank
from delearn.lexical.judgements import Judgements, load_judgements
from delearn.lexical.leak import LeakRefused, certify_composite, gender_by_suffix, leak_findings, option_groups
from delearn.lexical.models import (
    ARTICLES, CASES, CELL_PREFIX, DOMAINS, REFLEXIVE, Composite, LexicalMaterial, OptionCertificate, preposition_class,
)
from delearn.lexical.options import form_foils, option, public, shuffled
from delearn.lexicon.build import ARTICLE
from delearn.lexicon.facts import LexicalFacts, SenseFacts, inventory_sha256, load_facts
from delearn.lexicon.models import Inventory, Lemma, Sense
from delearn.lexicon.topics import LexicalTopics, load_topics
from delearn.repro import ROOT, digest
from delearn.translation.build import (
    INVENTORY_PATH, digest_of_inventory, german_key, load_curation, load_inventory, plan as translation_plan, sense_topics, sourced,
    task_entry as anchor_entry,
)
from delearn.translation.check import normalize_uk

DEFAULT_OUTPUT = ROOT / "src/delearn/data/lexical-bank.json"
FACTS_PATH = files("delearn").joinpath("data/lexical-facts.json")
STAGE_REVISION = "lexical_key_v1"
SEPARATOR = " — "
HAT = {"haben": "hat", "sein": "ist"}
SHAPES = ("gender", "plural", "aux", "part2", "praet", "praes", "frame", "article_noun", "verb_frame", "extra_noun")
# The base bank (lexical-bank.json) has every shape but the stem-changing Präsens; the extra bank has that shape alone.
# The extra bank also holds the gender items of a few nouns that the inventory does not have (data/lexical-extra-nouns.json).
PROFILES = {"base": tuple(s for s in SHAPES if s not in ("praes", "extra_noun")), "extra": ("praes", "extra_noun")}
EXTRA_NOUNS_PATH = files("delearn").joinpath("data/lexical-extra-nouns.json")
EXTRA_OUTPUT = ROOT / "src/delearn/data/lexical-extra-bank.json"


def facts_digest() -> str:
    return inventory_sha256(FACTS_PATH.read_bytes())


class Build:
    """The inputs of one build and the entries and exclusions it has produced so far."""

    def __init__(self, inventory: Inventory, facts: LexicalFacts, served: dict, table: LexicalTopics, judgements: Judgements, profile: str = "base"):
        self.inventory, self.facts, self.served, self.table, self.profile = inventory, facts, served, table, profile
        judgements.check(inventory, facts)
        self.judgements, self.judge, self.excluded_units = judgements.senses, judgements.judge.identity, judgements.excluded_units
        self.inventory_sha, self.facts_sha = digest_of_inventory(), facts_digest()
        require(facts.inventory_sha256 == self.inventory_sha, "The lexical facts were built from another inventory")
        self.lemmas = {(row.pos, row.lemma): row for row in inventory.lemmas}
        self.forms = {(f.pos, f.lemma): f for f in facts.lemmas}
        self.sense_facts = {s.sense_id: s for s in facts.senses}
        self.senses: dict[tuple[str, str], list[Sense]] = defaultdict(list)
        for sense in inventory.senses:
            self.senses[(sense.pos, sense.lemma)].append(sense)
        self.entries: dict[str, list[BankEntry]] = {shape: [] for shape in SHAPES}
        self.excluded: dict[str, dict[str, list[str]]] = {shape: defaultdict(list) for shape in SHAPES}
        self.aux_checks: list[tuple[str, str, str, str]] = []
        self.anchors, self.anchor_exclusions = self.anchor_prompts()
        self.extra_nouns: dict[tuple[str, str], dict] = {}
        self.extra_license = self.extra_attribution = ""

    def anchor_prompts(self) -> tuple[dict[str, tuple[Sense, str, str | None]], dict[str, str]]:
        """The Ukrainian prompt that anchors each sense, with the judge when a model wrote it; the reason for each sense left out.

        A dictionary prompt anchors as it is. A model-written one anchors only when the judge accepted it, and a prompt that two
        anchors would share anchors neither."""
        anchors = {i: (sense, prompt, None) for i, (sense, prompt) in self.served["uk_de"].items()}
        excluded = {}
        for sense in self.inventory.senses:
            row = self.judgements.get(sense.sense_id)
            if sense.sense_id in anchors or row is None:
                continue
            if row.prompt.accepted:
                anchors[sense.sense_id] = (sense, sense.uk_to_de_prompts[0].value, self.judge)
            else:
                excluded[sense.sense_id] = "prompt_rejected_by_judge"
        shared = Counter(normalize_uk(prompt) for _, prompt, _ in anchors.values())
        for sense_id, (_, prompt, judge) in list(anchors.items()):
            if judge is not None and shared[normalize_uk(prompt)] > 1:
                del anchors[sense_id]
                excluded[sense_id] = "duplicate_prompt"
        return anchors, excluded

    def exclude(self, shape: str, reason: str, name: str) -> None:
        self.excluded[shape][reason].append(name)

    def sense_dependent(self, units) -> bool:
        """Whether any of the units has a fact that depends on the sense, so no task may ask it."""
        return any(u.unit_id in self.excluded_units for u in units)

    def topics(self, pos: str, lemma: str) -> list[str]:
        """The topics of the lemma's row in the reviewed table; a lemma without a row is an error."""
        return self.table.of(pos, lemma)

    def source(self, unit_id: str, lemma: str) -> SourceRef:
        if ("NOUN", lemma) in self.extra_nouns:
            raw = EXTRA_NOUNS_PATH.read_bytes()
            return SourceRef(dataset="lexical-extra-nouns", release="schema 1.0", record_id=unit_id, artifact_sha256=hashlib.sha256(raw).hexdigest(),
                             license_id=self.extra_license, attribution=self.extra_attribution, uri=self.extra_nouns[("NOUN", lemma)]["source"])
        return SourceRef(dataset="lexical-facts", release=f"schema {self.facts.schema_version}", record_id=unit_id, artifact_sha256=self.facts_sha,
                         license_id=self.facts.license, attribution=self.facts.attribution, uri="https://de.wiktionary.org/wiki/" + quote(lemma))


def closed_options(slot_id: str, sub_id: str | None, fact: str, expected: str, facts_sha: str) -> list[OptionCertificate]:
    evidence = {"expected": [expected], "domain": list(DOMAINS[fact])}
    return [option(slot_id, sub_id, fact, value, correct=value == expected, rule_id="dictionary_key" if value == expected else "closed_domain_foil",
                   evidence=evidence, facts_sha256=facts_sha) for value in DOMAINS[fact]]


def form_options(slot_id: str, fact: str, key: str, base: list[str], known: set[str], facts_sha: str) -> list[OptionCertificate] | None:
    """The key and three wrong forms, or None when the rules find fewer than three."""
    wrong = form_foils(fact, base, key, known, 3)
    if len(wrong) < 3:
        return None
    evidence = {"expected": [key], "base": base, "known_forms": sorted(known)}
    return [option(slot_id, None, fact, key, correct=True, rule_id="dictionary_key", evidence=evidence, facts_sha256=facts_sha),
            *(option(slot_id, None, fact, form, correct=False, rule_id=rule, evidence=evidence, facts_sha256=facts_sha) for rule, form in wrong)]


def preposition_options(slot_id: str, sense_id: str, facts_sha: str, preposition: str, wrong: list[str], judge: str) -> list[OptionCertificate]:
    evidence = {"expected": [preposition], "class": [preposition_class(preposition)], "not_accepted": sorted(wrong), "provenance": ["ai"],
                "judge": [judge]}
    chosen = sorted(wrong, key=lambda p: digest([sense_id, p]))[:3]
    return [option(slot_id, "preposition", "preposition", preposition, correct=True, rule_id="dictionary_key", evidence=evidence, facts_sha256=facts_sha),
            *(option(slot_id, "preposition", "preposition", p, correct=False, rule_id="preposition_foil", evidence=evidence, facts_sha256=facts_sha)
              for p in chosen)]


def lexical_entry(build: Build, *, kind: str, pos: str, lemma: str, form_id: str, prompt: str, suffix: str, answer: str, variants: list[str],
                  display: str, options: list[OptionCertificate], case: str | None = None, features: tuple[str, ...] = ("licensed_form",),
                  seconds: float = 12.0, judge: str | None = None) -> BankEntry:
    """One bank item of a lexical kind. Options, when given, are the item's choices; without them the item is typing only."""
    slot_kind = LATEST.slot(kind)
    lemma_id = f"de:{pos}:{lemma}"
    unit = UnitRef(unit_id=f"{lemma_id}|{form_id}", lemma_id=lemma_id, lemma=lemma, form_id=form_id, form=Morph(pos=pos))
    item_id = f"lx-{slot_kind.unit_kind}-{digest(unit.unit_id)[:20]}"
    topics = build.topics(pos, lemma)
    source = build.source(unit.unit_id, lemma)
    cell = CELL_PREFIX + item_id
    answers = sorted({answer, *variants})
    constraint = Constraint(
        constraint_id=item_id + ":constraint", skill=kind, kind=slot_kind.constraint_kind, target_lemma_id=lemma_id, lookup_lemma_ids=[lemma_id],
        assessed_feature_names=list(features), expected_cells=[cell], expected_morph=Morph(pos=pos), fixed_context_spans=[],
        construction="lexical", evidence_sources=[source])
    sentence = prompt + answer + suffix
    options = [o.model_copy(update={"slot_id": ONE_SLOT_ID}) for o in options]
    tags = [TaggedDistractor(choice_id=o.choice_id, surface=o.surface, violated_skills=[], violated_constraint_ids=[], rule_id=o.rule_id,
                             certificate_sha256=digest(o.model_dump(mode="json")), grammar_status="invalid") for o in options if not o.correct]
    key = AnswerKey(
        key_id=item_id + ":key", exercise_id=item_id, revision=1, canonical_sentence=sentence,
        gap_span=Span(start=len(prompt), end=len(prompt) + len(answer)), canonical_answer=answer, accepted_answers=answers,
        accepted_cell_ids=[cell], target_units=[unit], tested_constraints=[constraint], incidental_skills=[], distractors=tags,
        dictionary_manifest_sha256=build.facts_sha, contract_sha256="0" * 64)
    key = key.model_copy(update={"contract_sha256": contract_hash(key)})
    exercise = Exercise(
        exercise_id=item_id, revision=1, presentation_id="template", format="multiple_choice" if options else "type_form",
        sentence_with_marker=key.masked_sentence(), instruction_code=slot_kind.instruction_code, target_lemma=lemma if slot_kind.lemma_hint else None,
        choices=public(shuffled(options, item_id)), topics=topics, attribution=[build.facts.attribution], estimated_seconds=seconds, expires_at_ms=None)
    template = template_hash(exercise)
    stage = ValidationStage(
        item_revision=1, contract_sha256=key.contract_sha256, resource_manifest_sha256=build.facts_sha, exercise_template_sha256=template,
        stage="contract", revision=STAGE_REVISION, result="pass", reason_codes=[], elapsed_ms=0, llm_call_id=None, evidence_artifact_sha256=None)
    item = TaskBankItem(
        item_id=item_id, revision=1, exercise_template_sha256=template, answer_key=key, source_kind="lexical_inventory", sources=[source],
        status="ready", validation=[stage], target_skill=kind, topics=topics, source_sentence_cluster_id=item_id, generator_call_id=None,
        judge_model_identity=judge, created_at_ms=0, updated_at_ms=0, quarantine_reason=None)
    material = Material(cells=[], manifest_sha256=build.facts_sha, licenses=[], lexical=LexicalMaterial(
        kind=kind, prompt=prompt, suffix=suffix, display=display, case=case, facts_sha256=build.facts_sha,
        options=sorted(options, key=lambda o: o.choice_id)))
    material.validate_for(item, exercise)
    return BankEntry(item=item, exercise=exercise, material=material)


def refused(entry: BankEntry) -> list[str]:
    """Codes under which the leak check refuses a plain lexical item."""
    item, exercise, lexical = entry.item, entry.exercise, entry.material.lexical
    cases = {ONE_SLOT_ID: lexical.case} if lexical.case else {}
    groups = {(ONE_SLOT_ID, None): list(lexical.options)} if lexical.options else {}
    return sorted({code for code, _ in leak_findings(task_from_bank(item, exercise), groups, "", cases)})


def keep(build: Build, shape: str, name: str, entry: BankEntry | None, reason: str | None = None) -> BankEntry | None:
    """Collect an entry unless the leak check refuses it; the exclusion carries the refusing codes."""
    if entry is None:
        build.exclude(shape, reason, name)
        return None
    if build.sense_dependent(entry.item.answer_key.target_units):
        build.exclude(shape, "sense_dependent_fact", name)
        return None
    codes = refused(entry)
    if codes:
        build.exclude(shape, "+".join(codes), name)
        return None
    build.entries[shape].append(entry)
    return entry


def gloss_of(build: Build, lemma: str) -> str:
    for sense in build.senses[("NOUN", lemma)]:
        for fact in sense.de_to_uk_answers:
            if sourced(fact):
                return fact.value + SEPARATOR
    return ""


def add_gender(build: Build) -> dict[str, BankEntry]:
    found = {}
    for row in build.inventory.lemmas:
        if row.pos != "NOUN":
            continue
        gender = row.noun.gender.value
        predicted = gender_by_suffix(row.lemma)
        require(predicted in (None, gender), f"{row.lemma}: the ending predicts {predicted}, the dictionary says {gender}")
        article = ARTICLE[gender]
        entry = None
        if predicted is None:
            entry = lexical_entry(
                build, kind="lex_gender", pos="NOUN", lemma=row.lemma, form_id="gender.v1", prompt=gloss_of(build, row.lemma), suffix=" " + row.lemma,
                answer=article, variants=[], display=f"{article} {row.lemma}",
                options=closed_options(ONE_SLOT_ID, None, "gender", article, build.facts_sha))
        else:
            build.exclude("gender", "gender_not_settled_by_suffix", row.lemma)
            continue
        if keep(build, "gender", row.lemma, entry):
            found[row.lemma] = entry
    return found


def add_extra_nouns(build: Build) -> None:
    """Gender items of the nouns in data/lexical-extra-nouns.json, whose gender and gloss are the dictionary's own."""
    raw = json.loads(EXTRA_NOUNS_PATH.read_text(encoding="utf-8"))
    build.extra_license, build.extra_attribution = raw["license"], raw["attribution"]
    for row in raw["nouns"]:
        lemma = row["lemma"]
        require(gender_by_suffix(lemma) is None, f"{lemma}: the ending predicts a gender, so the noun has no lexical gender unit")
        require((("NOUN", lemma)) not in build.lemmas, f"{lemma} is in the inventory")
        require(sorted(row["topics"]) == build.table.of("NOUN", lemma), f"{lemma}: the topics here differ from the row of lexical-topics.json")
        build.extra_nouns[("NOUN", lemma)] = row
        article = ARTICLE[row["gender"]]
        entry = lexical_entry(
            build, kind="lex_gender", pos="NOUN", lemma=lemma, form_id="gender.v1", prompt=row["gloss_uk"] + SEPARATOR, suffix=" " + lemma,
            answer=article, variants=[], display=f"{article} {lemma}",
            options=closed_options(ONE_SLOT_ID, None, "gender", article, build.facts_sha))
        keep(build, "extra_noun", lemma, entry)


def add_plural(build: Build) -> None:
    for row in build.inventory.lemmas:
        if row.pos != "NOUN":
            continue
        plural = row.noun.plural
        if plural.value == "(no plural)" or not sourced(plural):
            build.exclude("plural", "no_dictionary_plural", row.lemma)
            continue
        if plural.value == row.lemma:
            build.exclude("plural", "key_visible", row.lemma)
            continue
        forms = build.forms[("NOUN", row.lemma)]
        known = {*forms.known_forms, *forms.plural_variants, row.lemma}
        options = form_options(ONE_SLOT_ID, "plural", plural.value, [row.lemma], known, build.facts_sha)
        entry = None if options is None else lexical_entry(
            build, kind="lex_plural", pos="NOUN", lemma=row.lemma, form_id="plural.v1",
            prompt=f"{ARTICLE[row.noun.gender.value]} {row.lemma}{SEPARATOR}множина: ", suffix="", answer=plural.value,
            variants=[v for v in forms.plural_variants if v != plural.value], display=plural.value, options=options)
        keep(build, "plural", row.lemma, entry, "too_few_distractors")


def sense_form(sense: Sense) -> str:
    return sense.sense_id.split("#", 1)[1].replace("-", ".")


def add_verb_forms(build: Build) -> None:
    """Auxiliary, Partizip II and Präteritum units of every verb lemma; the auxiliary per sense when the entry lists both."""
    for row in build.inventory.lemmas:
        if row.pos != "VERB":
            continue
        verb, forms = row.verb, build.forms[("VERB", row.lemma)]
        known = {*forms.known_forms, row.lemma}
        listed = forms.listed_auxiliaries
        if len(listed) <= 1:
            # One auxiliary listed (or none, then the curated value stands): the inventory value must be that one.
            value = verb.perfekt_aux.value
            ok = value in listed if listed else verb.perfekt_aux.provenance.kind == "curated"
            build.aux_checks.append((row.lemma, value, "/".join(listed) or "-", "ok" if ok else "DISAGREE"))
            require(ok, f"{row.lemma}: perfekt_aux {value} differs from the dictionary's {listed}")
            units = [(f"aux.v1", row.lemma, value, None)]
        else:
            units = []
            for sense in build.senses[("VERB", row.lemma)]:
                resolved = build.sense_facts[sense.sense_id].aux
                build.aux_checks.append((sense.sense_id, resolved.value or "-", "/".join(listed), resolved.exclusion or "resolved"))
                if resolved.value is None:
                    build.exclude("aux", resolved.exclusion, sense.sense_id)
                else:
                    units.append((f"aux.{sense_form(sense)}.v1", f"{row.lemma} ({sense.uk_to_de_prompts[0].value})", resolved.value, sense))
        for form_id, shown, value, sense in units:
            name = form_id + ":" + row.lemma
            # A sense-owned item shows the sense's Ukrainian prompt: model-written text is shown only with the judge's accepting verdict.
            judge = None
            if sense is not None and not sourced(sense.uk_to_de_prompts[0]):
                verdict = build.judgements.get(sense.sense_id)
                if verdict is None or not verdict.prompt.accepted:
                    build.exclude("aux", "prompt_not_judged" if verdict is None else "prompt_rejected_by_judge", name)
                    continue
                judge = build.judge
            answer = HAT[value]
            keep(build, "aux", name, lexical_entry(
                build, kind="lex_aux", pos="VERB", lemma=row.lemma, form_id=form_id, prompt=f"{shown}{SEPARATOR}er ", suffix=f" {verb.partizip_ii.value}",
                answer=answer, variants=[], display=answer, options=closed_options(ONE_SLOT_ID, None, "aux", answer, build.facts_sha), judge=judge))
        participle = verb.partizip_ii.value
        options = form_options(ONE_SLOT_ID, "part2", participle, [row.lemma, participle], {*known, *forms.participle_variants}, build.facts_sha)
        keep(build, "part2", row.lemma, None if options is None else lexical_entry(
            build, kind="lex_part2", pos="VERB", lemma=row.lemma, form_id="part2.v1", prompt=f"{row.lemma}{SEPARATOR}Partizip II: ", suffix="",
            answer=participle, variants=[v for v in forms.participle_variants if v not in (participle, row.lemma)], display=participle,
            options=options), "too_few_distractors")
        preterite = verb.praeteritum.value
        options = form_options(ONE_SLOT_ID, "praet", preterite, [row.lemma, preterite], {*known, *forms.preterite_variants}, build.facts_sha)
        keep(build, "praet", row.lemma, None if options is None else lexical_entry(
            build, kind="lex_praet", pos="VERB", lemma=row.lemma, form_id="praet.v1", prompt=f"{row.lemma}{SEPARATOR}er/sie/es (Präteritum): ",
            suffix="", answer=preterite, variants=[v for v in forms.preterite_variants if v != preterite], display=preterite, options=options),
            "too_few_distractors")
        change = verb.praesens_stem_change
        if change is not None and build.profile == "extra":
            # The dictionary lists the du and er forms ("fährst, fährt"); the er/sie/es form is the one asked.
            present = change.value.split(", ")[-1]
            options = form_options(ONE_SLOT_ID, "praes", present, [row.lemma, present], known, build.facts_sha)
            keep(build, "praes", row.lemma, None if options is None else lexical_entry(
                build, kind="lex_praes", pos="VERB", lemma=row.lemma, form_id="praes.v1", prompt=f"{row.lemma}{SEPARATOR}er/sie/es (Präsens): ",
                suffix="", answer=present, variants=[], display=present, options=options), "too_few_distractors")


def attached_slot(slot_id: str, kind: str, entry: BankEntry, *, choices=None, sub_choices=None, depends_on: str | None = None) -> Slot:
    key = entry.item.answer_key
    return Slot(slot_id=slot_id, kind=kind, mode="multiple_choice", unit=key.target_units[0], choices=choices or [], key=key,
                depends_on=depends_on, sub_choices=sub_choices or [])


def frame_groups(build: Build, slot_id: str, sense: Sense, frame) -> dict[tuple[str, str | None], list[OptionCertificate]] | None:
    # A preposition the judge rejected is dropped before the options are built.
    verdicts = build.judgements[sense.sense_id].not_accepted
    wrong = [f.value for f in frame.not_accepted if verdicts[f.value].accepted]
    if len(wrong) < 3:
        return None
    groups = {(slot_id, "preposition"): preposition_options(slot_id, sense.sense_id, build.facts_sha, frame.preposition, wrong, build.judge)}
    if preposition_class(frame.preposition) == "two_way":
        groups[(slot_id, "frame_case")] = closed_options(slot_id, "frame_case", "frame_case", frame.case, build.facts_sha)
    return groups


def frame_subs(groups, slot_id: str, kind: str) -> list[SubChoice]:
    return [SubChoice(sub_id=sub, options=len(groups[(slot_id, sub)]), skill=kind, feature=sub, choices=public(shuffled(groups[(slot_id, sub)], slot_id + sub)))
            for sub in ("preposition", "frame_case") if (slot_id, sub) in groups]


def stacked(build: Build, shape: str, name: str, entry: BankEntry, task: Task, groups, typing_shown: str, attached: LexicalMaterial | None,
            cases: dict[str, str]) -> BankEntry | None:
    if build.sense_dependent(slot.unit for slot in task.slots):
        build.exclude(shape, "sense_dependent_fact", name)
        return None
    try:
        certificate = certify_composite(task, groups, typing_shown, cases)
    except LeakRefused as refusal:
        build.exclude(shape, "+".join(refusal.codes), name)
        return None
    composite = Composite(task=task, attached_material=attached, typing_shown=typing_shown, certificate=certificate)
    result = BankEntry(item=entry.item, exercise=entry.exercise, material=entry.material, composite=composite)
    build.entries[shape].append(result)
    return result


def add_frames(build: Build) -> dict[str, BankEntry]:
    """A frame item per governed preposition, with its one-slot task of controls."""
    found = {}
    for sense in build.inventory.senses:
        frame = build.sense_facts[sense.sense_id].frame
        if frame is None:
            continue
        if not build.judgements[sense.sense_id].frame.accepted:
            build.exclude("frame", "frame_rejected_by_judge", sense.sense_id)
            continue
        verb = german_key(sense)
        two_way = preposition_class(frame.preposition) == "two_way"
        features = ("licensed_form", "preposition", *(("frame_case",) if two_way else ()))
        entry = lexical_entry(
            build, kind="lex_frame", pos="VERB", lemma=sense.lemma, form_id=f"frame.{sense_form(sense)}.v1", prompt=f"{verb}{SEPARATOR}", suffix=f" + {frame.case}",
            answer=frame.preposition, variants=[], display=f"{verb} {frame.preposition} + {frame.case}", options=[], case=frame.case, features=features,
            judge=build.judge)
        groups = frame_groups(build, ONE_SLOT_ID, sense, frame)
        if groups is None:
            build.exclude("frame", "too_few_distractors", sense.sense_id)
            continue
        key = entry.item.answer_key
        task = Task(registry_id="kinds_v3", task_id="st-" + digest([entry.item.item_id, "frame"])[:20], revision=1, status="ready",
                    sentence_with_marker=f"{verb}{SEPARATOR}" + "{" + ONE_SLOT_ID + "}",
                    slots=[attached_slot(ONE_SLOT_ID, "lex_frame", entry, sub_choices=frame_subs(groups, ONE_SLOT_ID, "lex_frame"))], bank=None)
        entry = stacked(build, "frame", sense.sense_id, entry, task, groups, f" + {frame.case}", None, {ONE_SLOT_ID: frame.case})
        if entry is not None:
            found[sense.sense_id] = entry
    return found


def meaning_options(build: Build, sense: Sense, groups: dict, slot_id: str) -> str | None:
    """The lexeme and reflexive controls of an anchor slot; the reason when none can be built, else None."""
    mine = {normalize_uk(f.value) for f in sense.de_to_uk_answers if sourced(f)}
    if not mine:
        return "no_dictionary_translation"
    candidates = []
    for other, _ in build.served["uk_de"].values():
        theirs = {normalize_uk(f.value) for f in other.de_to_uk_answers if sourced(f)}
        if other.pos == sense.pos and other.lemma != sense.lemma and theirs and not theirs & mine:
            candidates.append((other, theirs))
    # Prefer foils that agree with the target on the sich control, so the lexeme options do not hint at it.
    candidates.sort(key=lambda c: ((c[0].reflexive_case is None) != (sense.reflexive_case is None), digest([sense.sense_id, c[0].sense_id])))
    chosen, lemmas = [], {sense.lemma}
    for other, theirs in candidates:
        if other.lemma not in lemmas:
            chosen.append((other, theirs))
            lemmas.add(other.lemma)
    if len(chosen) < 3:
        return "too_few_meaning_foils"
    evidence = {"expected": [sense.lemma], "pos": [sense.pos], "target_pos": [sense.pos], "target_translations": sorted(mine)}
    groups[(slot_id, "lexeme")] = [
        option(slot_id, "lexeme", "lexeme", sense.lemma, correct=True, rule_id="dictionary_key", evidence=evidence, facts_sha256=build.facts_sha),
        *(option(slot_id, "lexeme", "lexeme", other.lemma, correct=False, rule_id="meaning_foil", facts_sha256=build.facts_sha,
                 evidence={**evidence, "option_lemma": [other.lemma], "option_translations": sorted(theirs)}) for other, theirs in chosen[:3])]
    if sense.pos == "VERB":
        value = REFLEXIVE[0] if sense.reflexive_case is not None else REFLEXIVE[1]
        groups[(slot_id, "reflexive")] = closed_options(slot_id, "reflexive", "reflexive", value, build.facts_sha)
    return None


def anchor_slot(entry: BankEntry, groups: dict, slot_id: str) -> Slot:
    kind = entry.item.target_skill
    subs = [SubChoice(sub_id=sub, options=len(groups[(slot_id, sub)]), skill=kind, feature=sub, choices=public(shuffled(groups[(slot_id, sub)], slot_id + sub)))
            for sub in ("lexeme", "reflexive") if (slot_id, sub) in groups]
    key = entry.item.answer_key
    return Slot(slot_id=slot_id, kind=kind, mode="multiple_choice", unit=key.target_units[0], choices=[], key=key, sub_choices=subs)


def add_anchored(build: Build, genders: dict[str, BankEntry], frames: dict[str, BankEntry]) -> None:
    for sense in sorted(build.inventory.senses, key=lambda s: s.sense_id):
        noun = sense.pos == "NOUN"
        shape = "article_noun" if noun else "verb_frame"
        attached = genders.get(sense.lemma) if noun else frames.get(sense.sense_id)
        attached_unit = f"de:NOUN:{sense.lemma}|gender.v1" if noun else f"de:VERB:{sense.lemma}|frame.{sense_form(sense)}.v1"
        if attached_unit in build.excluded_units:
            build.exclude(shape, "sense_dependent_fact", sense.sense_id)
            continue
        if attached is None:
            build.exclude(shape, "no_gender_task" if noun else "no_frame", sense.sense_id)
            continue
        if sense.sense_id not in build.anchors:
            build.exclude(shape, build.anchor_exclusions.get(sense.sense_id, "no_anchor"), sense.sense_id)
            continue
        _, prompt, judge = build.anchors[sense.sense_id]
        groups: dict = {}
        if (reason := meaning_options(build, sense, groups, "meaning")) is not None:
            build.exclude(shape, reason, sense.sense_id)
            continue
        item_id = "lx-ukde-" + digest(sense.sense_id)[:20]
        features = ("licensed_form", "lexeme", *(("reflexive",) if not noun else ()))
        base = anchor_entry("uk_de", sense, prompt, sense_topics(sense, build.table), build.inventory, build.inventory_sha, item_id=item_id, features=features, judge=judge)
        lexical = attached.material.lexical
        if noun:
            second = attached_slot("article", "lex_gender", attached, choices=attached.exercise.choices, depends_on="meaning")
            groups[("article", None)] = list(lexical.options)
            sentence, shown, cases = prompt + SEPARATOR + "{article} {meaning}", "", {}
        else:
            frame = build.sense_facts[sense.sense_id].frame
            frame_groups_ = frame_groups(build, "frame", sense, frame)
            second = attached_slot("frame", "lex_frame", attached, sub_choices=frame_subs(frame_groups_, "frame", "lex_frame"), depends_on="meaning")
            groups.update(frame_groups_)
            sentence, shown, cases = prompt + SEPARATOR + "{meaning} {frame}", f" + {frame.case}", {"frame": frame.case}
        task = Task(registry_id="kinds_v3", task_id="st-" + digest([item_id, attached.item.item_id])[:20], revision=1, status="ready",
                    sentence_with_marker=sentence, slots=[anchor_slot(base, groups, "meaning"), second], bank=None)
        stacked(build, shape, sense.sense_id, base, task, groups, shown, attached.material.lexical.model_copy(update={"options": [] if not noun else lexical.options}), cases)


def build_entries(inventory: Inventory, facts: LexicalFacts, judgements: Judgements | None = None, profile: str = "base",
                  table: LexicalTopics | None = None) -> Build:
    served, _ = translation_plan(inventory, load_curation())
    require(profile in PROFILES, f"Unknown lexical profile {profile}")
    build = Build(inventory, facts, served, table or load_topics(), judgements or load_judgements(), profile)
    genders = add_gender(build)
    if profile == "extra":
        add_extra_nouns(build)
    add_plural(build)
    add_verb_forms(build)
    frames = add_frames(build)
    add_anchored(build, genders, frames)
    return build


def build_bundle(inventory: Inventory | None = None, facts: LexicalFacts | None = None,
                 judgements: Judgements | None = None, profile: str = "base", table: LexicalTopics | None = None) -> tuple[BankBundle, Build]:
    build = build_entries(inventory or load_inventory(), facts or load_facts(), judgements, profile, table)
    entries = sorted((e for shape in PROFILES[profile] for e in build.entries[shape]), key=lambda e: (e.composite is not None, e.item.item_id))
    ids = [e.item.item_id for e in entries]
    require(len(set(ids)) == len(ids), "Lexical items must be unique")
    return BankBundle(entries=sorted(entries, key=lambda e: e.item.item_id)), build


def units_of(entry: BankEntry):
    yield from entry.item.answer_key.target_units
    if entry.composite is not None:
        yield from (slot.unit for slot in entry.composite.task.slots)


def report(bundle: BankBundle, build: Build) -> str:
    lines = []
    for shape in SHAPES:
        entries = build.entries[shape]
        excluded = build.excluded[shape]
        lines.append(f"{shape}: {len(entries)} tasks (choice {len(entries)}, typing {len(entries)}); excluded {sum(len(v) for v in excluded.values())}")
        for reason, names in sorted(excluded.items()):
            lines.append(f"  {reason}: {len(names)} ({', '.join(sorted(names)[:12])}{', ...' if len(names) > 12 else ''})")
        if shape in ("article_noun", "verb_frame"):
            judged = sum(1 for e in entries if e.item.judge_model_identity is not None)
            lines.append(f"  prompts: dictionary {len(entries) - judged}, model-written and accepted by {build.judge} {judged}")
    units = {u.unit_id: u for e in bundle.entries for u in units_of(e)}
    kinds = Counter(u.form_id.split(".")[0] if u.form_id.split(".")[0] in {"gender", "plural", "aux", "part2", "praet", "praes", "frame"} else "meaning" for u in units.values())
    lines.append("units per kind: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))
    lines.append(f"entries in the bank: {len(bundle.entries)} (two-slot {sum(1 for e in bundle.entries if e.composite and len(e.composite.task.slots) == 2)})")
    return "\n".join(lines)


def aux_report(build: Build) -> str:
    """Every verb's auxiliary against the dictionary entry: lemma or sense, inventory value, listed auxiliaries, verdict."""
    counts = Counter(verdict for *_, verdict in build.aux_checks)
    rows = [f"  {name}: {value} (dictionary {listed}) {verdict}" for name, value, listed, verdict in build.aux_checks if verdict not in ("ok",)]
    return "auxiliary checks: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + "\n" + "\n".join(rows)


def write_bundle(bundle: BankBundle, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(bundle.model_dump_json(indent=2) + "\n")


def validate_bundle(bundle: BankBundle) -> None:
    """Every entry again through the registry handlers and the composite checks."""
    for entry in bundle.entries:
        entry.material.validate_for(entry.item, entry.exercise)
        require(entry.item.answer_key.dictionary_manifest_sha256 in (digest_of_inventory(), facts_digest()), "Bank pinned to other data")
