"""Re-key the grammar bank onto balanced units: a lexical unit where the fact belongs to the word, a rule cell where it belongs to a rule.

A grammar item names the unit it trains. In the packaged banks a passive item names its host verb (57 units for one rule)
and a preposition item names its noun (54 units for one preposition), while the same fact of a word (its gender, auxiliary,
participle) also has a lexical unit with its own clock. This module maps every item to one balanced unit and keeps the rest
of the entry: the sentence, the gap, the answer, the options, the sources and the validation evidence carried forward.

The mapping is a pure function of the entry and of the packaged lexical units, so it can be run again and inverted:
``rekey_entry`` and ``unrekey_entry`` are exact inverses given the record of the old unit. An item that has no balanced unit
is excluded with a reason, never dropped silently.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files

from delearn.api.models import BankBundle, BankEntry, Material
from delearn.diagnosis.distractors import certify
from delearn.domain.boundaries import contract_hash, template_hash
from delearn.domain.contracts import AnswerKey, Exercise, Morph, TaskBankItem, UnitRef, is_rule_cell, require
from delearn.lexical.leak import gender_by_suffix

METHOD = "unit_rekey_v1"
ARTICLE = {"Masc": "der", "Fem": "die", "Neut": "das"}
# Tier 1 of the preposition cells: the case each preposition governs, and the three that govern two.
GOVERNED = {"mit": ("Dat",), "bei": ("Dat",), "nach": ("Dat",), "von": ("Dat",), "zu": ("Dat",), "aus": ("Dat",),
            "für": ("Acc",), "durch": ("Acc",), "ohne": ("Acc",), "um": ("Acc",),
            "in": ("Dat", "Acc"), "an": ("Dat", "Acc"), "auf": ("Dat", "Acc")}
LEXICAL_FORMS = {"noun_gender": ("gender.v1", "NOUN"), "partizip_ii": ("part2.v1", "VERB"), "perfekt_aux": ("aux.v1", "VERB"),
                 "praeteritum_strong": ("praet.v1", "VERB")}


@dataclass(frozen=True)
class Exclusion:
    item_id: str
    old_unit_id: str
    reason: str


@dataclass(frozen=True)
class Record:
    """What the inverse needs: the old unit of an entry, the new one, and the revision pair."""
    item_id: str
    skill: str
    old_unit: dict
    new_unit_id: str
    old_revision: int
    new_revision: int


def cell(pos: str, lemma: str, form_id: str, **morph) -> UnitRef:
    return UnitRef(unit_id=f"de:{pos}:{lemma}|{form_id}", lemma_id=f"de:{pos}:{lemma}", lemma=lemma, form_id=form_id,
                   form=Morph(pos=pos, **morph))


def lexical_unit(pos: str, lemma: str, form_id: str) -> UnitRef:
    return UnitRef(unit_id=f"de:{pos}:{lemma}|{form_id}", lemma_id=f"de:{pos}:{lemma}", lemma=lemma, form_id=form_id, form=Morph(pos=pos))


class Context:
    """The lexical units the packaged lexical banks define: a grammar fact of such a lemma joins that unit."""

    def __init__(self, units: set[str], answers: dict[str, frozenset[str]] | None = None):
        self.units = units
        # What each lexical unit asks: a contextual item joins a unit only when its answer is the unit's own answer.
        self.answers = answers or {}

    @classmethod
    def packaged(cls) -> Context:
        units, answers = set(), {}
        for name in ("lexical-bank.json", "lexical-extra-bank.json"):
            bundle = BankBundle.model_validate_json(files("delearn").joinpath("data/" + name).read_text(encoding="utf-8"))
            for e in bundle.entries:
                for u in e.item.answer_key.target_units:
                    units.add(u.unit_id)
                    answers[u.unit_id] = answers.get(u.unit_id, frozenset()) | frozenset(e.item.answer_key.accepted_answers)
        return cls(units, answers)

    def has(self, unit: UnitRef) -> bool:
        return unit.unit_id in self.units

    def asks(self, unit: UnitRef, answer: str) -> bool:
        """True when the lexical unit's own task has this answer."""
        return answer in self.answers.get(unit.unit_id, frozenset())


def preposition_of(key: AnswerKey) -> str:
    """The word before the gap, which is the governing preposition of a case item."""
    before = key.canonical_sentence[:key.gap_span.start].split()
    return before[-1].strip(",.;:!?\"'()").lower() if before else ""


def target_unit(entry: BankEntry, context: Context) -> UnitRef | str:
    """The balanced unit of an entry, or the reason it has none."""
    key, skill = entry.item.answer_key, entry.item.target_skill
    constraint = key.tested_constraints[0]
    morph = constraint.expected_morph
    host = constraint.target_lemma_id.split(":", 2)[2]
    if skill in LEXICAL_FORMS:
        form_id, pos = LEXICAL_FORMS[skill]
        unit = lexical_unit(pos, host, form_id)
        if skill == "noun_gender" and not context.has(unit):
            article = gender_by_suffix(host)
            if article is None:
                return "noun_without_lexical_unit_or_suffix_rule"
            if article != morph.gender:
                return "suffix_rule_contradicts_the_item"
            return cell("OTHER", f"suffix.{ARTICLE[article]}", "rule.gender.suffix.v1", gender=article)
        return unit if context.has(unit) else "lemma_outside_the_lexical_inventory"
    if skill == "praesens_form":
        stem = lexical_unit("VERB", host, "praes.v1")
        # The lexical unit is the er/sie/es form of a stem-change verb: another person trains the regular ending, not that fact.
        if context.has(stem) and (morph.person, morph.number) == (3, "Sing") and context.asks(stem, key.canonical_answer):
            return stem
        if (morph.person, morph.number) not in {(1, "Sing"), (2, "Sing"), (3, "Sing"), (1, "Plur"), (2, "Plur"), (3, "Plur")}:
            return "person_outside_the_present_cells"
        if _stem_changes(key, host):
            return "stem_change_verb_outside_the_lexical_inventory"
        number = "sing" if morph.number == "Sing" else "plur"
        return cell("OTHER", "praesens.regular", f"rule.praes.p{morph.person}.{number}.v1", person=morph.person, number=morph.number,
                    tense="Pres", verb_form="Fin")
    if skill == "passive_aux":
        tense, number = ("pres" if morph.tense == "Pres" else "past"), ("sing" if morph.number == "Sing" else "plur")
        if morph.person != 3 or morph.tense not in ("Pres", "Past"):
            return "passive_form_outside_the_four_cells"
        return cell("AUX", "werden", f"rule.passive.{tense}.p3.{number}.v1", auxiliary="werden", person=3, number=morph.number,
                    tense=morph.tense, verb_form="Fin")
    if skill == "prep_case":
        preposition = preposition_of(key)
        if preposition not in GOVERNED or morph.case not in GOVERNED[preposition]:
            return "preposition_outside_tier_one"
        return cell("OTHER", preposition, f"rule.prep.{morph.case.lower()}.v1", case=morph.case)
    return "no_balanced_unit_for_the_skill"


def _stem_changes(key: AnswerKey, host: str) -> bool:
    """A present form whose vowel differs from the infinitive's is a stem change (fährt, liest)."""
    stem = host[:-2] if host.endswith("en") else host[:-1]
    return not key.canonical_answer.startswith(stem)


def _stages(item: TaskBankItem, revision: int, key: AnswerKey, template: str, *, forward: bool) -> list:
    """The validation evidence carried over unchanged in content: only its bindings move, and the label records that."""
    prefix = METHOD + ":"
    out = []
    for stage in item.validation:
        label = prefix + stage.revision if forward else stage.revision.removeprefix(prefix)
        reasons = [*stage.reason_codes, METHOD] if forward else [r for r in stage.reason_codes if r != METHOD]
        out.append({**stage.model_dump(), "item_revision": revision, "contract_sha256": key.contract_sha256,
                    "exercise_template_sha256": template, "revision": label, "reason_codes": reasons})
    return out


def _rebuild(entry: BankEntry, unit: UnitRef, revision: int, *, forward: bool) -> BankEntry:
    item, exercise, material = entry.item, entry.exercise, entry.material
    lexicon = material.lexicon()
    key_data = {**item.answer_key.model_dump(), "revision": revision, "target_units": [unit.model_dump()], "distractors": []}
    key = AnswerKey.model_validate({**key_data, "contract_sha256": contract_hash(AnswerKey.model_validate(key_data))})
    tags, certificates = [], []
    for old in item.answer_key.distractors:
        tag, certificate = certify(key, old.surface, old.choice_id, lexicon, rules=material.rules)
        # The options are the item's own: a changed unit may not change why an option is wrong.
        require((tag.rule_id, tag.violated_skills, tag.grammar_status) == (old.rule_id, old.violated_skills, old.grammar_status),
                "A re-keyed option changed its diagnosis")
        tags.append(tag)
        certificates.append(certificate)
    key_data = {**key.model_dump(), "distractors": [t.model_dump() for t in tags]}
    key = AnswerKey.model_validate({**key_data, "contract_sha256": contract_hash(AnswerKey.model_validate(key_data))})
    new_exercise = Exercise.model_validate({**exercise.model_dump(), "revision": revision})
    template = template_hash(new_exercise)
    new_item = TaskBankItem.model_validate({**item.model_dump(), "revision": revision, "answer_key": key,
                                            "exercise_template_sha256": template,
                                            "validation": _stages(item, revision, key, template, forward=forward)})
    new_material = Material.model_validate({**material.model_dump(), "certificates": [c.model_dump() for c in certificates]})
    new_material.validate_for(new_item, new_exercise)
    return BankEntry(item=new_item, exercise=new_exercise, material=new_material)


def rekey_entry(entry: BankEntry, context: Context) -> tuple[BankEntry, Record] | Exclusion:
    old = entry.item.answer_key.target_units[0]
    target = target_unit(entry, context)
    if isinstance(target, str):
        return Exclusion(entry.item.item_id, old.unit_id, target)
    revision = entry.item.revision + 1
    new = _rebuild(entry, target, revision, forward=True)
    return new, Record(entry.item.item_id, entry.item.target_skill, old.model_dump(), target.unit_id, entry.item.revision, revision)


def unrekey_entry(entry: BankEntry, record: Record) -> BankEntry:
    """The exact inverse of rekey_entry, given the record of the old unit."""
    require(entry.item.item_id == record.item_id and entry.item.revision == record.new_revision, "Record belongs to another entry")
    return _rebuild(entry, UnitRef.model_validate(record.old_unit), record.old_revision, forward=False)


def rekey_bundle(bundle: BankBundle, context: Context) -> tuple[BankBundle, list[Record], list[Exclusion]]:
    entries, records, excluded = [], [], []
    for entry in bundle.entries:
        result = rekey_entry(entry, context)
        if isinstance(result, Exclusion):
            excluded.append(result)
        else:
            entries.append(result[0])
            records.append(result[1])
    require(len(bundle.entries) == len(entries) + len(excluded), "An entry was neither re-keyed nor excluded")
    return BankBundle(entries=entries), records, excluded
