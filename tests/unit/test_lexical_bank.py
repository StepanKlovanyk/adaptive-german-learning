"""The lexical bank: deterministic build, the facts it rests on, option certificates, kinds_v3 and the bundle export."""
import json
from importlib.resources import files

import pytest
from pydantic import ValidationError

from delearn.api.models import BankBundle, BankEntry
from delearn.app_setup.bank_bundle import export_bundle
from delearn.app_setup.model import catalog
from delearn.domain.handlers import check_support, handlers
from delearn.domain.kinds import CURRENT, KINDS_V2, KINDS_V3, LATEST, home, registry
from delearn.domain.slot_credit import credit_task
from delearn.learning.state import initial, task_projections
from delearn.lexical.build import SHAPES, build_bundle, build_entries, report, units_of, validate_bundle
from delearn.lexical.judgements import load_judgements
from delearn.lexical.leak import SUFFIX_GENDER, gender_by_suffix, option_groups
from delearn.lexical.models import OptionCertificate, preposition_class
from delearn.lexical.options import built_form, composition_problems, form_foils, verify_option
from delearn.lexicon.facts import (
    AuxCuration, FrameCuration, inventory_sha256, load_facts, load_frame_curation, parse_frame, resolve_aux, validate_facts,
)
from delearn.lexicon.models import Fact, Inventory, Provenance
from delearn.translation.build import digest_of_inventory, inventory_bytes, load_inventory
from tests.slot_support import answer_atoms, make_event, reducer_for

INVENTORY, FACTS, JUDGEMENTS = load_inventory(), load_facts(), load_judgements()
BUNDLE, BUILD = build_bundle(INVENTORY, FACTS)
LEXICAL_KINDS = ("lex_gender", "lex_plural", "lex_aux", "lex_part2", "lex_praet", "lex_frame")
DICTIONARY = Provenance(kind="wiktionary-de", source="test")
FRAME_SENSES = {s.sense_id for s in FACTS.senses if s.frame is not None}


def of_shape(shape):
    return BUILD.entries[shape]


def packaged(name):
    return files("delearn").joinpath(f"data/{name}.json").read_text(encoding="utf-8")


def with_dictionary_prompts(sense_ids):
    """The inventory with the Ukrainian prompts of some senses made dictionary-sourced, so that they become anchors."""
    def fixed(sense):
        data = sense.model_dump()
        if sense.sense_id in sense_ids:
            data["uk_to_de_prompts"] = [{**p, "provenance": DICTIONARY.model_dump()} for p in data["uk_to_de_prompts"]]
        return data
    return Inventory.model_validate({**INVENTORY.model_dump(), "senses": [fixed(s) for s in INVENTORY.senses]})


def test_two_builds_and_the_packaged_bank_are_the_same_bytes():
    again, _ = build_bundle(INVENTORY, FACTS)
    text = packaged("lexical-bank")
    assert again.model_dump_json(indent=2) == BUNDLE.model_dump_json(indent=2)
    assert text == BUNDLE.model_dump_json(indent=2) + "\n"
    assert [e.item.item_id for e in BUNDLE.entries] == sorted(e.item.item_id for e in BUNDLE.entries)
    validate_bundle(BankBundle.model_validate_json(text))


def test_the_other_packaged_banks_keep_their_bytes_with_the_new_optional_fields():
    for name in ("work-bank", "dtz-bank", "translation-bank"):
        text = packaged(name)
        assert json.loads(BankBundle.model_validate_json(text).model_dump_json()) == json.loads(text)


def test_the_report_counts_tasks_per_shape_and_mode_and_every_exclusion_with_its_reason():
    text = report(BUNDLE, BUILD)
    assert set(SHAPES) == set(BUILD.entries)
    for shape in SHAPES:
        count = len(of_shape(shape))
        excluded = sum(len(names) for names in BUILD.excluded[shape].values())
        assert f"{shape}: {count} tasks (choice {count}, typing {count}); excluded {excluded}" in text
    assert sum(len(of_shape(s)) for s in SHAPES) == len(BUNDLE.entries)
    assert "units per kind:" in text and f"entries in the bank: {len(BUNDLE.entries)}" in text
    assert set(BUILD.excluded["gender"]) == {"gender_not_settled_by_suffix"}
    assert set(BUILD.excluded["plural"]) == {"key_visible", "no_dictionary_plural", "sense_dependent_fact", "too_few_distractors"}
    assert BUILD.excluded["aux"] == {
        "prompt_rejected_by_judge": ["aux.move.to.v1:ziehen"], "sense_dependent_fact": ["aux.v1:einziehen"],
        "sources_disagree": ["abfahren#drive-along-route"]}
    assert BUILD.excluded["plural"]["no_dictionary_plural"] == ["Arbeitssuche", "Gepäck", "Kleidung", "Unterricht"]


def test_plain_items_are_a_choice_and_typing_and_every_gender_noun_is_either_served_or_excluded_by_ending():
    nouns = {row.lemma: row.noun.gender.value for row in INVENTORY.lemmas if row.pos == "NOUN"}
    served = {e.item.answer_key.target_units[0].lemma for e in of_shape("gender")}
    assert served | set(BUILD.excluded["gender"]["gender_not_settled_by_suffix"]) == set(nouns)
    assert served.isdisjoint(BUILD.excluded["gender"]["gender_not_settled_by_suffix"])
    for entry in of_shape("gender"):
        assert entry.exercise.format == "multiple_choice" and len(entry.exercise.choices) == 3
        lemma = entry.item.answer_key.target_units[0].lemma
        assert entry.item.answer_key.canonical_answer == {"Masc": "der", "Fem": "die", "Neut": "das"}[nouns[lemma]]
    for shape in ("plural", "aux", "part2", "praet"):
        assert of_shape(shape) and all(len(e.exercise.choices) == 4 or shape == "aux" for e in of_shape(shape))
    assert all(len(e.exercise.choices) == 2 for e in of_shape("aux"))


def test_the_ending_table_agrees_with_every_dictionary_gender():
    for row in INVENTORY.lemmas:
        if row.pos == "NOUN" and gender_by_suffix(row.lemma) is not None:
            assert gender_by_suffix(row.lemma) == row.noun.gender.value, row.lemma
    assert all(ending == ending.casefold() for endings in SUFFIX_GENDER.values() for ending in endings)
    endings = [e for endings in SUFFIX_GENDER.values() for e in endings]
    assert len(endings) == len(set(endings))


def test_plural_equal_to_singular_is_refused_as_a_visible_key():
    same = {row.lemma for row in INVENTORY.lemmas if row.pos == "NOUN" and row.noun.plural.value == row.lemma}
    assert same == set(BUILD.excluded["plural"]["key_visible"]) == {"Bürger", "Computer", "Drucker", "Gemüse", "Hausmeister", "Schlüssel", "Schüler"}


def test_every_verb_auxiliary_is_checked_against_the_dictionary_entry():
    verbs = [row for row in INVENTORY.lemmas if row.pos == "VERB"]
    assert len(verbs) == 117
    by_lemma = {(f.pos, f.lemma): f for f in FACTS.lemmas}
    checked = {name for name, *_ in BUILD.aux_checks}
    for row in verbs:
        listed = by_lemma[("VERB", row.lemma)].listed_auxiliaries
        if len(listed) <= 1:
            assert row.lemma in checked
            assert not listed or row.verb.perfekt_aux.value in listed
        else:
            assert all(s.sense_id in checked for s in INVENTORY.senses if s.pos == "VERB" and s.lemma == row.lemma)
    assert all(verdict in ("ok", "resolved", "sources_disagree") for *_, verdict in BUILD.aux_checks)
    resolved = {s.sense_id: s.aux.value for s in FACTS.senses if s.aux is not None and s.aux.value}
    assert resolved == {"fahren#go-by-vehicle": "sein", "heizen#heat": "haben", "laufen#function": "sein",
                        "umziehen#move-house": "sein", "ziehen#move-to": "sein"}


def test_a_sense_level_auxiliary_names_the_sense_and_the_lemma_level_one_does_not():
    senses = {s.sense_id: s for s in INVENTORY.senses}
    by_form = {"aux.go.by.vehicle.v1": "fahren#go-by-vehicle", "aux.heat.v1": "heizen#heat", "aux.function.v1": "laufen#function",
               "aux.move.house.v1": "umziehen#move-house"}
    entries = {e.item.answer_key.target_units[0].form_id: e for e in of_shape("aux")}
    assert set(by_form) | {"aux.v1"} == set(entries)
    assert "(" not in entries["aux.v1"].exercise.sentence_with_marker and entries["aux.v1"].item.judge_model_identity is None
    for form_id, sense_id in by_form.items():
        prompt = senses[sense_id].uk_to_de_prompts[0]
        assert prompt.provenance.kind == "ai" and f"({prompt.value})" in entries[form_id].exercise.sentence_with_marker
        assert entries[form_id].item.judge_model_identity == "openai/gpt-6.1-sol"


def with_verdict(sense_id, **verdict):
    """The packaged judgements with the prompt verdict of a sense replaced, or removed when none is given."""
    data = JUDGEMENTS.model_dump()
    prompt = next(s for s in INVENTORY.senses if s.sense_id == sense_id).uk_to_de_prompts[0].value
    del data["senses"][sense_id]
    if verdict:
        data["senses"][sense_id] = {"prompt_text": prompt, "prompt": verdict, "construction": None, "frame": None, "not_accepted": {}, "sources": []}
    return type(JUDGEMENTS).model_validate(data)


def test_a_sense_owned_auxiliary_shows_a_model_written_prompt_only_with_the_accepting_verdict_of_the_judge():
    unjudged = build_entries(INVENTORY, FACTS, with_verdict("fahren#go-by-vehicle"))
    assert unjudged.excluded["aux"]["prompt_not_judged"] == ["aux.go.by.vehicle.v1:fahren"]
    refused = build_entries(INVENTORY, FACTS, with_verdict("fahren#go-by-vehicle", verdict="reject", reason="ambiguous"))
    assert refused.excluded["aux"]["prompt_rejected_by_judge"] == ["aux.go.by.vehicle.v1:fahren", "aux.move.to.v1:ziehen"]
    for build in (unjudged, refused):
        assert not [e for e in build.entries["aux"] if e.item.answer_key.target_units[0].form_id == "aux.go.by.vehicle.v1"]


def test_a_unit_whose_fact_depends_on_the_sense_is_excluded_from_every_task_by_name():
    data = JUDGEMENTS.model_dump()
    assert set(data["excluded_units"]) == {"de:NOUN:Bank|plural.v1", "de:VERB:einziehen|aux.v1"}
    assert all(row["reason"] and all(url.startswith("https://www.duden.de/") for url in row["sources"]) for row in data["excluded_units"].values())
    assert BUILD.excluded["plural"]["sense_dependent_fact"] == ["Bank"] and BUILD.excluded["aux"]["sense_dependent_fact"] == ["aux.v1:einziehen"]
    served = {u.unit_id for e in BUNDLE.entries for u in units_of(e)}
    assert served.isdisjoint(data["excluded_units"])
    # A task that holds such a unit as a slot is excluded under the same name, whatever the slot.
    data["excluded_units"]["de:NOUN:Bildschirm|gender.v1"] = {"reason": "test", "sources": ["https://www.duden.de/rechtschreibung/Bildschirm"]}
    build = build_entries(INVENTORY, FACTS, type(JUDGEMENTS).model_validate(data))
    assert build.excluded["article_noun"]["sense_dependent_fact"] == ["Bildschirm#screen"]
    assert build.excluded["gender"]["sense_dependent_fact"] == ["Bildschirm"]
    data["excluded_units"]["de:NOUN:Nowhere|plural.v1"] = {"reason": "test", "sources": ["https://www.duden.de/"]}
    with pytest.raises(ValueError, match="not in the inventory"):
        build_entries(INVENTORY, FACTS, type(JUDGEMENTS).model_validate(data))


def test_the_facts_belong_to_the_inventory_and_reject_a_mismatch():
    assert FACTS.inventory_sha256 == digest_of_inventory() == inventory_sha256(inventory_bytes())
    curation = load_frame_curation()
    validate_facts(INVENTORY, inventory_bytes(), FACTS, curation)
    with pytest.raises(ValueError, match="another inventory"):
        validate_facts(INVENTORY, inventory_bytes() + b" ", FACTS, curation)
    with pytest.raises(ValueError, match="without curated not-accepted"):
        validate_facts(INVENTORY, inventory_bytes(), FACTS, FrameCuration(
            not_accepted={k: v for k, v in curation.not_accepted.items() if k != "helfen#help"}, auxiliaries=curation.auxiliaries))
    with pytest.raises(ValueError, match="curated auxiliary for a verb whose entry lists one"):
        validate_facts(INVENTORY, inventory_bytes(), FACTS, FrameCuration(
            not_accepted=curation.not_accepted,
            auxiliaries={**curation.auxiliaries, "kommen#come": AuxCuration(value="sein", source="test", note="test")}))


def test_the_frames_are_read_from_constructions_and_every_foil_is_model_written_and_of_the_keys_class():
    senses = {s.sense_id: s for s in INVENTORY.senses}
    assert len(FRAME_SENSES) == 21
    for sense_id in FRAME_SENSES:
        frame = next(s.frame for s in FACTS.senses if s.sense_id == sense_id)
        assert parse_frame(senses[sense_id]) == (frame.preposition, frame.case)
        assert len(frame.not_accepted) >= 3 and all(f.provenance.kind == "ai" for f in frame.not_accepted)
        assert all(f.provenance.ai_family == "anthropic" and f.provenance.ai_model == "claude-sonnet-5-5" for f in frame.not_accepted)
        assert all(preposition_class(f.value) == preposition_class(frame.preposition) for f in frame.not_accepted)
    other = next(s for s in INVENTORY.senses if s.pos == "VERB" and s.sense_id not in FRAME_SENSES)
    assert parse_frame(other) is None
    assert parse_frame(other.model_copy(update={"construction": Fact(value="etwas ohne + Akk tun", provenance=DICTIONARY)})) == ("ohne", "Akk")
    assert parse_frame(other.model_copy(update={"construction": Fact(value="etwas zum + Dat tun", provenance=DICTIONARY)})) is None


def test_an_uncurated_auxiliary_of_a_verb_listing_both_stops_the_facts():
    sense = next(s for s in INVENTORY.senses if s.sense_id == "fahren#go-by-vehicle")
    with pytest.raises(ValueError, match="curate the auxiliary"):
        resolve_aux(sense, FrameCuration(not_accepted={}, auxiliaries={}), ["haben", "sein"], {}, {})


def test_form_rules_rebuild_the_wrong_forms_and_skip_every_form_the_dictionary_lists():
    assert built_form("plural", "plural_en", ["Frau"]) == "Frauen"
    assert built_form("part2", "part2_ge_en", ["bauen", "gebaut"]) == "gebauen"
    assert built_form("praet", "praet_ete", ["anmelden", "meldete an"]) == "meldete an"
    wrong = dict(form_foils("part2", ["bauen", "gebaut"], "gebaut", {"bauen", "baut"}, 3))
    assert "gebaut" not in wrong.values() and "baut" not in wrong.values() and len(wrong) == 3
    assert form_foils("part2", ["bauen", "gebaut"], "gebaut", {"gebauen"}, 9) and "gebauen" not in dict(form_foils(
        "part2", ["bauen", "gebaut"], "gebaut", {"gebauen"}, 9)).values()


def cert(**update):
    fields = dict(slot_id="gap", sub_id=None, choice_id="o1", surface="die", fact="gender", correct=False, rule_id="closed_domain_foil",
                  evidence={"expected": ["der"], "domain": ["der", "die", "das"]}, facts_sha256="0" * 64)
    return OptionCertificate(**{**fields, **update})


@pytest.mark.parametrize("update,message", [
    (dict(correct=True, rule_id="dictionary_key"), "correct option is the dictionary key"),
    (dict(surface="der"), "cannot be the key"),
    (dict(surface="den"), "closed domain"),
    (dict(evidence={"expected": ["der"], "domain": ["der", "die"]}), "closed domain"),
    (dict(rule_id="plural_en", fact="plural", surface="Termine", evidence={"expected": ["Termin"], "base": ["Termin"], "known_forms": ["Termin"]}),
     "not the form"),
    (dict(rule_id="plural_s", fact="plural", surface="Termins", evidence={"expected": ["Termine"], "base": ["Termin"], "known_forms": ["Termins", "Termine"]}),
     "a form the dictionary lists"),
    (dict(rule_id="preposition_foil", fact="preposition", surface="mit",
          evidence={"expected": ["für"], "class": ["Akk"], "not_accepted": ["mit"], "provenance": ["ai"]}), "wrong preposition of the key's class"),
    (dict(rule_id="preposition_foil", fact="preposition", surface="gegen",
          evidence={"expected": ["für"], "class": ["Akk"], "not_accepted": ["durch"], "provenance": ["ai"]}), "wrong preposition of the key's class"),
    (dict(rule_id="preposition_foil", fact="preposition", surface="gegen",
          evidence={"expected": ["für"], "class": ["Akk"], "not_accepted": ["gegen"], "provenance": ["wiktionary-de"]}), "wrong preposition of the key's class"),
    (dict(rule_id="meaning_foil", fact="lexeme", surface="Haus",
          evidence={"expected": ["Termin"], "pos": ["NOUN"], "target_pos": ["NOUN"], "target_translations": ["зустріч"],
                    "option_lemma": ["Haus"], "option_translations": ["зустріч"]}), "empty, shared"),
    (dict(rule_id="meaning_foil", fact="lexeme", surface="Haus",
          evidence={"expected": ["Termin"], "pos": ["VERB"], "target_pos": ["NOUN"], "target_translations": ["зустріч"],
                    "option_lemma": ["Haus"], "option_translations": ["будинок"]}), "empty, shared"),
    (dict(rule_id="invented"), "Unknown option rule"),
])
def test_an_option_certificate_that_does_not_recompute_is_refused(update, message):
    verify_option(cert())
    with pytest.raises(ValueError, match=message):
        verify_option(cert(**update))


def test_option_composition_wants_one_key_distinct_surfaces_and_the_domain_size():
    options = [cert(surface=s, choice_id=f"o{i}", correct=s == "der", rule_id="dictionary_key" if s == "der" else "closed_domain_foil")
               for i, s in enumerate(("der", "die", "das"))]
    assert composition_problems(options) == []
    assert any("exactly one correct" in p for p in composition_problems([options[1], options[2]]))
    assert any("needs 3 options" in p for p in composition_problems(options[:2]))
    assert any("duplicate" in p for p in composition_problems([options[0], options[1], options[1]]))
    assert composition_problems([]) == ["no options"]


def test_kinds_v3_adds_the_lexical_kinds_and_leaves_the_earlier_registries_alone():
    assert registry("kinds_v3") is KINDS_V3 and LATEST.registry_id == "kinds_v4" and CURRENT is KINDS_V2
    assert KINDS_V3.slot_kinds[:len(KINDS_V2.slot_kinds)] == KINDS_V2.slot_kinds
    assert tuple(k.kind for k in KINDS_V3.slot_kinds[len(KINDS_V2.slot_kinds):]) == LEXICAL_KINDS
    for name in LEXICAL_KINDS:
        kind = KINDS_V3.slot(name)
        assert (kind.constraint_kind, kind.key_validator, kind.certifier, kind.diagnosis, kind.credit, kind.wording) == (
            "lexical_fact", "lexical_fact", "lexical_option", "lexical", "unit_recall", "lexical")
        assert not kind.skill_state and kind.instruction_code == name and name not in {k.kind for k in KINDS_V2.slot_kinds}
        assert home(name) is KINDS_V3 and handlers(name).certify is not None
    assert home("translate_uk_de") is CURRENT and home("noun_gender") is CURRENT
    check_support(KINDS_V3)


def test_a_lexical_sub_choice_slot_typed_is_a_plain_slot_with_unit_credit_and_no_skill_projection():
    entry = next(e for e in of_shape("frame") if len(e.composite.task.slots[0].sub_choices) == 2)
    task = entry.composite.task
    typed = answer_atoms(entry, "right")
    assert credit_task("answer", task, [typed], modes={"gap": "type_form"}) == typed
    chosen = credit_task("answer", task, [{s.sub_id: "right" for s in task.slots[0].sub_choices}], modes={"gap": "multiple_choice"})
    assert [a.assessed_feature_names for a in chosen if a.skill] == [["preposition"], ["frame_case"]]
    assert {a.skill for a in chosen} == {None, "lex_frame"}
    reducer = reducer_for(tasks=[task])
    checkpoint = initial(reducer.predictor)
    for atoms, mode in ((typed, "type_form"), (chosen, "multiple_choice")):
        event = make_event(checkpoint, task, "answer_scored", "answer", atoms=atoms, modes={"gap": mode}).event
        assert {p.namespace for p in task_projections(event, task)} == {"lemma", "unit"}


def test_the_catalog_covers_every_unit_of_every_slot_of_every_entry():
    units = {u.unit_id for e in BUNDLE.entries for u in [*e.item.answer_key.target_units, *(s.unit for s in (e.composite.task.slots if e.composite else []))]}
    encoded = {u.unit.unit_id for u in catalog(BUNDLE, [])}
    assert encoded == units
    attached = {e.composite.task.slots[1].unit.unit_id for e in of_shape("article_noun")}
    assert attached and attached <= encoded


def test_the_export_adds_the_lexical_bank_only_on_request(tmp_path):
    plain = export_bundle(tmp_path / "plain.json", translation=True)
    lexical = export_bundle(tmp_path / "lexical.json", translation=True, lexical=True)
    assert lexical.entries[:len(plain.entries)] == plain.entries
    assert lexical.entries[len(plain.entries):] == BUNDLE.entries
    translation = BankBundle.model_validate_json(packaged("translation-bank"))
    work = BankBundle.model_validate_json(packaged("work-bank"))
    assert (tmp_path / "plain.json").read_text(encoding="utf-8") == BankBundle(entries=[*work.entries, *translation.entries]).model_dump_json(indent=2) + "\n"
    assert {u.unit.unit_id for u in catalog(lexical, [])} >= {u.unit.unit_id for u in catalog(plain, [])}
    with pytest.raises(ValueError, match="overwrite"):
        export_bundle(tmp_path / "lexical.json", lexical=True)


def test_a_verb_with_a_dictionary_prompt_becomes_a_verb_and_frame_task_with_the_sich_control():
    inventory = with_dictionary_prompts(FRAME_SENSES)
    build = build_entries(inventory, FACTS)
    entries = build.entries["verb_frame"]
    assert entries and set(build.excluded["verb_frame"]) <= {"no_frame", "no_dictionary_translation", "too_few_meaning_foils"}
    for entry in entries:
        anchor, attached = entry.composite.task.slots
        assert [s.sub_id for s in anchor.sub_choices] == ["lexeme", "reflexive"] and attached.kind == "lex_frame"
        assert attached.depends_on == anchor.slot_id and entry.composite.attached_material.options == []
        assert entry.composite.task.sentence_with_marker.endswith("{meaning} {frame}")
    BankBundle(entries=entries)
    assert not [e for e in entries if e.item.judge_model_identity is not None]


def judged(sense_id, **changes):
    """The packaged judgements with one row changed."""
    data = JUDGEMENTS.model_dump()
    data["senses"][sense_id].update(changes)
    return type(JUDGEMENTS).model_validate(data)


def rejection(reason="no cue"):
    return {"verdict": "reject", "reason": reason}


def test_a_model_written_prompt_anchors_a_task_only_with_a_judge_of_another_family_and_stays_marked_ai():
    assert JUDGEMENTS.judge.family == "openai"
    anchored = [e for shape in ("article_noun", "verb_frame") for e in of_shape(shape)]
    judged_items = [e for e in anchored if e.item.judge_model_identity is not None]
    assert judged_items and all(e.item.judge_model_identity == "openai/gpt-6.1-sol" for e in judged_items)
    senses = {s.sense_id: s for s in INVENTORY.senses}
    for entry in judged_items:
        sense = senses[entry.material.translation.sense_id]
        assert sense.uk_to_de_prompts[0].provenance.kind == "ai"
        assert sense.uk_to_de_prompts[0].value == entry.material.translation.prompt
    assert {e.item.judge_model_identity for e in anchored if e.item not in [j.item for j in judged_items]} == {None}
    text = report(BUNDLE, BUILD)
    assert f"prompts: dictionary {len(of_shape('article_noun')) - sum(e in judged_items for e in of_shape('article_noun'))}, " in text
    assert BUILD.excluded["article_noun"]["prompt_rejected_by_judge"] == ["Arbeitsamt#employment-office", "Bewerbungsgespräch#job-interview", "Fahrt#trip"]
    assert BUILD.excluded["verb_frame"]["prompt_rejected_by_judge"] == ["hören#obey", "rechnen#expect", "steigen#alight"]
    assert not [e for e in BUNDLE.entries if e.composite and e.material.translation and e.material.translation.sense_id in BUILD.anchor_exclusions]


def test_a_verdict_covers_only_the_fact_it_judged_and_the_judge_may_not_be_an_author():
    with pytest.raises(ValueError, match="another prompt"):
        build_entries(INVENTORY, FACTS, judged("Angebot#offer", prompt_text="інша пропозиція"))
    with pytest.raises(ValueError, match="another construction or other prepositions"):
        build_entries(INVENTORY, FACTS, judged("helfen#help", construction="helfen bei + Akk"))
    own = JUDGEMENTS.model_dump()
    own["judge"]["family"] = "anthropic"
    with pytest.raises(ValueError, match="own family"):
        build_entries(INVENTORY, FACTS, type(JUDGEMENTS).model_validate(own))
    with pytest.raises(ValueError, match="names its reason"):
        judged("Angebot#offer", prompt={"verdict": "reject", "reason": ""})


def test_the_construction_and_the_frame_read_from_it_are_checked_for_their_author_like_the_prompt():
    sense_id = "suchen#search"
    ai = {"kind": "ai", "ai_family": "openai", "ai_model": "other-model"}

    def changed(construction=None, frame=None):
        inventory, facts = INVENTORY.model_dump(), FACTS.model_dump()
        for sense in inventory["senses"]:
            if sense["sense_id"] == sense_id and construction:
                sense["construction"]["provenance"] = construction
        for sense in facts["senses"]:
            if sense["sense_id"] == sense_id and frame:
                sense["frame"]["provenance"] = frame
        return Inventory.model_validate(inventory), type(FACTS).model_validate(facts)

    JUDGEMENTS.check(INVENTORY, FACTS)
    with pytest.raises(ValueError, match="construction was written by the judge's own family"):
        JUDGEMENTS.check(*changed(ai, ai))
    with pytest.raises(ValueError, match="differ in provenance"):
        JUDGEMENTS.check(*changed(frame=ai))
    other = {**ai, "ai_family": "anthropic"}
    JUDGEMENTS.check(*changed(other, other))


def frame_unit(sense_id):
    lemma, gloss = sense_id.split("#")
    return f"de:VERB:{lemma}|frame.{gloss.replace('-', '.')}.v1"


def frame_task(build, sense_id):
    """The one-slot frame task of a sense, or None."""
    return next((e for e in build.entries["frame"] if e.item.answer_key.target_units[0].unit_id == frame_unit(sense_id)), None)


def offered(entry):
    return {o.surface for o in entry.composite.certificate.options if o.sub_id == "preposition"}


def test_a_rejected_preposition_is_never_offered_and_a_frame_left_with_too_few_is_excluded():
    sense_id = next(i for i in sorted(FRAME_SENSES) if frame_task(BUILD, i) is not None)
    rows = JUDGEMENTS.model_dump()["senses"][sense_id]["not_accepted"]
    wrong = sorted(rows)
    before = frame_task(BUILD, sense_id)
    assert offered(before) - {before.item.answer_key.canonical_answer} <= set(wrong)
    one = build_entries(INVENTORY, FACTS, judged(sense_id, not_accepted={**rows, wrong[0]: rejection()}))
    after = frame_task(one, sense_id)
    assert wrong[0] not in offered(after) and len(offered(after)) == 4
    assert {o.surface for o in option_groups(after.composite)[("gap", "preposition")]} == offered(after)
    two = build_entries(INVENTORY, FACTS, judged(sense_id, not_accepted={**rows, wrong[0]: rejection(), wrong[1]: rejection()}))
    assert frame_task(two, sense_id) is None and sense_id in two.excluded["frame"]["too_few_distractors"]
    attached = [e.composite.task.slots[1].unit.unit_id for e in two.entries["verb_frame"]]
    assert not [u for u in attached if u == frame_unit(sense_id)]


def test_a_rejected_frame_is_not_served():
    sense_id = next(i for i in sorted(FRAME_SENSES) if frame_task(BUILD, i) is not None)
    build = build_entries(INVENTORY, FACTS, judged(sense_id, frame=rejection()))
    assert frame_task(build, sense_id) is None and sense_id in build.excluded["frame"]["frame_rejected_by_judge"]


def test_a_prompt_that_two_anchors_would_share_anchors_neither():
    first, second = [i for i in sorted(JUDGEMENTS.senses) if i in {s.sense_id for s in INVENTORY.senses if s.pos == "NOUN"}][:2]
    text = JUDGEMENTS.senses[first].prompt_text
    inventory = Inventory.model_validate({**INVENTORY.model_dump(), "senses": [
        {**s.model_dump(), "uk_to_de_prompts": [{**p.model_dump(), "value": text} for p in s.uk_to_de_prompts]} if s.sense_id == second else s.model_dump()
        for s in INVENTORY.senses]})
    build = build_entries(inventory, FACTS, judged(second, prompt_text=text))
    assert build.anchor_exclusions[first] == build.anchor_exclusions[second] == "duplicate_prompt"
    assert {first, second} <= set(build.excluded["article_noun"]["duplicate_prompt"]) | set(build.excluded["article_noun"]["no_gender_task"])


def test_a_changed_composite_cannot_be_imported():
    entry = of_shape("article_noun")[0]
    data = entry.model_dump(mode="json")
    data["composite"]["task"]["sentence_with_marker"] = data["composite"]["task"]["sentence_with_marker"] + " ."
    with pytest.raises(ValidationError, match="changed after it was certified"):
        BankEntry.model_validate(data)
    data = entry.model_dump(mode="json")
    data["composite"]["certificate"]["checks"] = ["structure"]
    with pytest.raises(ValidationError, match="other checks"):
        BankEntry.model_validate(data)
    data = entry.model_dump(mode="json")
    data["composite"]["attached_material"] = None
    with pytest.raises(ValidationError, match="Attached material"):
        BankEntry.model_validate(data)
