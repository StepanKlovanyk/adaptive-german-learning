"""The translation bank: built deterministically from the committed inventory, dictionary-sourced tasks only."""
from importlib.resources import files

import pytest

from delearn.api.models import BankBundle
from delearn.lexicon.models import Fact, Inventory, Provenance
from delearn.translation.build import (
    DIRECTIONS, build_bundle, german_display, load_curation, load_inventory, plan, report, validate_bundle,
)
from delearn.translation.check import normalize_uk
from delearn.translation.models import SenseCuration, TranslationCuration

INVENTORY = load_inventory()
CURATION = load_curation()
BUNDLE, SERVED, EXCLUDED = build_bundle(INVENTORY, CURATION)
SENSES = {s.sense_id: s for s in INVENTORY.senses}
AI = Provenance(kind="ai", ai_family="test", ai_model="test")
DICTIONARY = Provenance(kind="wiktionary-de", source="test")


def entries(direction):
    return [e for e in BUNDLE.entries if e.material.translation.direction == direction]


def variant(sense_id, **update):
    return Inventory.model_validate({**INVENTORY.model_dump(), "senses": [
        {**s.model_dump(), **update} if s.sense_id == sense_id else s.model_dump() for s in INVENTORY.senses]})


def test_two_builds_and_the_packaged_bank_are_the_same_bytes():
    again, _, _ = build_bundle(INVENTORY, CURATION)
    packaged = files("delearn").joinpath("data/translation-bank.json").read_text(encoding="utf-8")
    assert again.model_dump_json(indent=2) == BUNDLE.model_dump_json(indent=2)
    assert packaged == BUNDLE.model_dump_json(indent=2) + "\n"
    assert [e.item.item_id for e in BUNDLE.entries] == sorted(e.item.item_id for e in BUNDLE.entries)
    validate_bundle(BankBundle.model_validate_json(packaged))


def test_the_report_counts_served_senses_per_direction_and_exclusions_per_reason():
    text = report(BUNDLE, SERVED, EXCLUDED)
    for direction in DIRECTIONS:
        assert len(entries(direction)) == len(SERVED[direction])
        excluded = sum(len(senses) for senses in EXCLUDED[direction].values())
        assert len(SERVED[direction]) + excluded == len(INVENTORY.senses)
        assert f"{direction}: served {len(SERVED[direction])} senses" in text and f"excluded {excluded}" in text
    assert f"tasks in the bank: {len(BUNDLE.entries)}" in text
    assert EXCLUDED["uk_de"]["grammar_function"] == EXCLUDED["de_uk"]["grammar_function"] == ["werden#passive-auxiliary"]
    assert "grammar_function: 1" in text and "no_dictionary_prompt" in text and "no_dictionary_answer" in text


def test_uk_de_needs_a_dictionary_prompt_and_de_uk_a_dictionary_answer():
    for e in entries("uk_de"):
        sense = SENSES[e.material.translation.sense_id]
        assert e.material.translation.prompt in [f.value for f in sense.uk_to_de_prompts if f.provenance.kind != "ai"]
    for e in entries("de_uk"):
        sense = SENSES[e.material.translation.sense_id]
        dictionary = [f.value for f in sense.de_to_uk_answers if f.provenance.kind != "ai"]
        assert dictionary and set(e.item.answer_key.accepted_answers) == set(dictionary)
        assert not set(e.material.translation.ai_answers) & set(dictionary)
        ai = {f.value for f in sense.de_to_uk_answers if f.provenance.kind == "ai"}
        assert set(e.material.translation.ai_answers) <= ai
    served = {e.material.translation.sense_id for e in entries("uk_de")}
    for sense_id in set(SENSES) - served - {"werden#passive-auxiliary"}:
        assert all(f.provenance.kind == "ai" for f in SENSES[sense_id].uk_to_de_prompts)
    assert set(EXCLUDED["uk_de"]) == {"grammar_function", "no_dictionary_prompt"}


def test_a_grammar_function_sense_is_excluded_through_the_curation_marker_not_a_heuristic():
    assert CURATION.senses["werden#passive-auxiliary"] == SenseCuration(exclude="grammar_function")
    assert EXCLUDED["uk_de"]["grammar_function"] == EXCLUDED["de_uk"]["grammar_function"] == ["werden#passive-auxiliary"]
    assert all(e.material.translation.sense_id != "werden#passive-auxiliary" for e in BUNDLE.entries)
    # The marker alone removes a sense that has dictionary data in both directions.
    sense_id = entries("uk_de")[0].material.translation.sense_id
    assert sense_id in SERVED["de_uk"]
    marked = TranslationCuration(senses={**CURATION.senses, sense_id: SenseCuration(exclude="grammar_function")})
    served, excluded = plan(INVENTORY, marked)
    for direction in DIRECTIONS:
        assert sense_id not in served[direction] and sense_id in excluded[direction]["grammar_function"]


def test_constructions_with_extra_words_get_a_curated_or_derived_display_form():
    displays = {e.material.translation.sense_id: e.material.translation.prompt for e in entries("de_uk")}
    assert displays["geben#there-is"] == "es gibt"
    assert displays["abheben#withdraw-money"] == "Geld abheben"
    assert displays["bestehen#pass-exam"] == "eine Prüfung bestehen"
    # Derived by rule: a governed preposition and case are dropped, a reflexive pronoun stays.
    assert german_display(SENSES["warten#wait"], CURATION.senses) == "warten"
    assert german_display(SENSES["vorbereiten#prepare-oneself"], CURATION.senses) == "sich vorbereiten"
    assert german_display(SENSES["bewerben#apply-for-job"], CURATION.senses) == "sich bewerben"
    for e in entries("de_uk"):
        sense = SENSES[e.material.translation.sense_id]
        assert set(e.material.translation.prompt.split()) <= set(sense.construction.value.split())


def test_a_model_written_construction_without_a_display_form_stops_the_build():
    sense = SENSES["geben#there-is"]
    with pytest.raises(ValueError, match="has extra words"):
        german_display(sense, {})
    with pytest.raises(ValueError, match="without expansion"):
        german_display(sense, {sense.sense_id: SenseCuration(display="es gibt keine Wahl", attested="quote")})
    assert german_display(sense, {sense.sense_id: SenseCuration(display="es gibt", attested="quote")}) == "es gibt"
    with pytest.raises(ValueError, match="dictionary attestation"):
        SenseCuration(display="es gibt")
    with pytest.raises(ValueError, match="not in the inventory"):
        plan(INVENTORY, TranslationCuration(senses={"nothing#here": SenseCuration(exclude="grammar_function")}))


def test_prompts_are_unique_within_a_direction():
    for direction in DIRECTIONS:
        prompts = [normalize_uk(e.material.translation.prompt) if direction == "uk_de" else e.material.translation.prompt.casefold()
                   for e in entries(direction)]
        assert len(prompts) == len(set(prompts))
    assert not EXCLUDED["uk_de"].get("duplicate_prompt") and not EXCLUDED["de_uk"].get("duplicate_prompt")


def test_colliding_prompts_are_detected_reported_and_excluded():
    first, second = (e.material.translation.sense_id for e in entries("uk_de")[:2])
    prompt = SENSES[first].uk_to_de_prompts[0]
    # The same prompt in other letter case and with final punctuation is still the same prompt.
    clash = Fact(value=prompt.value.upper() + ".", provenance=DICTIONARY)
    inventory = variant(second, uk_to_de_prompts=[clash.model_dump()])
    served, excluded = plan(inventory, CURATION)
    assert sorted(excluded["uk_de"]["duplicate_prompt"]) == sorted([first, second])
    assert first not in served["uk_de"] and second not in served["uk_de"]
    assert first in served["de_uk"] and second in served["de_uk"]
    bundle, _, again = build_bundle(inventory, CURATION)
    assert again["uk_de"]["duplicate_prompt"] == excluded["uk_de"]["duplicate_prompt"]
    assert len(bundle.entries) == len(BUNDLE.entries) - 2


def test_a_prompt_written_by_a_model_is_never_served():
    sense_id = entries("uk_de")[0].material.translation.sense_id
    inventory = variant(sense_id, uk_to_de_prompts=[Fact(value="щось", provenance=AI).model_dump()])
    served, excluded = plan(inventory, CURATION)
    assert sense_id not in served["uk_de"] and sense_id in excluded["uk_de"]["no_dictionary_prompt"]
    answers = [Fact(value="щось", provenance=AI).model_dump()]
    served, excluded = plan(variant(sense_id, de_to_uk_answers=answers), CURATION)
    assert sense_id not in served["de_uk"] and sense_id in excluded["de_uk"]["no_dictionary_answer"]


def test_every_task_is_a_one_slot_typing_task_on_its_own_meaning_unit():
    unit_ids = [e.item.answer_key.target_units[0].unit_id for e in BUNDLE.entries]
    assert len(unit_ids) == len(set(unit_ids))
    grammar_lemmas = set()
    for name in ("work-bank", "dtz-bank"):
        bank = BankBundle.model_validate_json(files("delearn").joinpath(f"data/{name}.json").read_text(encoding="utf-8"))
        grammar_lemmas |= {e.item.answer_key.target_units[0].lemma_id for e in bank.entries}
    for e in BUNDLE.entries:
        key, unit = e.item.answer_key, e.item.answer_key.target_units[0]
        assert e.exercise.format == "type_form" and not e.exercise.choices and e.exercise.target_lemma is None
        assert "|meaning." + ("ukde" if e.material.translation.direction == "uk_de" else "deuk") + "." in unit.unit_id
        assert unit.unit_id == unit.lemma_id + "|" + unit.form_id and key.distractors == []
        assert [c.assessed_feature_names for c in key.tested_constraints] == [["licensed_form"]]
        assert e.exercise.sentence_with_marker == e.material.translation.prompt + " — {gap}"
    shared = {e.item.answer_key.target_units[0].lemma_id for e in BUNDLE.entries} & grammar_lemmas
    assert shared, "meaning units must share lemma history with the grammar units of the same lemma"
