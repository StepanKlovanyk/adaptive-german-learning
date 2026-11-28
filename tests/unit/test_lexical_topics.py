"""The topics of lexical and translation tasks come from the reviewed lemma table, not from the grammar sentences a lemma occurs in."""
import json
from importlib.resources import files

import pytest

from delearn.api.models import BankBundle, SessionInput
from delearn.api.service import Application
from delearn.lexical.build import EXTRA_NOUNS_PATH, build_bundle as lexical_bundle
from delearn.lexical.gates import lexical_gates
from delearn.lexicon.facts import load_facts
from delearn.lexicon.topics import FIELDS, LexicalTopics, load_topics
from delearn.translation.build import build_bundle as translation_bundle, load_curation, load_inventory

TABLE, INVENTORY, CURATION, FACTS = load_topics(), load_inventory(), load_curation(), load_facts()
BANKS = ("translation-bank", "lexical-bank", "lexical-extra-bank")


def packaged(name):
    return BankBundle.model_validate_json(files("delearn").joinpath(f"data/{name}.json").read_text(encoding="utf-8"))


def with_topics(lemma, topics):
    rows = [{**row.model_dump(), "topics": topics} if row.lemma == lemma else row.model_dump() for row in TABLE.lemmas]
    return LexicalTopics.model_validate({**TABLE.model_dump(), "lemmas": rows})


def without(lemma):
    return LexicalTopics.model_validate({**TABLE.model_dump(), "lemmas": [r.model_dump() for r in TABLE.lemmas if r.lemma != lemma]})


def lemma_of(entry):
    unit = entry.item.answer_key.target_units[0]
    return unit.form.pos, unit.lemma


def test_the_table_has_exactly_one_row_for_each_lemma_of_the_inventory_and_the_extra_nouns():
    extra = {("NOUN", row["lemma"]) for row in json.loads(EXTRA_NOUNS_PATH.read_text(encoding="utf-8"))["nouns"]}
    assert {(r.pos, r.lemma) for r in TABLE.lemmas} == {(r.pos, r.lemma) for r in INVENTORY.lemmas} | extra


def test_every_row_has_fields_or_general_and_the_table_uses_all_twelve_fields():
    assert len(FIELDS) == 12
    assert {t for r in TABLE.lemmas for t in r.topics} == {*FIELDS, "general"}
    assert all(r.topics == ["general"] or "general" not in r.topics for r in TABLE.lemmas)


def test_a_row_is_general_alone_or_names_only_the_twelve_fields():
    for topics in (["general", "shopping"], [], ["travel"]):
        with pytest.raises(ValueError, match="one or more of the twelve fields, or exactly 'general'"):
            with_topics("Angebot", topics)


def test_the_translation_builder_takes_the_topics_of_the_lemma_row():
    pos, lemma = lemma_of(packaged("translation-bank").entries[0])
    bundle, *_ = translation_bundle(INVENTORY, CURATION, with_topics(lemma, ["finance", "work"]))
    mine = [e for e in bundle.entries if lemma_of(e) == (pos, lemma)]
    assert mine and all(e.item.topics == e.exercise.topics == ["finance", "work"] for e in mine)
    others = [e for e in bundle.entries if lemma_of(e) != (pos, lemma)]
    assert all(e.item.topics == TABLE.of(*lemma_of(e)) for e in others)


def test_the_lexical_builder_takes_the_topics_of_the_lemma_row_for_every_shape_and_for_two_slot_tasks():
    changed = with_topics("suchen", ["finance"])
    bundle, _ = lexical_bundle(INVENTORY, FACTS, table=changed)
    mine = [e for e in bundle.entries if lemma_of(e) == ("VERB", "suchen")]
    assert {e.item.target_skill for e in mine} >= {"lex_aux", "translate_uk_de"}
    assert any(e.composite is not None for e in mine)
    assert all(e.item.topics == e.exercise.topics == ["finance"] for e in mine)


def test_a_lemma_without_a_row_stops_both_builders():
    lemma = lemma_of(packaged("translation-bank").entries[0])[1]
    with pytest.raises(ValueError, match=f"{lemma}: no row in lexical-topics.json"):
        translation_bundle(INVENTORY, CURATION, without(lemma))
    with pytest.raises(ValueError, match="suchen: no row in lexical-topics.json"):
        lexical_bundle(INVENTORY, FACTS, table=without("suchen"))


def test_the_extra_nouns_must_agree_with_the_table():
    with pytest.raises(ValueError, match="differ from the row of lexical-topics.json"):
        lexical_bundle(INVENTORY, FACTS, profile="extra", table=with_topics("Arbeit", ["finance"]))


@pytest.mark.parametrize("name", BANKS)
def test_every_packaged_entry_carries_exactly_the_topics_of_its_lemma(name):
    for entry in packaged(name).entries:
        assert entry.item.topics == entry.exercise.topics == TABLE.of(*lemma_of(entry)), entry.item.item_id


def test_all_units_a_gate_or_a_two_slot_task_joins_share_their_topics_so_a_topic_session_never_strands_one():
    topics = {}
    for name in BANKS:
        for entry in packaged(name).entries:
            for unit in entry.item.answer_key.target_units:
                topics.setdefault(unit.unit_id, set()).add(tuple(entry.item.topics))
            for slot in entry.composite.task.slots if entry.composite else ():
                topics.setdefault(slot.unit.unit_id, set()).add(tuple(entry.item.topics))
    assert all(len(found) == 1 for found in topics.values())
    gates = lexical_gates(topics)
    assert gates
    for gated, groups in gates.items():
        for prerequisite in set().union(*groups):
            assert topics[prerequisite] == topics[gated], (gated, prerequisite)


def scoped(topics):
    entries = [(e.item, e.exercise, e.material) for name in BANKS for e in packaged(name).entries]
    return Application.scoped_entries(entries, SessionInput(topics=topics))


def test_a_topic_session_serves_no_general_entry_and_only_chosen_topics():
    general = {(r.pos, r.lemma) for r in TABLE.lemmas if r.topics == ["general"]}
    assert len(general) == 34
    chosen = scoped(["finance", "work"])
    assert chosen
    for item, exercise, _ in chosen:
        assert set(item.topics) & {"finance", "work"} and "general" not in item.topics
        assert (item.answer_key.target_units[0].form.pos, item.answer_key.target_units[0].lemma) not in general


def test_general_entries_are_served_without_a_topic_filter_or_when_general_is_chosen():
    everything, only_general = scoped([]), scoped(["general"])
    assert any("general" in item.topics for item, *_ in everything)
    assert only_general and all(item.topics == ["general"] for item, *_ in only_general)


@pytest.mark.parametrize(("topics", "chosen", "shown"), [
    (["education", "job_search"], ["job_search"], "job_search"),
    (["education", "job_search"], ["job_search", "education"], "job_search"),
    (["education", "job_search"], ["work"], "education"),
    (["education", "job_search"], [], "education"),
    ([], ["work"], None),
])
def test_the_badge_shows_the_chosen_topic_the_task_carries_else_its_first(topics, chosen, shown):
    class Exercise:
        pass
    exercise = Exercise()
    exercise.topics = topics
    assert Application.shown_topic(exercise, chosen) == shown
