"""The leak rules of the stacked lexical tasks: every rule has one example that is refused, and the bank has none."""
import pytest

from delearn.domain.contracts import Choice
from delearn.domain.task import SubChoice, task_from_bank
from delearn.lexical.build import build_bundle, build_entries, refused
from delearn.api.models import BankEntry
from delearn.api.wording import shown_instruction
from delearn.lexical.leak import (
    CHECKS, LeakRefused, certify_composite, final_instructions, leak_findings, option_groups, shown_findings, task_digest, verify_composite,
)
from delearn.lexical.models import VERB_MEANING_INSTRUCTION
from delearn.lexicon.models import Inventory, Provenance
from delearn.lexicon.facts import load_facts
from delearn.translation.build import load_inventory

INVENTORY, FACTS = load_inventory(), load_facts()
BUNDLE, BUILD = build_bundle(INVENTORY, FACTS)
FRAME_SENSES = {s.sense_id for s in FACTS.senses if s.frame is not None}
DICTIONARY = Provenance(kind="wiktionary-de", source="test")
VERB_ENTRIES = build_entries(Inventory.model_validate({**INVENTORY.model_dump(), "senses": [
    {**s.model_dump(), "uk_to_de_prompts": [{**p, "provenance": DICTIONARY.model_dump()} for p in s.model_dump()["uk_to_de_prompts"]]}
    if s.sense_id in FRAME_SENSES else s.model_dump() for s in INVENTORY.senses]}), FACTS).entries["verb_frame"]
NOUN = BUILD.entries["article_noun"][0]
VERB = VERB_ENTRIES[0]
TWO_WAY = next(e for e in BUILD.entries["frame"] if len(e.composite.task.slots[0].sub_choices) == 2)
FIXED = next(e for e in BUILD.entries["frame"] if len(e.composite.task.slots[0].sub_choices) == 1)


def run(entry, task=None, groups=None, shown=None, instructions=None):
    composite = entry.composite
    cases = {}
    if composite.task.slots[0].kind == "lex_frame":
        cases[composite.task.slots[0].slot_id] = entry.material.lexical.case
    if composite.attached_material is not None and composite.attached_material.case is not None:
        cases[composite.task.slots[1].slot_id] = composite.attached_material.case
    found = leak_findings(task or composite.task, option_groups(composite) if groups is None else groups,
                          composite.typing_shown if shown is None else shown, cases,
                          final_instructions(task or composite.task) if instructions is None else instructions)
    return sorted({code for code, _ in found}), found


def change_slot(task, index, **update):
    slots = list(task.slots)
    slots[index] = slots[index].model_copy(update=update)
    return task.model_copy(update={"slots": slots})


def groups_of(entry):
    return {key: list(options) for key, options in option_groups(entry.composite).items()}


def assert_refused(entry, code, detail="", **mutation):
    codes, found = run(entry, **mutation)
    assert code in codes, found
    assert detail.casefold() in " ".join(text for _, text in found).casefold(), found


def test_the_bank_has_no_finding_and_its_checks_are_the_ones_named():
    assert CHECKS == ("gender_not_settled_by_suffix", "key_not_visible", "option_composition", "options_not_giveaway", "structure")
    for entry in [*BUNDLE.entries, *VERB_ENTRIES]:
        if entry.composite is not None:
            assert run(entry)[1] == [], entry.item.item_id
            assert entry.composite.certificate.checks == list(CHECKS)
        else:
            assert refused(entry) == [], entry.item.item_id
    assert VERB_ENTRIES


@pytest.mark.parametrize("entry,index,text", [(NOUN, 0, " {} "), (NOUN, 1, " {} "), (VERB, 1, " {} ")])
def test_a_key_shown_in_the_sentence_is_refused(entry, index, text):
    task = entry.composite.task
    shown = task.slots[index].key.canonical_answer
    assert_refused(entry, "key_visible", shown, task=task.model_copy(update={"sentence_with_marker": task.sentence_with_marker + text.format(shown)}))


def test_a_frame_key_shown_next_to_the_typing_input_is_refused():
    assert_refused(FIXED, "key_visible", "typing text", shown=" + " + FIXED.item.answer_key.canonical_answer)


def test_a_key_shown_among_the_options_of_the_other_slot_is_refused():
    task = NOUN.composite.task
    lemma = task.slots[0].unit.lemma
    choices = [*task.slots[1].choices[:2], Choice(choice_id="x", text=lemma)]
    assert_refused(NOUN, "key_visible", "options of", task=change_slot(task, 1, choices=choices))


def test_a_plural_equal_to_the_singular_shown_in_the_prompt_is_refused():
    entry = next(e for e in BUILD.entries["plural"])
    item, exercise = entry.item, entry.exercise
    key = item.answer_key.canonical_answer
    task = task_from_bank(item, exercise).model_copy(update={"sentence_with_marker": f"{key} {{gap}}"})
    found = leak_findings(task, {("gap", None): list(entry.material.lexical.options)}, "", {})
    assert [code for code, _ in found] == ["key_visible"]


def test_a_noun_that_settles_its_gender_by_ending_is_refused():
    task = NOUN.composite.task
    unit = task.slots[1].unit.model_copy(update={"lemma": "Zeitung"})
    assert_refused(NOUN, "gender_not_settled_by_suffix", "Zeitung", task=change_slot(task, 1, unit=unit))
    assert BUILD.excluded["gender"]["gender_not_settled_by_suffix"]


@pytest.mark.parametrize("name,mutate", [
    ("sich control missing on a verb meaning slot", lambda t, g: (change_slot(t, 0, sub_choices=t.slots[0].sub_choices[:1]), g)),
    ("sich control on a noun slot", lambda t, g: (change_slot(NOUN.composite.task, 0, sub_choices=[
        *NOUN.composite.task.slots[0].sub_choices, SubChoice(sub_id="reflexive", options=2, skill="translate_uk_de", feature="reflexive")]), g)),
])
def test_the_sich_control_is_on_every_verb_meaning_slot_and_on_no_noun_slot(name, mutate):
    if "noun" in name:
        task, groups = mutate(NOUN.composite.task, groups_of(NOUN))
        assert_refused(NOUN, "options_not_giveaway", "controls", task=task, groups=groups)
    else:
        task, groups = mutate(VERB.composite.task, groups_of(VERB))
        assert_refused(VERB, "options_not_giveaway", "controls", task=task, groups=groups)


@pytest.mark.parametrize("update,detail", [
    (lambda o: {"surface": o.surface.lower()}, "capitalization"),
    (lambda o: {"surface": "der " + o.surface}, "article"),
    (lambda o: {"surface": o.surface + " Haus"}, "bare lemma"),
    (lambda o: {"evidence": {**o.evidence, "pos": ["VERB"], "target_pos": ["NOUN"]}}, "another part of speech"),
])
def test_the_meaning_options_must_look_alike(update, detail):
    groups = groups_of(NOUN)
    options = groups[("meaning", "lexeme")]
    wrong = next(i for i, o in enumerate(options) if not o.correct)
    options[wrong] = options[wrong].model_copy(update=update(options[wrong]))
    assert_refused(NOUN, "options_not_giveaway", detail, groups=groups)


def test_the_case_control_exists_exactly_for_a_two_way_preposition():
    task = TWO_WAY.composite.task
    assert_refused(TWO_WAY, "options_not_giveaway", "case control must be present exactly for a two-way",
                   task=change_slot(task, 0, sub_choices=task.slots[0].sub_choices[:1]))
    fixed = FIXED.composite.task
    both = TWO_WAY.composite.task.slots[0].sub_choices
    assert_refused(FIXED, "options_not_giveaway", "case control must be present exactly for a two-way",
                   task=change_slot(fixed, 0, sub_choices=[*fixed.slots[0].sub_choices, both[1]]))


def test_the_prepositions_of_a_slot_are_all_two_way_or_all_fixed_case():
    for entry, foreign in ((TWO_WAY, "für"), (FIXED, "an")):
        groups = groups_of(entry)
        options = groups[("gap", "preposition")]
        wrong = next(i for i, o in enumerate(options) if not o.correct)
        options[wrong] = options[wrong].model_copy(update={"surface": foreign})
        assert_refused(entry, "options_not_giveaway", "mix two-way and fixed-case", groups=groups)


def test_a_fixed_case_foil_of_the_other_case_is_refused_by_its_certificate():
    groups = groups_of(FIXED)
    options = groups[("gap", "preposition")]
    wrong = next(i for i, o in enumerate(options) if not o.correct)
    case = FIXED.material.lexical.case
    other = "mit" if case == "Akk" else "für"
    options[wrong] = options[wrong].model_copy(update={"surface": other})
    assert_refused(FIXED, "option_composition", "wrong preposition of the key's class", groups=groups)


def test_the_gender_options_are_the_three_articles():
    task = NOUN.composite.task
    choices = [Choice(choice_id=c.choice_id, text=t) for c, t in zip(task.slots[1].choices, ("der", "die", "den"))]
    assert_refused(NOUN, "options_not_giveaway", "three articles", task=change_slot(task, 1, choices=choices))


def test_the_slots_are_one_anchor_and_at_most_one_dependent_with_distinct_units():
    task = NOUN.composite.task
    extra = task.slots[1].model_copy(update={"slot_id": "third", "unit": task.slots[0].unit})
    assert_refused(NOUN, "structure", "more than two slots", task=task.model_copy(update={"slots": [*task.slots, extra]}))
    assert_refused(NOUN, "structure", "anchor depends", task=change_slot(task, 0, depends_on="article"))
    assert_refused(NOUN, "structure", "does not depend on the anchor", task=change_slot(task, 1, depends_on=None))
    assert_refused(NOUN, "structure", "same unit twice", task=change_slot(task, 1, unit=task.slots[0].unit))


def test_every_public_option_has_its_certificate_and_every_certificate_group_follows_the_composition_rule():
    task = VERB.composite.task
    groups = groups_of(VERB)
    sub = task.slots[0].sub_choices[0]
    changed = [Choice(choice_id=c.choice_id, text=c.text + "x") if i == 0 else c for i, c in enumerate(sub.choices)]
    subs = [sub.model_copy(update={"choices": changed}), *task.slots[0].sub_choices[1:]]
    assert_refused(VERB, "option_composition", "public options differ", task=change_slot(task, 0, sub_choices=subs))
    assert_refused(VERB, "option_composition", "without a control", groups={**groups, ("meaning", "bogus"): groups[("meaning", "lexeme")]})
    assert_refused(VERB, "option_composition", "no certified options", groups={k: v for k, v in groups.items() if k != ("meaning", "lexeme")})
    options = groups[("meaning", "lexeme")]
    wrong_first = next(o for o in options if not o.correct)
    assert_refused(VERB, "option_composition", "exactly one correct", groups={**groups, ("meaning", "lexeme"): [
        wrong_first.model_copy(update={"correct": True, "rule_id": "dictionary_key"}), *options[:3]]})
    assert_refused(VERB, "option_composition", "needs 4 options", groups={**groups, ("meaning", "lexeme"): options[:3]})
    swapped = [o.model_copy(update={"correct": not o.correct}) for o in options]
    assert_refused(VERB, "option_composition", "the right option is", groups={**groups, ("meaning", "lexeme"): swapped})


def test_a_refused_task_raises_with_every_code_and_none_is_certified():
    task = NOUN.composite.task
    with pytest.raises(LeakRefused) as refusal:
        certify_composite(change_slot(task, 0, depends_on="article"), groups_of(NOUN), "", {})
    assert refusal.value.codes == ["structure"]
    assert certify_composite(task, groups_of(NOUN), "", {}).checks == list(CHECKS)


def test_the_attached_fact_is_the_anchors_own_fact():
    task = NOUN.composite.task
    other_noun = next(e for e in BUILD.entries["gender"] if e.item.answer_key.target_units[0].lemma != task.slots[0].unit.lemma)
    assert_refused(NOUN, "structure", "not a fact of the anchor", task=change_slot(task, 1, unit=other_noun.item.answer_key.target_units[0]))
    frame_task = VERB.composite.task
    other_frame = next(e for e in BUILD.entries["frame"] if e.item.answer_key.target_units[0].unit_id != frame_task.slots[1].unit.unit_id)
    assert_refused(VERB, "structure", "not a fact of the anchor", task=change_slot(frame_task, 1, unit=other_frame.item.answer_key.target_units[0]))
    # Another sense of the same lemma is another sense's frame.
    unit = frame_task.slots[1].unit
    assert_refused(VERB, "structure", "not a fact of the anchor", task=change_slot(frame_task, 1, unit=unit.model_copy(update={"form_id": "frame.other.sense.v1"})))


def test_the_text_next_to_the_typing_input_is_signed_and_names_the_case_of_the_frame():
    for entry in (VERB, FIXED, TWO_WAY):
        composite = entry.composite
        case = composite.attached_material.case if composite.attached_material else entry.material.lexical.case
        cases = {composite.task.slots[-1].slot_id: case}
        assert shown_findings(composite.task, composite.typing_shown, cases) == []
        other = "Dat" if case == "Akk" else "Akk"
        assert shown_findings(composite.task, f" + {other}", cases)
        assert shown_findings(composite.task, "", cases)
        assert task_digest(composite.task, f" + {other}") != composite.certificate.task_sha256 == task_digest(composite.task, composite.typing_shown)
        with pytest.raises(LeakRefused, match="next to the typing input"):
            certify_composite(composite.task, option_groups(composite), f" + {other}", cases)
    # A noun task shows nothing next to its inputs.
    assert shown_findings(NOUN.composite.task, " + Akk", {})


@pytest.mark.parametrize("shown", [s for s in (" + Dat", " + Akk", "", " Haus") if s != VERB.composite.typing_shown])
def test_a_changed_shown_text_cannot_be_imported_for_a_two_slot_task(shown):
    entry = VERB
    data = entry.model_dump(mode="json")
    data["composite"]["typing_shown"] = shown
    with pytest.raises(Exception, match="next to the typing input|shown text changed"):
        BankEntry.model_validate(data)
    assert BankEntry.model_validate(entry.model_dump(mode="json")) == entry


def test_the_instruction_of_a_verb_meaning_task_is_the_same_for_every_verb_and_the_leak_check_covers_it():
    reflexive = next(e for e in VERB_ENTRIES if e.item.answer_key.canonical_answer.startswith("sich "))
    plain = next(e for e in VERB_ENTRIES if not e.item.answer_key.canonical_answer.startswith("sich "))
    for entry in (reflexive, plain):
        assert final_instructions(entry.composite.task)["meaning"] == VERB_MEANING_INSTRUCTION
        assert shown_instruction(entry.item.answer_key, True) == VERB_MEANING_INSTRUCTION
        assert run(entry)[1] == []
    assert "sich" not in final_instructions(plain.composite.task)["meaning"].replace("додайте sich", "")
    # The old setup keeps its own text, which still names sich for a reflexive verb.
    assert shown_instruction(reflexive.item.answer_key, False) == "Введіть німецьке дієслово в інфінітиві зі словом sich."
    assert shown_instruction(plain.item.answer_key, False) == "Введіть німецьке дієслово в інфінітиві."
    assert_refused(reflexive, "key_visible", "instruction differs by the verb",
                   instructions={"meaning": "Введіть німецьке дієслово в інфінітиві зі словом sich.", "frame": "x"})
    # A noun meaning task has no sich control, so its own instruction stands.
    assert shown_instruction(NOUN.item.answer_key, True) == "Введіть німецький іменник без артикля."
