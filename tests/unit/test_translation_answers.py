"""Answer checking and credit of translation tasks: one example per rule."""
import pytest

from delearn.api.wording import wording_for
from delearn.domain.contracts import LearnerAnswer
from delearn.domain.handlers import handlers
from delearn.lexicon.models import Fact, Provenance, Sense
from delearn.storage.repository import payload_hash
from delearn.translation.build import build_bundle, load_curation, load_inventory, task_entry
from delearn.translation.check import normalize_uk

INVENTORY = load_inventory()
BUNDLE, _, _ = build_bundle(INVENTORY, load_curation())
SENSES = {s.sense_id: s for s in INVENTORY.senses}
DICTIONARY = Provenance(kind="wiktionary-de", source="test")


def entry(direction, sense_id):
    return next(e for e in BUNDLE.entries if (e.material.translation.direction, e.material.translation.sense_id) == (direction, sense_id))


def grade(e, raw, kind="text"):
    """(diagnosis, acceptance, evidence atoms) the way the service computes them."""
    key, exercise = e.item.answer_key, e.exercise
    answer = LearnerAnswer(answer_id="answer", presentation_id=exercise.presentation_id, exercise_id=exercise.exercise_id,
                           exercise_revision=exercise.revision, submitted_at_ms=2000, kind=kind,
                           raw_text=raw if kind == "text" else None, choice_id=None, elapsed_ms=1000, idempotency_key="request",
                           payload_sha256="0" * 64)
    answer = answer.model_copy(update={"payload_sha256": payload_hash(answer)})
    kinds = handlers(e.item.target_skill)
    diagnosis = kinds.diagnose(key, answer, e.material, exercise)
    acceptance = kinds.accept(key, answer, diagnosis, e.material)
    answer = LearnerAnswer.model_validate({**answer.model_dump(), "acceptance": acceptance})
    return diagnosis, acceptance, kinds.credit(answer, diagnosis, key, exercise)


def outcome(e, raw, kind="text"):
    atoms = grade(e, raw, kind)[2]
    assert len(atoms) == 1 and atoms[0].skill is None and atoms[0].assessed_atom_name == "unit_recall"
    return atoms[0].outcome, atoms[0].weight


def reflexive(direction):
    """A copy of the lüften sense that is reflexive: the inventory has no dictionary-prompted reflexive verb."""
    base = SENSES["lüften#ventilate"]
    fact = lambda value: Fact(value=value, provenance=DICTIONARY)
    sense = Sense.model_validate({**base.model_dump(), "construction": fact("sich lüften").model_dump(),
                                  "reflexive_case": fact("Akk").model_dump()})
    topics = ["general"]
    manifest = "0" * 64
    return task_entry(direction, sense, sense.uk_to_de_prompts[0].value if direction == "uk_de" else "sich lüften",
                      topics, INVENTORY, manifest)


@pytest.mark.parametrize("raw", ["Bildschirm", " Bildschirm ", "der Bildschirm", "die Bildschirm", "das Bildschirm"])
def test_uk_de_noun_is_answered_without_the_article_and_a_typed_article_is_ignored(raw):
    e = entry("uk_de", "Bildschirm#screen")
    assert outcome(e, raw) == ("success", 1.0)
    diagnosis = grade(e, raw)[0]
    assert diagnosis.outcome == "correct" and diagnosis.skill_scoreable


def test_the_feedback_shows_the_correct_article():
    e = entry("uk_de", "Bildschirm#screen")
    shown, filled = wording_for(e.item.answer_key).answers(e.item.answer_key, e.material)
    assert shown == ["der Bildschirm"] and filled == "der Bildschirm"
    assert wording_for(e.item.answer_key).instruction(e.item.answer_key) == "Введіть німецький іменник без артикля."
    wrong = grade(e, "die Monitor")[0]
    assert wrong.outcome == "incorrect" and "der Bildschirm" in wording_for(e.item.answer_key).facts(e.item.answer_key, wrong, e.material)[0]


@pytest.mark.parametrize("raw", ["Monitor", "bildschirm", "Bildschirme", "der", "", "  "])
def test_uk_de_noun_other_answers_fail(raw):
    e = entry("uk_de", "Bildschirm#screen")
    expected = ("neutral", 0.0) if not raw.strip() else ("failure", 1.0)
    assert outcome(e, raw) == expected


def test_uk_de_verb_is_answered_as_the_infinitive_without_governed_words():
    e = entry("uk_de", "lüften#ventilate")
    assert outcome(e, "lüften") == ("success", 1.0)
    assert wording_for(e.item.answer_key).instruction(e.item.answer_key) == "Введіть німецьке дієслово в інфінітиві."
    for raw in ("zu lüften", "lüftet", "lüftete", "sich lüften"):
        assert outcome(e, raw) == ("failure", 1.0)


def test_uk_de_reflexive_verb_needs_sich():
    e = reflexive("uk_de")
    assert e.item.answer_key.canonical_answer == "sich lüften" and e.item.answer_key.accepted_answers == ["sich lüften"]
    assert outcome(e, "sich lüften") == ("success", 1.0)
    assert outcome(e, "lüften") == ("failure", 1.0)
    assert wording_for(e.item.answer_key).instruction(e.item.answer_key) == "Введіть німецьке дієслово в інфінітиві зі словом sich."


@pytest.mark.parametrize("raw", ["екран", "Екран", "  екран  ", "екран.", "екран!", "екран…", "ЕКРАН?"])
def test_de_uk_answers_are_compared_after_the_versioned_normalization(raw):
    assert outcome(entry("de_uk", "Bildschirm#screen"), raw) == ("success", 1.0)


@pytest.mark.parametrize("raw", ["комп'ютер", "комп’ютер", "компʼютер", "Комп’ютер.", " КОМП'ЮТЕР "])
def test_de_uk_apostrophe_variants_are_one_letter(raw):
    e = entry("de_uk", "Computer#computer")
    assert outcome(e, raw) == ("success", 1.0)
    assert normalize_uk(raw) == "комп'ютер"


def test_the_normalization_is_versioned_and_documented_in_the_material():
    e = entry("de_uk", "Bildschirm#screen")
    assert e.material.translation.normalization == "uk_text_v1"
    assert normalize_uk("  A’b. ") == "a'b" and normalize_uk("a  b") == "a  b"


def test_de_uk_accepts_every_dictionary_answer():
    e = entry("de_uk", "tragen#carry")
    assert outcome(e, "нести") == ("success", 1.0) and outcome(e, "носити") == ("success", 1.0)


def test_a_dictionary_answer_is_a_success_and_a_variant_is_a_licensed_variant():
    e = entry("de_uk", "Bildschirm#screen")
    assert grade(e, "екран")[0].evidence_kind == "exact_key"
    assert grade(e, "Екран.")[0].evidence_kind == "licensed_variant"
    assert grade(e, "екран")[1].outcome == "accepted"


def test_an_answer_that_only_a_model_wrote_is_neutral_with_a_note():
    e = entry("de_uk", "Bildschirm#screen")
    diagnosis, acceptance, atoms = grade(e, "монітор")
    assert acceptance is None and diagnosis.outcome == "unknown" and not diagnosis.unit_scoreable
    assert [(a.outcome, a.weight) for a in atoms] == [("neutral", 0.0)]
    facts = wording_for(e.item.answer_key).facts(e.item.answer_key, diagnosis, e.material)[0]
    assert "не враховано як помилку" in facts
    assert outcome(e, "МОНІТОР.") == ("neutral", 0.0)


def test_anything_else_and_dont_know_are_failures():
    e = entry("de_uk", "Bildschirm#screen")
    assert outcome(e, "стіл") == ("failure", 1.0)
    diagnosis, acceptance, atoms = grade(e, None, kind="dont_know")
    assert diagnosis.evidence_kind == "explicit_dont_know" and not diagnosis.skill_scoreable and acceptance is None
    assert [(a.outcome, a.weight) for a in atoms] == [("failure", 1.0)]
    assert outcome(entry("uk_de", "Bildschirm#screen"), None, kind="dont_know") == ("failure", 1.0)


def test_a_translation_answer_has_one_unit_atom_and_the_lemma_history_is_shared():
    for e, raw in ((entry("uk_de", "Bildschirm#screen"), "Bildschirm"), (entry("de_uk", "Bildschirm#screen"), "екран"),
                   (entry("de_uk", "Bildschirm#screen"), "стіл")):
        atoms = grade(e, raw)[2]
        assert len(atoms) == 1 and atoms[0].skill is None and atoms[0].assessed_feature_names == []
        assert atoms[0].unit_id == e.item.answer_key.target_units[0].unit_id
    uk_de, de_uk = entry("uk_de", "Bildschirm#screen"), entry("de_uk", "Bildschirm#screen")
    assert uk_de.item.answer_key.target_units[0].unit_id != de_uk.item.answer_key.target_units[0].unit_id
    assert uk_de.item.answer_key.target_units[0].lemma_id == de_uk.item.answer_key.target_units[0].lemma_id == "de:NOUN:Bildschirm"
