"""Lexical inventory: provenance on every key field, source selection and coverage."""
import json
from importlib.resources import files

import pytest
from pydantic import ValidationError

from delearn.lexicon.build import (
    BankLemma, bank_lemmas, build_inventory, load_curation, packaged_bundles, report, validate_inventory,
)
from delearn.lexicon.models import Curation, Fact, Inventory, Provenance, Sense

ARZT = {
    "word": "Arzt", "pos": "noun", "lang_code": "de", "tags": ["masculine"],
    "forms": [{"form": "Arzt", "tags": ["nominative", "singular"]}, {"form": "Ärzte", "tags": ["nominative", "plural"]}],
    "senses": [{"glosses": ["Heilkundiger"], "sense_index": "1"}, {"glosses": ["Titel"], "sense_index": "2"}],
    "translations": [{"word": "лікар", "lang_code": "uk", "sense_index": "1"}, {"word": "доктор", "lang_code": "uk", "sense_index": "2"}],
}
BEZAHLEN = {
    "word": "bezahlen", "pos": "verb", "lang_code": "de",
    "forms": [
        {"form": "bezahle", "tags": ["present"]}, {"form": "bezahlst", "tags": ["present"]}, {"form": "bezahlt", "tags": ["present"]},
        {"form": "bezahlte", "tags": ["past"]}, {"form": "bezahlt", "tags": ["participle-2", "perfect"]},
        {"form": "haben", "tags": ["auxiliary", "perfect"]},
    ],
    "senses": [{"glosses": ["Geld geben"], "sense_index": "1"}],
    "translations": [{"word": "платить", "lang_code": "ru", "sense_index": "1"}],
}
GEBEN = {
    "word": "geben", "pos": "verb", "lang_code": "de",
    "forms": [
        {"form": "gebe", "tags": ["present"]}, {"form": "gibst", "tags": ["present"]}, {"form": "gibt", "tags": ["present"]},
        {"form": "gab", "tags": ["past"]}, {"form": "gegeben", "tags": ["participle-2", "perfect"]},
        {"form": "haben", "tags": ["auxiliary", "perfect"]},
    ],
    "senses": [{"glosses": ["reichen"], "sense_index": "1"}],
    "translations": [],
}
PLATIT = {"word": "платить", "pos": "verb", "lang_code": "ru", "translations": [{"word": "платити", "lang_code": "uk"}]}


def write(cache, edition, word, *records):
    path = cache / edition / f"{word}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")


@pytest.fixture
def cache(tmp_path):
    write(tmp_path, "dewiktionary", "Arzt", ARZT)
    write(tmp_path, "dewiktionary", "bezahlen", BEZAHLEN)
    write(tmp_path, "dewiktionary", "geben", GEBEN)
    write(tmp_path, "ruwiktionary", "платить", PLATIT)
    return tmp_path


BANK = {
    ("NOUN", "Arzt"): BankLemma(frozenset(), frozenset({"i-arzt"})),
    ("VERB", "bezahlen"): BankLemma(frozenset({"haben"}), frozenset({"i-bezahlen"})),
    ("VERB", "geben"): BankLemma(frozenset(), frozenset({"i-geben-1", "i-geben-2"})),
}
CURATION = [
    Curation(pos="NOUN", lemma="Arzt", gloss="doctor", de_sense="1", de_gloss="Heil", answers=["лікар", "доктор"]),
    Curation(pos="VERB", lemma="bezahlen", gloss="pay", de_sense="1", de_gloss="Geld", prompts=["оплатити"], answers=["платити", "оплатити"]),
    Curation(pos="VERB", lemma="geben", gloss="give", construction="geben + Dat", answers=["давати"], items=["i-geben-1"]),
    Curation(pos="VERB", lemma="geben", gloss="exist", construction="geben: es gibt + Akk", answers=["існувати"], items=["i-geben-2"]),
]


def test_each_translation_carries_the_source_that_offers_it(cache):
    inventory = build_inventory(CURATION, BANK, cache)
    senses = {s.sense_id: s for s in inventory.senses}
    assert [(f.value, f.provenance.kind) for f in senses["Arzt#doctor"].de_to_uk_answers] == [
        ("лікар", "wiktionary-de"), ("доктор", "ai")]
    assert [s.bank_items for s in inventory.senses if s.lemma == "geben"] == [["i-geben-2"], ["i-geben-1"]]
    assert [(f.value, f.provenance.kind) for f in senses["bezahlen#pay"].de_to_uk_answers] == [
        ("платити", "ru-pivot"), ("оплатити", "ai")]
    assert senses["bezahlen#pay"].uk_to_de_prompts[0].provenance.kind == "ai"
    assert senses["bezahlen#pay"].evidence[-1].words == ["платити"]
    ai = senses["geben#give"].de_to_uk_answers[0].provenance
    assert (ai.kind, ai.ai_family, ai.ai_model) == ("ai", "anthropic", "claude-sonnet-5-5")
    assert senses["geben#give"].construction.provenance.kind == "ai"
    validate_inventory(inventory, BANK)


def test_lemma_facts_come_from_the_dictionary(cache):
    lemmas = {row.lemma: row for row in build_inventory(CURATION, BANK, cache).lemmas}
    assert (lemmas["Arzt"].noun.gender.value, lemmas["Arzt"].noun.plural.value) == ("Masc", "Ärzte")
    assert lemmas["bezahlen"].verb.praesens_stem_change is None
    assert lemmas["geben"].verb.praesens_stem_change.value == "gibst, gibt"
    assert lemmas["geben"].verb.praeteritum.value == "gab"


def test_a_translation_without_any_source_must_be_written(cache):
    with pytest.raises(ValueError, match="no dictionary translation"):
        build_inventory([CURATION[0].model_copy(update={"answers": None, "de_sense": "3", "de_gloss": "Heil"}), *CURATION[1:]], BANK, cache)


def test_a_word_listed_under_another_dictionary_sense_is_not_credited_to_the_dictionary(cache):
    other_sense = CURATION[0].model_copy(update={"de_sense": "2", "de_gloss": "Titel", "answers": ["лікар", "доктор"]})
    senses = {s.sense_id: s for s in build_inventory([other_sense, *CURATION[1:]], BANK, cache).senses}
    assert [(f.value, f.provenance.kind) for f in senses["Arzt#doctor"].de_to_uk_answers] == [
        ("лікар", "ai"), ("доктор", "wiktionary-de")]


def test_the_build_fails_when_the_pinned_dictionary_sense_changed(cache):
    for update, message in (({"de_gloss": "Titel"}, "pinned"), ({"de_sense": "9", "de_gloss": "Titel"}, "no sense 9")):
        with pytest.raises(ValueError, match=message):
            build_inventory([CURATION[0].model_copy(update=update), *CURATION[1:]], BANK, cache)


def test_a_lemma_with_several_senses_must_list_the_bank_items_of_each(cache):
    without_items = [c.model_copy(update={"items": None}) if c.lemma == "geben" else c for c in CURATION]
    with pytest.raises(ValueError, match="lists the bank items"):
        build_inventory(without_items, BANK, cache)


def test_validation_fails_on_a_key_field_without_provenance(cache):
    document = json.loads(build_inventory(CURATION, BANK, cache).model_dump_json())
    del document["senses"][0]["de_to_uk_answers"][0]["provenance"]
    with pytest.raises(ValidationError, match="provenance"):
        Inventory.model_validate(document)
    document = json.loads(build_inventory(CURATION, BANK, cache).model_dump_json())
    del document["lemmas"][0]["noun"]["gender"]["provenance"]
    with pytest.raises(ValidationError, match="provenance"):
        Inventory.model_validate(document)


def test_ai_and_dictionary_provenance_are_strict():
    with pytest.raises(ValidationError, match="author family and model"):
        Provenance(kind="ai")
    with pytest.raises(ValidationError, match="source reference"):
        Provenance(kind="wiktionary-de")
    with pytest.raises(ValidationError, match="Only AI"):
        Provenance(kind="curated", ai_family="anthropic")
    with pytest.raises(ValidationError):
        Fact.model_validate({"value": "x"})


def test_validation_rejects_a_wrong_article_and_a_missing_lemma(cache):
    inventory = build_inventory(CURATION, BANK, cache)
    wrong = inventory.model_copy(deep=True)
    wrong.senses[0] = wrong.senses[0].model_copy(update={"construction": Fact(value="die Arzt", provenance=wrong.senses[0].construction.provenance)})
    with pytest.raises(ValueError, match="article"):
        validate_inventory(wrong, BANK)
    with pytest.raises(ValueError, match="lemma set differs"):
        validate_inventory(inventory, {**BANK, ("NOUN", "Brot"): BankLemma(frozenset(), frozenset({"i-brot"}))})


def test_validation_requires_exactly_one_sense_per_bank_item_and_lemma(cache):
    inventory = build_inventory(CURATION, BANK, cache)
    senses = {s.sense_id: s for s in inventory.senses}
    missing = inventory.model_copy(update={"senses": [s for s in inventory.senses if s.sense_id != "geben#exist"]})
    with pytest.raises(ValueError, match=r"i-geben-2 has 0 senses"):
        validate_inventory(missing, BANK)
    twice = senses["geben#exist"].model_copy(update={"bank_items": ["i-geben-1", "i-geben-2"]})
    doubled = inventory.model_copy(update={"senses": [twice if s.sense_id == "geben#exist" else s for s in inventory.senses]})
    with pytest.raises(ValueError, match=r"i-geben-1 has 2 senses"):
        validate_inventory(doubled, BANK)
    foreign = senses["Arzt#doctor"].model_copy(update={"bank_items": ["i-arzt", "i-bezahlen"]})
    stray = inventory.model_copy(update={"senses": [foreign if s.sense_id == "Arzt#doctor" else s for s in inventory.senses]})
    with pytest.raises(ValueError, match="does not target the lemma"):
        validate_inventory(stray, BANK)


def test_validation_rejects_duplicate_lemma_rows(cache):
    inventory = build_inventory(CURATION, BANK, cache)
    with pytest.raises(ValueError, match="duplicate lemma row"):
        validate_inventory(inventory.model_copy(update={"lemmas": [*inventory.lemmas, inventory.lemmas[0]]}), BANK)


def test_validation_repeats_the_bank_auxiliary_check(cache):
    inventory = build_inventory(CURATION, BANK, cache)
    wrong = {**BANK, ("VERB", "bezahlen"): BankLemma(frozenset({"sein"}), BANK[("VERB", "bezahlen")].items)}
    with pytest.raises(ValueError, match="bank answer keys use"):
        validate_inventory(inventory, wrong)


def test_validation_rejects_blank_and_padded_values(cache):
    inventory = build_inventory(CURATION, BANK, cache)
    sense = inventory.senses[0]
    for value in (" ", "лікар "):
        fact = sense.de_to_uk_answers[0].model_copy(update={"value": value})
        bad = inventory.model_copy(update={"senses": [sense.model_copy(update={"de_to_uk_answers": [fact]}), *inventory.senses[1:]]})
        with pytest.raises(ValueError, match="blank or padded"):
            validate_inventory(bad, BANK)
    with pytest.raises(ValidationError):
        Fact.model_validate({"value": "  ", "provenance": sense.construction.provenance.model_dump()})


def test_build_refuses_an_existing_output_before_fetching(tmp_path, monkeypatch):
    from delearn.lexicon import __main__ as cli

    existing = tmp_path / "inventory.json"
    existing.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli, "build_inventory", lambda *a: pytest.fail("fetched before checking the output"))
    monkeypatch.setattr("sys.argv", ["lexicon", "build", "--cache", str(tmp_path / "cache"), "--output", str(existing)])
    with pytest.raises(SystemExit):
        cli.main()


def test_reflexive_case_is_recorded_exactly_for_constructions_with_sich(cache):
    def sense(**update):
        curation = CURATION[1].model_copy(update={"answers": ["платити"], **update})
        return {s.sense_id: s for s in build_inventory([CURATION[0], curation, *CURATION[2:]], BANK, cache).senses}["bezahlen#pay"]

    dative = sense(construction="sich etwas bezahlen", reflexive_case="Dat").reflexive_case
    assert (dative.value, dative.provenance.kind) == ("Dat", "curated")
    assert sense(construction="besichtigen und bezahlen").reflexive_case is None  # "sich" inside a word is not reflexive
    with pytest.raises(ValidationError, match="exactly for constructions with 'sich'"):
        sense(construction="sich bezahlen")
    with pytest.raises(ValidationError, match="exactly for constructions with 'sich'"):
        sense(reflexive_case="Akk")
    inventory = build_inventory([CURATION[0], CURATION[1].model_copy(update={"construction": "sich bezahlen", "reflexive_case": "Akk"}), *CURATION[2:]], BANK, cache)
    assert "Reflexive senses by case of sich: Akk 1, Dat 0" in report(inventory)
    assert "curated 1 (total" in report(inventory)  # the reflexive case is a key field with provenance
    with pytest.raises(ValidationError, match="must be one of"):
        Sense.model_validate({**inventory.senses[1].model_dump(), "reflexive_case": {"value": "Gen", "provenance": dative.provenance.model_dump()}})


def test_report_counts_fields_and_pairs_per_provenance(cache):
    text = report(build_inventory(CURATION, BANK, cache))
    assert "uk->de usable sense-translation pairs: wiktionary-de 1, ru-pivot 0, ai 3" in text
    assert "de->uk usable sense-translation pairs: wiktionary-de 1, ru-pivot 1, ai 4" in text
    assert "Lemmas without any translation: 0" in text


def test_packaged_inventory_covers_the_bank_lemmas():
    bank = bank_lemmas(packaged_bundles())
    assert len(bank) == 202
    inventory = Inventory.model_validate_json(files("delearn").joinpath("data/lexical-inventory.json").read_text(encoding="utf-8"))
    validate_inventory(inventory, bank)
    assert {(c.pos, c.lemma) for c in load_curation()} == set(bank)
    assert all(s.uk_to_de_prompts and s.de_to_uk_answers for s in inventory.senses)
    assert {s.sense_id: s.reflexive_case.value for s in inventory.senses if s.reflexive_case} == {
        "anmelden#register-oneself": "Akk", "bewerben#apply-for-job": "Akk",
        "empfehlen#advisable": "Akk", "vorbereiten#prepare-oneself": "Akk"}
    assert "Lemmas without any translation: 0" in report(inventory)


def test_packaged_inventory_separates_the_meanings_the_bank_uses():
    inventory = Inventory.model_validate_json(files("delearn").joinpath("data/lexical-inventory.json").read_text(encoding="utf-8"))
    senses = {s.sense_id: s for s in inventory.senses}
    for sense_id in (
        "einziehen#collect-payment", "einziehen#put-up-wall", "nehmen#take-in", "nehmen#take-transport", "geben#there-is",
        "gehen#depart", "schließen#conclude", "anmelden#register-oneself", "anmelden#register-someone",
        "vorbereiten#prepare-oneself", "vorbereiten#prepare-something", "steigen#board", "steigen#alight", "hören#obey",
    ):
        assert sense_id in senses, sense_id
    answers = lambda sense_id: {f.value for f in senses[sense_id].de_to_uk_answers}  # noqa: E731
    assert not answers("besichtigen#view-site") & {"відвідувати", "відвідати"}
    assert not answers("vorstellen#present") & {"знайомити", "познайомити"}
    assert not answers("vorbereiten#prepare-oneself") & {"готувати", "підготувати"}
    assert not answers("steigen#board") & {"виходити", "вийти"}
