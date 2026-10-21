"""Source-shaped miniature dictionary controls, not a production corpus bank."""

import json
import sqlite3
from types import SimpleNamespace

import pytest

from delearn.api.content import CertifiedBank
from delearn.app_setup.bank_curriculum import compile_curriculum, source_cells
from delearn.domain.contracts import SKILLS, SourceRef
from delearn.generation.checks import SpacyAnalyzer
from delearn.generation.models import Candidate, construct


@pytest.fixture
def source_dictionary(tmp_path):
    path = tmp_path / "dictionary.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript("""CREATE TABLE lemma(lemma_id INTEGER PRIMARY KEY,language_code TEXT,pos TEXT,lemma TEXT);
        CREATE TABLE form_cell(cell_id INTEGER PRIMARY KEY,lemma_id INTEGER,surface TEXT,features_json TEXT);
        CREATE TABLE source_form(cell_id INTEGER,dataset TEXT,release TEXT,record_id INTEGER,form_index INTEGER,raw_form_json TEXT);
        CREATE TABLE source_record(dataset TEXT,release TEXT,record_id INTEGER,artifact_sha256 TEXT,license_id TEXT,attribution TEXT,source_uri TEXT);""")
        rows = [
            (
                "Mann",
                "noun",
                "Mann",
                {"case": "Nom", "number": "Sing"},
                {"form": "Mann", "article": "der", "tags": ["nominative", "singular"]},
            ),
            (
                "Mann",
                "noun",
                "Mann",
                {"case": "Dat", "number": "Sing"},
                {"form": "Mann", "article": "dem", "tags": ["dative", "singular"]},
            ),
            (
                "gehen",
                "verb",
                "geht",
                {"tense": "Pres"},
                {"form": "geht", "pronouns": ["er", "sie", "es"], "tags": ["present"]},
            ),
            (
                "gehen",
                "verb",
                "ging",
                {"tense": "Past"},
                {"form": "ging", "pronouns": ["ich"], "tags": ["past"]},
            ),
            (
                "gehen",
                "verb",
                "gegangen",
                {"verb_form": "ParticipleII"},
                {"form": "gegangen", "tags": ["perfect", "participle-2"]},
            ),
            (
                "gehen",
                "verb",
                "sein",
                {},
                {"form": "sein", "tags": ["perfect", "auxiliary"]},
            ),
            (
                "sein",
                "verb",
                "ist",
                {"tense": "Pres"},
                {"form": "ist", "pronouns": ["er", "sie", "es"], "tags": ["present"]},
            ),
            (
                "haben",
                "verb",
                "hat",
                {"tense": "Pres"},
                {"form": "hat", "pronouns": ["er", "sie", "es"], "tags": ["present"]},
            ),
            (
                "werden",
                "verb",
                "wird",
                {"tense": "Pres"},
                {"form": "wird", "pronouns": ["er", "sie", "es"], "tags": ["present"]},
            ),
            (
                "Frau",
                "noun",
                "Frau",
                {"case": "Nom", "number": "Sing"},
                {"form": "Frau", "article": "die", "tags": ["nominative", "singular"]},
            ),
            (
                "Frau",
                "noun",
                "Frau",
                {"case": "Dat", "number": "Sing"},
                {"form": "Frau", "article": "der", "tags": ["dative", "singular"]},
            ),
        ]
        for i, (lemma, pos, surface, features, raw) in enumerate(rows, 1):
            db.execute("INSERT INTO lemma VALUES(?,?,?,?)", (i, "de", pos, lemma))
            db.execute(
                "INSERT INTO form_cell VALUES(?,?,?,?)",
                (i, i, surface, json.dumps(features)),
            )
            db.execute(
                "INSERT INTO source_form VALUES(?,?,?,?,?,?)",
                (i, "authored", "control", i, 0, json.dumps(raw)),
            )
            db.execute(
                "INSERT INTO source_record VALUES(?,?,?,?,?,?,?)",
                (
                    "authored",
                    "control",
                    i,
                    "a" * 64,
                    "authored-control",
                    "Authored source-shaped control",
                    "https://example.test/dictionary",
                ),
            )
    curriculum = tmp_path / "curriculum.json"
    curriculum.write_text(
        json.dumps(
            [
                {
                    "skill": s,
                    "lemma": "Mann" if s in {"noun_gender", "prep_case"} else "gehen",
                }
                for s in SKILLS
            ]
        ),
        encoding="utf-8",
    )
    cfg = SimpleNamespace(
        dictionary=SimpleNamespace(database_sha256="a" * 64, manifest_sha256="b" * 64),
        topics=["general"],
        topic_keywords=[],
    )
    return cfg, {"dictionary_database": path, "curriculum": curriculum}


def test_source_pronoun_groups_and_noun_article_are_not_lost(source_dictionary):
    _, paths = source_dictionary
    with sqlite3.connect(paths["dictionary_database"]) as db:
        db.row_factory = sqlite3.Row
        cells, aux = source_cells(db, "gehen", "VERB")
        assert aux == {"sein"}
        assert all(c.surface != "sein" for c in cells)
        third = next(c for c in cells if c.surface == "geht")
        assert (third.morph.person, third.morph.number, third.morph.verb_form) == (
            3,
            "Sing",
            "Fin",
        )
        assert third.morph.mood is None  # absent source mood is not invented
        noun, _ = source_cells(db, "Mann", "NOUN")
        assert next(c for c in noun if c.morph.case == "Nom").morph.gender == "Masc"
        assert next(c for c in noun if c.morph.case == "Dat").morph.gender is None


def test_seven_source_bound_targets_and_only_article_enumeration(source_dictionary):
    cfg, paths = source_dictionary
    targets, materials, report = compile_curriculum(cfg, paths)
    assert {t.constraint.skill for t in targets} == set(SKILLS)
    assert report["excluded"] == []
    assert len({t.unit.unit_id for t in targets}) == 7
    for target in targets:
        mat = materials[target.target_id]
        assert bool(mat.enumeration) == (
            target.constraint.skill in {"noun_gender", "prep_case"}
        )
        assert all(c.sources for c in target.cells)
        assert target.constraint.contrasts == ({"case": ["Acc", "Nom"]} if target.constraint.skill == "prep_case" else {})
        if target.constraint.skill == "praeteritum_strong":
            assert target.constraint.expected_morph.person == 1
            assert report["retrieval_hints"][target.target_id]["required_tokens"] == [
                "ich"
            ]
        if target.constraint.skill == "perfekt_aux":
            assert report["retrieval_hints"][target.target_id]["host_surfaces"] == [
                "gegangen"
            ]


@pytest.mark.parametrize(
    "skill,sentence",
    [
        (
            "noun_gender",
            "Ich glaube, dass der Mann heute wirklich sehr freundlich ist.",
        ),
        ("prep_case", "Ich gehe heute mit dem Mann in die Stadt."),
    ],
)
def test_canonical_article_identity_maps_to_real_pinned_analyzer(
    source_dictionary, skill, sentence
):
    cfg, paths = source_dictionary
    targets, materials, _ = compile_curriculum(cfg, paths)
    target = next(t for t in targets if t.constraint.skill == skill)
    item, exercise = construct(
        target,
        Candidate(
            sentence=sentence,
            source_kind="curated_fixture",
            sources=[
                SourceRef(
                    dataset="authored",
                    release="software-control",
                    record_id="sentence",
                    artifact_sha256="c" * 64,
                    license_id="authored-control",
                    attribution="Authored software control sentence",
                    uri="https://example.test/control",
                )
            ],
            cluster_id="authored",
        ),
        skill,
        0,
    )
    item, exercise = CertifiedBank(materials).prepare(target, item, exercise)
    assert exercise.format == "multiple_choice"
    assert SpacyAnalyzer()(target, item.answer_key).result == "pass"


def test_variable_auxiliary_seed_is_excluded(source_dictionary):
    cfg, paths = source_dictionary
    with sqlite3.connect(paths["dictionary_database"]) as db:
        db.execute("INSERT INTO form_cell VALUES(100,6,'haben','{}')")
        db.execute(
            "INSERT INTO source_form VALUES(?,?,?,?,?,?)",
            (
                100,
                "authored",
                "control",
                6,
                1,
                json.dumps({"form": "haben", "tags": ["perfect", "auxiliary"]}),
            ),
        )
        # Both sourced alternatives remain represented; neither is forced.
    targets, _, report = compile_curriculum(cfg, paths)
    assert not any(
        t.constraint.skill in {"perfekt_aux", "partizip_ii"} for t in targets
    )
    assert (
        sum(
            e["reason"] == "participle_or_unique_lexical_auxiliary_unavailable"
            for e in report["excluded"]
        )
        == 2
    )


@pytest.fixture(scope="module")
def pinned_analyzer():
    return SpacyAnalyzer()


@pytest.mark.parametrize(
    "skill,lemma,sentence,reason",
    [
        (
            "noun_gender",
            "Frau",
            "Ich besuche heute die Frau vor dem großen Bahnhof.",
            "hard_context_contradiction",
        ),
        (
            "praeteritum_strong",
            "gehen",
            "Ich glaube, dass der Mann gestern nach Hause ging.",
            "fixed_subject_unconfirmed",
        ),
        (
            "prep_case",
            "Mann",
            "Der Mann kommt heute mit dem Bruder in die Stadt.",
            "local_construction_unconfirmed",
        ),
        (
            "prep_case",
            "Mann",
            "Ich lese heute von dem Mann mit einer großen Tasche.",
            "local_construction_unconfirmed",
        ),
        (
            "prep_case",
            "Mann",
            "Ich kenne den Mann, mit dem du gestern gesprochen hast.",
            "hard_context_contradiction",
        ),
    ],
)
def test_fixed_context_and_declared_arguments_are_required(
    source_dictionary, pinned_analyzer, skill, lemma, sentence, reason
):
    cfg, paths = source_dictionary
    paths["curriculum"].write_text(
        json.dumps([{"skill": skill, "lemma": lemma}]), encoding="utf-8"
    )
    targets, _, report = compile_curriculum(cfg, paths)
    assert report["excluded"] == []
    target = targets[0]
    sentence_source = SourceRef(
        dataset="authored",
        release="software-control",
        record_id="context-counterexample",
        artifact_sha256="c" * 64,
        license_id="authored-control",
        attribution="Authored software control sentence",
        uri="https://example.test/context",
    )
    item, _ = construct(
        target,
        Candidate(
            sentence=sentence,
            source_kind="curated_fixture",
            sources=[sentence_source],
            cluster_id="authored",
        ),
        "context-control",
        0,
    )
    result = pinned_analyzer(target, item.answer_key)
    assert result.result == "abstain"
    assert reason in result.reason_codes


def test_ambiguous_case_observation_does_not_prove_fixed_context(
    source_dictionary, pinned_analyzer
):
    cfg, paths = source_dictionary
    targets, _, _ = compile_curriculum(cfg, paths)
    target = next(t for t in targets if t.constraint.skill == "noun_gender")
    sentence = "Heute kommt der Mann mit einem großen Hund in die Stadt."
    source = SourceRef(
        dataset="authored",
        release="software-control",
        record_id="ambiguous-observation",
        artifact_sha256="c" * 64,
        license_id="authored-control",
        attribution="Authored software control sentence",
        uri="https://example.test/ambiguity",
    )
    item, _ = construct(
        target,
        Candidate(
            sentence=sentence,
            source_kind="curated_fixture",
            sources=[source],
            cluster_id="authored",
        ),
        "ambiguity-control",
        0,
    )
    doc = pinned_analyzer.nlp(sentence)
    token = next(t for t in doc if t.text == "der")
    assert token.morph.get("Case") == ["Nom"]
    # Instrument an explicitly ambiguous analyzer observation, not the bank key.
    token.set_morph(str(token.morph).replace("Case=Nom", "Case=Acc,Nom"))

    def observed(_):
        return doc

    observed.meta = pinned_analyzer.nlp.meta
    observed.pipe_names = pinned_analyzer.nlp.pipe_names
    result = SpacyAnalyzer(observed)(target, item.answer_key)
    assert result.result == "abstain"
    assert result.reason_codes == ["hard_context_ambiguous"]


def test_topic_config_reaches_every_compiled_target(source_dictionary):
    cfg, paths = source_dictionary
    cfg.topics = ["work"]
    cfg.topic_keywords = ["Arbeit"]
    targets, _, report = compile_curriculum(cfg, paths)
    assert targets
    assert all(target.topics == ["work"] for target in targets)
    assert all(hint["topic_keywords"] == ["Arbeit"] for hint in report["retrieval_hints"].values())
