"""Authored source-form fixtures for separated-verb resource projection."""
from __future__ import annotations

import gzip
import hashlib
import json

import pytest

from delearn.diagnosis.articles import ARTICLE_LEMMA_ID
from delearn.domain.contracts import Morph, Span
from delearn.evaluation.adapters import import_cells, prepare
from delearn.evaluation_data.records import Fact, ModelInput


def _particle_item(
    *,
    lemma: str = "abzavern",
    base: str = "zavern",
    particle: str = "ab",
    head: str = "zavere",
    candidate_head: str | None = None,
    candidate_particle: str | None = None,
) -> ModelInput:
    sentence = f"Ich {head} das Signal {particle}."
    head_start = sentence.index(head)
    particle_start = sentence.rfind(" " + particle + ".") + 1
    candidate_head = candidate_head or head
    candidate_sentence = (
        sentence[:head_start] + candidate_head + sentence[head_start + len(head):]
    )
    candidate_particle_start = particle_start + len(candidate_head) - len(head)
    if candidate_particle is not None:
        candidate_sentence = (
            candidate_sentence[:candidate_particle_start]
            + candidate_particle
            + candidate_sentence[candidate_particle_start + len(particle):]
        )
    facts = [
        Fact(name="subject", value="ich", source="authored-fixture"),
        Fact(name="particle_surface", value=particle, source="authored-fixture"),
        Fact(name="inflection_base_lemma", value=base, source="authored-fixture"),
        Fact(name="particle_dependency", value="svp", source="authored-fixture"),
        Fact(
            name="particle_span",
            value=f"{particle_start}:{particle_start + len(particle)}",
            source="authored-fixture",
        ),
    ]
    return ModelInput(
        example_id="authored-particle-fixture",
        canonical_sentence=sentence,
        candidate_sentence=candidate_sentence,
        key_span=Span(start=head_start, end=head_start + len(head)),
        candidate_span=Span(start=head_start, end=head_start + len(candidate_head)),
        key_surface=head,
        candidate_surface=candidate_head,
        lemma_id=f"de:VERB:{lemma}",
        required_construction="present",
        expected_form=Morph(
            pos="VERB", person=1, number="Sing", tense="Pres", mood="Ind", verb_form="Fin"
        ),
        fixed_context_facts=facts,
    )


def _ordinary_item() -> ModelInput:
    sentence = "Ich zavere das Signal."
    start = sentence.index("zavere")
    return ModelInput(
        example_id="authored-ordinary-fixture",
        canonical_sentence=sentence,
        candidate_sentence=sentence,
        key_span=Span(start=start, end=start + len("zavere")),
        candidate_span=Span(start=start, end=start + len("zavere")),
        key_surface="zavere",
        candidate_surface="zavere",
        lemma_id="de:VERB:zavern",
        required_construction="present",
        expected_form=Morph(
            pos="VERB", person=1, number="Sing", tense="Pres", mood="Ind", verb_form="Fin"
        ),
        fixed_context_facts=[Fact(name="subject", value="ich", source="authored-fixture")],
    )


def _replace_fact(item: ModelInput, name: str, value: str | None) -> ModelInput:
    facts = [fact for fact in item.fixed_context_facts if fact.name != name]
    if value is not None:
        facts.append(Fact(name=name, value=value, source="authored-fixture"))
    return item.model_copy(update={"fixed_context_facts": facts})


def _import_fixture(tmp_path, records: list[dict], inputs: list[ModelInput]):
    tmp_path.mkdir(parents=True, exist_ok=True)
    raw = tmp_path / "authored-kaikki.jsonl.gz"
    with gzip.open(raw, "wt", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    resources = import_cells(raw, inputs, tmp_path / "resources.json")
    return raw, resources


def _verb_record(word: str, forms: list[dict]) -> dict:
    return {"lang_code": "de", "pos": "verb", "word": word, "forms": forms}


def test_overview_heads_preserve_source_lineage_and_partial_coverage(tmp_path):
    item = _particle_item()
    record = _verb_record(
        "abzavern",
        [
            {"form": "zavere ab", "tags": ["present"], "pronouns": ["ich"]},
            {
                "form": "zavere ab",
                "tags": ["present", "subjunctive-i"],
                "pronouns": ["ich"],
            },
            {"form": "zavern ab", "tags": ["infinitive"], "pronouns": []},
            {
                "form": "zavert ab",
                "tags": ["present", "processual-passive"],
                "pronouns": ["ich"],
            },
            {
                "form": "oft zavere ab",
                "tags": ["first-person", "singular", "present", "indicative"],
                "source": "Analytical fixture, not a finite source cell",
            },
        ],
    )
    raw, resources = _import_fixture(tmp_path, [record], [item])
    lexical = [cell for cell in resources.cells if cell.lemma_id == item.lemma_id]
    by_source = {cell.sources[0].record_id: cell for cell in lexical}

    indicative = by_source["1:0"]
    assert indicative.surface == "zavere"
    assert indicative.lemma_id == "de:VERB:abzavern"
    assert indicative.lemma_id != "de:VERB:zavern"
    assert indicative.morph == Morph(
        pos="VERB", person=1, number="Sing", tense="Pres", mood="Ind",
        verb_form="Fin", separable=True,
    )
    source = indicative.sources[0]
    assert source.dataset == "kaikki-de"
    assert source.record_id == "1:0"
    assert source.artifact_sha256 == hashlib.sha256(raw.read_bytes()).hexdigest()
    assert source.license_id == "CC-BY-SA-4.0"
    assert source.uri.endswith("/abzavern")

    subjunctive = by_source["1:1"]
    assert subjunctive.surface == "zavere"
    assert subjunctive.morph.mood == "Sub"
    assert subjunctive.morph.separable is True
    assert not {"1:2", "1:3", "1:4"} & set(by_source)
    assert lexical and all(cell.coverage == "partial" for cell in lexical)
    assert resources.enumeration
    assert all(certificate.scope_lemma_ids == [ARTICLE_LEMMA_ID] for certificate in resources.enumeration)

    key, lexicon, target = prepare(item, resources)
    assert key.canonical_sentence == item.canonical_sentence
    assert key.accepted_answers == ["zavere"]
    assert target.unit.lemma_id == "de:VERB:abzavern"
    assert target.fixed_argument_facts["separable_particle"] == "ab"
    assert lexicon.cell(indicative.cell_id).sources[0].record_id == "1:0"


def test_flexion_subject_wrapper_projects_only_the_finite_head(tmp_path):
    item = _particle_item(
        lemma="umglimpfen", base="glimpfen", particle="um", head="glimpfe"
    )
    record = _verb_record(
        "umglimpfen",
        [
            {
                "form": "ich glimpfe um",
                "tags": ["first-person", "singular", "present", "active", "main-clause", "indicative"],
                "source": "Flexion:umglimpfen",
            }
        ],
    )
    _, resources = _import_fixture(tmp_path, [record], [item])
    cell = next(
        cell for cell in resources.cells
        if cell.lemma_id == "de:VERB:umglimpfen" and cell.sources[0].record_id == "1:0"
    )

    assert cell.surface == "glimpfe"
    assert cell.lemma_id == "de:VERB:umglimpfen"
    assert cell.morph == Morph(
        pos="VERB", person=1, number="Sing", tense="Pres", mood="Ind",
        verb_form="Fin", separable=True,
    )
    _, _, target = prepare(item, resources)
    assert target.fixed_argument_facts["separable_particle"] == "um"


@pytest.mark.parametrize(
    ("fact_name", "fact_value"),
    [
        ("particle_surface", None),
        ("particle_surface", "an"),
        ("inflection_base_lemma", "otherbase"),
        ("particle_dependency", "obj"),
    ],
)
def test_import_and_prepare_require_matching_particle_facts(tmp_path, fact_name, fact_value):
    item = _replace_fact(_particle_item(), fact_name, fact_value)
    record = _verb_record(
        "abzavern",
        [{"form": "zavere ab", "tags": ["present"], "pronouns": ["ich"]}],
    )
    _, resources = _import_fixture(tmp_path, [record], [item])

    assert not any(
        cell.lemma_id == item.lemma_id and cell.surface == item.key_surface
        and cell.morph.separable is True
        for cell in resources.cells
    )
    with pytest.raises(ValueError, match="No sourced dictionary cell"):
        prepare(item, resources)


def test_particle_span_mismatch_or_overlap_blocks_prepare(tmp_path):
    item = _particle_item()
    record = _verb_record(
        "abzavern",
        [{"form": "zavere ab", "tags": ["present"], "pronouns": ["ich"]}],
    )
    _, resources = _import_fixture(tmp_path, [record], [item])

    word_start = item.canonical_sentence.index("Signal")
    mismatched = _replace_fact(item, "particle_span", f"{word_start}:{word_start + len('Signal')}")
    with pytest.raises(ValueError, match="Particle span differs or overlaps key"):
        prepare(mismatched, resources)

    overlap_item = _particle_item(lemma="abzavern", base="zavern", particle="ab", head="abzav")
    overlap_record = _verb_record(
        "abzavern",
        [{"form": "abzav ab", "tags": ["present"], "pronouns": ["ich"]}],
    )
    _, overlap_resources = _import_fixture(tmp_path / "overlap", [overlap_record], [overlap_item])
    overlapping = _replace_fact(
        overlap_item, "particle_span",
        f"{overlap_item.key_span.start}:{overlap_item.key_span.start + 2}",
    )
    with pytest.raises(ValueError, match="Particle span differs or overlaps key"):
        prepare(overlapping, overlap_resources)


def test_candidate_particle_change_is_checked_after_head_offset_shift(tmp_path):
    item = _particle_item(candidate_head="zavered", candidate_particle="an")
    record = _verb_record(
        "abzavern",
        [{"form": "zavere ab", "tags": ["present"], "pronouns": ["ich"]}],
    )
    _, resources = _import_fixture(tmp_path, [record], [item])

    with pytest.raises(ValueError, match="Candidate particle context changed"):
        prepare(item, resources)


def test_singleword_and_legacy_flexion_subject_wrapper_remain_unchanged(tmp_path):
    particle_item = _particle_item()
    ordinary_item = _ordinary_item()
    records = [
        _verb_record(
            "abzavern",
            [{"form": "zavere ab", "tags": ["present"], "pronouns": ["ich"]}],
        ),
        _verb_record(
            "zavern",
            [
                {"form": "zavere", "tags": ["first-person", "singular", "present", "indicative"]},
                {
                    "form": "ich zavere",
                    "tags": ["first-person", "singular", "present", "indicative"],
                    "source": "Flexion:zavern",
                },
            ],
        ),
    ]
    _, resources = _import_fixture(tmp_path, records, [particle_item, ordinary_item])
    ordinary = [cell for cell in resources.cells if cell.lemma_id == ordinary_item.lemma_id]

    assert {cell.sources[0].record_id: cell.surface for cell in ordinary} == {
        "2:0": "zavere", "2:1": "zavere",
    }
    assert all(cell.morph.separable is None for cell in ordinary)
    key, _, target = prepare(ordinary_item, resources)
    assert key.accepted_answers == ["zavere"]
    assert target.unit.lemma_id == "de:VERB:zavern"
    assert "separable_particle" not in target.fixed_argument_facts


def test_prepare_refuses_a_joint_answer_tuple_with_one_unsourced_surface(tmp_path):
    item = _particle_item()
    item = item.model_copy(update={
        "fixed_context_facts": item.fixed_context_facts + [
            Fact(
                name="accepted_key_surfaces",
                value=json.dumps(["zavere", "zaveret"]),
                source="authored-fixture",
            )
        ]
    })
    record = _verb_record(
        "abzavern",
        [{"form": "zavere ab", "tags": ["present"], "pronouns": ["ich"]}],
    )
    _, resources = _import_fixture(tmp_path, [record], [item])

    assert [
        cell.surface for cell in resources.cells
        if cell.lemma_id == item.lemma_id and cell.morph.person == 1
    ] == ["zavere"]
    with pytest.raises(ValueError, match="No sourced dictionary cell matches the supplied joint key tuple"):
        prepare(item, resources)


def test_missing_particle_context_does_not_borrow_base_lemma_cells(tmp_path):
    compound_item = _particle_item()
    context_only_names = {
        "particle_surface", "inflection_base_lemma", "particle_dependency", "particle_span",
    }
    compound_item = compound_item.model_copy(update={
        "fixed_context_facts": [
            fact for fact in compound_item.fixed_context_facts
            if fact.name not in context_only_names
        ]
    })
    base_item = _ordinary_item()
    records = [
        _verb_record(
            "abzavern",
            [
                {"form": "abzavere", "tags": ["present"], "pronouns": ["ich"]},
                {"form": "zavere ab", "tags": ["present"], "pronouns": ["ich"]},
            ],
        ),
        _verb_record(
            "zavern",
            [{"form": "zavere", "tags": ["present"], "pronouns": ["ich"]}],
        ),
    ]
    _, resources = _import_fixture(tmp_path, records, [compound_item, base_item])

    assert any(
        cell.lemma_id == base_item.lemma_id and cell.surface == "zavere"
        for cell in resources.cells
    )
    assert not any(
        cell.lemma_id == compound_item.lemma_id and cell.surface == "zavere"
        for cell in resources.cells
    )
    with pytest.raises(ValueError, match="No sourced dictionary cell"):
        prepare(compound_item, resources)
