"""Visible source noun readings constrain opt-in nominal choice admission."""

import pytest

from delearn.api import content
from delearn.api.content import CertifiedBank, nominal_choice_ambiguities
from delearn.api.models import Material
from delearn.app_setup.bank_curriculum import compile_curriculum
from delearn.diagnosis import approved_rules
from delearn.diagnosis.distractors import attach_choices, build_choices
from delearn.diagnosis.resources import SlotLicense
from delearn.domain.contracts import Morph, UnitRef
from delearn.generation.content import ContentPolicy
from delearn.generation.models import Candidate, Target, construct
from delearn.repro import digest
from tests.diagnosis_cases import SOURCE, all_tasks, cell
from tests.test_app_curriculum import source_dictionary


def nominal(lemma="Geldautomat", singular="Geldautomaten", plural="Geldautomaten", *, gated=True,
            include_host=True, include_plural=True):
    key, lexicon, answer, _ = all_tasks()["prep_case"][6]
    original = key.target_units[0]
    unit = UnitRef(**{**original.model_dump(), "lemma": lemma, "lemma_id": f"de:NOUN:{lemma}",
                     "unit_id": f"de:NOUN:{lemma}|{original.form_id}"})
    constraint = key.tested_constraints[0].model_copy(update={"target_lemma_id": unit.lemma_id})
    policy = ContentPolicy(expected_topic="general", field_description="Everyday contexts.",
                           keyword_anchors=["heute"]) if gated else None
    target = Target(target_id="nominal", unit=unit, constraint=constraint,
        cells=[lexicon.cell(cid) for cid in key.accepted_cell_ids], required_surface=answer,
        dictionary_manifest_sha256=lexicon.manifest_sha256, topics=["general"],
        fixed_argument_facts={"preposition": "mit"}, content_policy=policy)
    item, exercise = construct(target, Candidate(
        sentence=f"Ich spreche heute mit {answer} {singular} über meine Wohnung.",
        source_kind="curated_fixture", sources=[SOURCE], cluster_id="nominal"), "nominal", 0)
    noun_cells = [cell(unit.lemma_id, lemma, Morph(pos="NOUN", case="Nom", number="Sing", gender="Masc"), "nom"),
                  cell(unit.lemma_id, singular, Morph(pos="NOUN", case="Dat", number="Sing"), "dat.sing")]
    if include_plural:
        noun_cells.append(cell(unit.lemma_id, plural, Morph(pos="NOUN", case="Dat", number="Plur"), "dat.plur"))
    license = SlotLicense(license_id=constraint.government_rule_id, target_lemma_id=unit.lemma_id,
        construction=constraint.construction, lookup_lemma_ids=constraint.lookup_lemma_ids,
        expected_morph=constraint.expected_morph, context_sha256=digest(item.answer_key.masked_sentence()),
        sources=constraint.evidence_sources)
    material = Material(cells=lexicon.cells(constraint.lookup_lemma_ids) + (noun_cells if include_host else []),
        manifest_sha256=lexicon.manifest_sha256, licenses=[license], enumeration=lexicon._enumeration,
        rules=approved_rules(lexicon))
    return target, item, exercise, material, noun_cells


@pytest.mark.parametrize("lemma,surface", [("Geldautomat", "Geldautomaten"), ("Nachbar", "Nachbarn")])
def test_sourced_dative_plural_is_not_a_negative_choice(lemma, surface):
    target, item, exercise, material, _ = nominal(lemma, surface, surface)
    choices = build_choices(item.answer_key, material.lexicon())
    key = attach_choices(item.answer_key, choices)
    evidence = nominal_choice_ambiguities(key, exercise, material.cells)
    assert evidence["count"] == 1 and not evidence["unknown_reasons"]
    ambiguity = evidence["ambiguities"][0]
    assert ambiguity["surface"] == "den"
    assert ambiguity["reason"] == "plural_dative_distractor"
    assert all(r["noun_sources"] and r["article_sources"] for r in ambiguity["readings"])
    # The original certificate remains valid for its declared singular context;
    # the extra visible-host check prevents it becoming a misleading public foil.
    assert any(c.surface == "den" for c in choices.certificates)


def test_remove_one_of_four_options_preserves_remaining_certificates_and_key():
    target, item, exercise, material, _ = nominal()
    before = build_choices(item.answer_key, material.lexicon())
    assert len(before.choices) == 4
    adapter = CertifiedBank({target.target_id: material})
    prepared, public = adapter.prepare(target, item, exercise)
    assert public.format == "multiple_choice" and len(public.choices) == 3
    assert "den" not in [c.text for c in public.choices]
    assert adapter.prepared[item.item_id].certificates == [c for c in before.certificates if c.surface != "den"]
    old = item.answer_key.model_dump(exclude={"distractors", "contract_sha256"})
    assert prepared.answer_key.model_dump(exclude={"distractors", "contract_sha256"}) == old
    adapter.prepared[item.item_id].validate_for(prepared, public)
    assert adapter.preparation_report[item.item_id]["reason"] == "plural_dative_distractor"


@pytest.mark.parametrize("lemma,surface", [("Geldautomat", "Geldautomaten"), ("Nachbar", "Nachbarn")])
def test_ambiguity_removal_below_three_rejects_instead_of_typing(monkeypatch, lemma, surface):
    target, item, exercise, material, _ = nominal(lemma, surface, surface)
    original = build_choices
    monkeypatch.setattr(content, "build_choices", lambda *a, **kw: original(*a, **kw, max_choices=3))
    adapter = CertifiedBank({target.target_id: material})
    with pytest.raises(ValueError, match="plural_dative_distractor"):
        adapter.prepare(target, item, exercise)
    report = adapter.preparation_report[item.item_id]
    assert report["format"] == "rejected" and report["certified_options"] == 2
    assert item.item_id not in adapter.prepared


def test_distinct_plural_surface_keeps_ordinary_case_choices():
    target, item, exercise, material, _ = nominal("Mann", "Mann", "Männern")
    adapter = CertifiedBank({target.target_id: material})
    prepared, public = adapter.prepare(target, item, exercise)
    assert public.format == "multiple_choice" and len(public.choices) == 4
    assert adapter.preparation_report[item.item_id]["nominal_evidence"]["count"] == 0
    adapter.prepared[item.item_id].validate_for(prepared, public)


def nominative_nominal():
    key, lexicon, answer, _ = all_tasks()["noun_gender"][0]
    target = Target(target_id="nominal", unit=key.target_units[0], constraint=key.tested_constraints[0],
        cells=[lexicon.cell(cid) for cid in key.accepted_cell_ids], required_surface=answer,
        dictionary_manifest_sha256=lexicon.manifest_sha256, topics=["general"],
        content_policy=ContentPolicy(expected_topic="general", field_description="Everyday contexts.",
                                     keyword_anchors=["heute"]))
    item, exercise = construct(target, Candidate(
        sentence=f"Hier wartet heute {answer} freundliche Mann vor meinem Haus.",
        source_kind="curated_fixture", sources=[SOURCE], cluster_id="nominal"), "nominal", 0)
    hosts = [cell(target.unit.lemma_id, "Mann", Morph(pos="NOUN", case="Nom", number="Sing", gender="Masc"), "nom.sing"),
             cell(target.unit.lemma_id, "Männer", Morph(pos="NOUN", case="Nom", number="Plur"), "nom.plur")]
    material = Material(cells=lexicon.cells(target.constraint.lookup_lemma_ids) + hosts,
        manifest_sha256=lexicon.manifest_sha256, licenses=[], enumeration=lexicon._enumeration,
        rules=approved_rules(lexicon))
    return target, item, exercise, material


def test_nominative_adjective_and_safe_source_host_keep_certified_choices():
    target, item, exercise, material = nominative_nominal()
    adapter = CertifiedBank({target.target_id: material})
    prepared, public = adapter.prepare(target, item, exercise)
    assert public.format == "multiple_choice" and len(public.choices) == 3
    evidence = nominal_choice_ambiguities(prepared.answer_key, public, material.cells)
    assert evidence["host_surface"] == "Mann"
    assert evidence["count"] == 0 and not evidence["unknown_reasons"]
    assert evidence["scope"] == "context_independent_nominal_readings"
    adapter.prepared[item.item_id].validate_for(prepared, public)


@pytest.mark.parametrize("suffix", ["Mann.", "freundliche Mann.",
                                    "große freundliche Mann.", "große freundliche alte Mann."])
def test_source_host_can_follow_zero_to_three_adjective_words(suffix):
    _, item, exercise, material = nominative_nominal()
    public = exercise.model_copy(update={"sentence_with_marker": "Hier wartet {gap} " + suffix})
    evidence = nominal_choice_ambiguities(item.answer_key, public, material.cells)
    assert evidence["host_surface"] == "Mann" and not evidence["unknown_reasons"]


@pytest.mark.parametrize("suffix,reason", [
    ("freundliche Frau.", "nominal_host_surface_unavailable"),
    ("freundliche, Mann.", "nominal_host_surface_unavailable"),
    ("große freundliche alte nette Mann.", "nominal_host_surface_unavailable"),
    ("Mann Mann.", "nominal_host_surface_not_unique"),
])
def test_source_host_lookup_requires_one_bounded_uninterrupted_match(suffix, reason):
    _, item, exercise, material = nominative_nominal()
    public = exercise.model_copy(update={"sentence_with_marker": "Hier wartet {gap} " + suffix})
    evidence = nominal_choice_ambiguities(item.answer_key, public, material.cells)
    assert evidence["host_surface"] is None and evidence["unknown_reasons"] == [reason]


@pytest.mark.parametrize("options", [{"include_host": False}, {"include_plural": False}])
def test_missing_source_host_readings_fail_closed(options):
    target, item, exercise, material, _ = nominal(**options)
    adapter = CertifiedBank({target.target_id: material})
    with pytest.raises(ValueError, match="nominal_host_readings_unavailable"):
        adapter.prepare(target, item, exercise)
    assert adapter.preparation_report[item.item_id]["format"] == "rejected"


def test_retrospective_scan_can_use_source_cells_missing_from_old_material():
    target, item, exercise, material, noun_cells = nominal(gated=False, include_host=False)
    prepared, public = CertifiedBank({target.target_id: material}).prepare(target, item, exercise)
    unknown = nominal_choice_ambiguities(prepared.answer_key, public, material.cells)
    assert unknown["unknown_reasons"]
    sourced = nominal_choice_ambiguities(prepared.answer_key, public, material.cells + noun_cells)
    assert sourced["count"] == 1 and not sourced["unknown_reasons"]


def test_ungated_preparation_preserves_existing_nominal_choices():
    target, item, exercise, material, _ = nominal(gated=False, include_host=False)
    choices = build_choices(item.answer_key, material.lexicon())
    adapter = CertifiedBank({target.target_id: material})
    prepared, public = adapter.prepare(target, item, exercise)
    assert public.choices == choices.choices and prepared.answer_key.distractors == choices.distractors
    assert adapter.prepared[item.item_id].certificates == choices.certificates
    assert "nominal_evidence" not in adapter.preparation_report[item.item_id]


def test_compiler_adds_authentic_host_cells_only_to_opt_in_material(source_dictionary):
    config, paths = source_dictionary
    old_targets, old_materials, _ = compile_curriculum(config, paths)
    config.content_policy = ContentPolicy(expected_topic="general", field_description="Everyday contexts.",
                                          keyword_anchors=["heute"])
    targets, materials, _ = compile_curriculum(config, paths)
    old = {t.target_id: t for t in old_targets}
    for target in targets:
        previous = old_materials[target.target_id]
        material = materials[target.target_id]
        assert old[target.target_id].unit == target.unit
        if target.constraint.skill in {"noun_gender", "prep_case"}:
            hosts = [c for c in material.cells if c.morph.pos == "NOUN"]
            assert hosts and all(c.sources and c.coverage == "partial" for c in hosts)
            assert [c for c in material.cells if c.morph.pos != "NOUN"] == previous.cells
            assert not any(c.morph.pos == "NOUN" for c in previous.cells)
            assert material.enumeration == previous.enumeration and material.rules == previous.rules
        else:
            assert material == previous
