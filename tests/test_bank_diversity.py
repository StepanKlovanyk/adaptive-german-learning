"""Source-bound finite variants and unchanged-entry collection quality checks."""
import json
import sqlite3
from types import SimpleNamespace

import pytest

from delearn.api.content import CertifiedBank
from delearn.api.models import BankEntry, Material
from delearn.app_setup import bank_curriculum
from delearn.app_setup.bank_curriculum import FINITE_SUBJECTS, Seed, compile_curriculum
from delearn.app_setup.bank_diversity import diversity_counts, select_diverse_entries
from delearn.diagnosis import approved_rules
from delearn.generation.content import ContentPolicy
from delearn.generation.models import Candidate, Target, construct
from delearn.repro import digest
from tests.diagnosis_cases import SOURCE, all_tasks, cell, verb_cells, PRESENT, PAST
from delearn.domain.contracts import Morph


def _policy():
    return ContentPolicy(expected_topic="general", field_description="Everyday German contexts.",
                         keyword_anchors=["heute"])


def _entry(skill="praesens_form", index=0, *, sentence=None, identity="entry", topic="general", gated=False):
    key, lexicon, answer, _ = all_tasks()[skill][index]
    constraint = key.tested_constraints[0]
    facts = {}
    if constraint.auxiliary_license_id:
        facts["auxiliary"] = constraint.expected_morph.auxiliary
    if constraint.government_rule_id:
        facts["preposition"] = "mit"
    target = Target(target_id=identity, unit=key.target_units[0], constraint=constraint,
        cells=[lexicon.cell(cid) for cid in key.accepted_cell_ids], required_surface=answer,
        dictionary_manifest_sha256=lexicon.manifest_sha256, topics=["general"],
        fixed_argument_facts=facts, content_policy=_policy() if gated else None)
    sentence = sentence or f"Ich {answer} heute mit meiner Schwester gemeinsam zur Schule."
    item, exercise = construct(target, Candidate(sentence=sentence, source_kind="curated_fixture",
        sources=[SOURCE], cluster_id=identity), identity, 0)
    if topic != "general":
        # Selection reads cell membership; linguistic admission is independent of topic labels.
        exercise = exercise.model_copy(update={"topics": [topic]})
    material = Material(cells=lexicon.cells(constraint.lookup_lemma_ids),
        manifest_sha256=lexicon.manifest_sha256, licenses=[], enumeration=lexicon._enumeration,
        rules=approved_rules(lexicon))
    adapter = CertifiedBank({identity: material})
    item, prepared = adapter.prepare(target, item, exercise)
    return BankEntry(item=item, exercise=prepared, material=adapter.prepared[identity]), adapter


def _compile(tmp_path, monkeypatch, seeds, *, missing=None, policy=None):
    dictionary = tmp_path / "dictionary.sqlite"
    sqlite3.connect(dictionary).close()
    auxiliary = all_tasks()["perfekt_aux"][0][1]
    def sourced(db, lemma, pos):
        if pos == "AUX":
            cells = auxiliary.cells([f"de:AUX:{lemma}"])
        elif lemma == "gehen":
            cells = verb_cells("gehen", PRESENT["gehen"], PAST["gehen"])
            cells.append(cell("de:VERB:gehen", "gegangen", Morph(pos="VERB", verb_form="Part"), "part"))
        else:
            return [], set()
        if missing:
            cells = [c for c in cells if (c.morph.person, c.morph.number) != missing]
        return cells, {"sein"} if lemma == "gehen" else set()
    monkeypatch.setattr(bank_curriculum, "source_cells", sourced)
    curriculum = tmp_path / "curriculum.json"
    curriculum.write_text(json.dumps(seeds), encoding="utf-8")
    config = SimpleNamespace(dictionary=SimpleNamespace(database_sha256="a" * 64,
        manifest_sha256="b" * 64), topics=["general"], topic_keywords=[], content_policy=policy)
    return compile_curriculum(config, {"dictionary_database": dictionary, "curriculum": curriculum})


def test_optional_seed_fields_preserve_legacy_serialization_and_identity(tmp_path, monkeypatch):
    raw = {"skill": "perfekt_aux", "lemma": "gehen"}
    assert Seed(**raw).model_dump() == raw
    targets, _, _ = _compile(tmp_path, monkeypatch, [raw])
    target = targets[0]
    assert target.target_id == "curriculum-" + digest(["perfekt_aux", "gehen"])[:24]
    assert target.unit.form_id == "perfekt.aux.v1"
    assert target.unit.form.person is None and target.unit.form.number is None
    assert target.fixed_argument_facts == {"auxiliary": "sein"}


@pytest.mark.parametrize("skill", ["perfekt_aux", "passive_aux", "praesens_form", "praeteritum_strong"])
def test_finite_variants_bind_exact_source_slot_and_fixed_subject(tmp_path, monkeypatch, skill):
    seeds = [{"skill": skill, "lemma": "gehen", "person": p, "number": n, "subject": subject}
             for (p, n), subject in FINITE_SUBJECTS.items()]
    targets, _, report = _compile(tmp_path, monkeypatch, seeds)
    assert len(targets) == 6 and not report["excluded"]
    assert len({t.target_id for t in targets}) == len({t.unit.unit_id for t in targets}) == 6
    for target in targets:
        p, n = target.constraint.expected_morph.person, target.constraint.expected_morph.number
        assert target.fixed_argument_facts["subject"] == FINITE_SUBJECTS[(p, n)]
        assert all((c.morph.person, c.morph.number) == (p, n) for c in target.cells)
        assert target.unit.form_id.endswith(f".p{p}.{n.lower()}.v1")
        assert report["retrieval_hints"][target.target_id]["required_tokens"] == [FINITE_SUBJECTS[(p, n)]]


def test_same_surface_does_not_supply_missing_person_slot(tmp_path, monkeypatch):
    targets, _, report = _compile(tmp_path, monkeypatch, [{"skill": "perfekt_aux", "lemma": "gehen",
        "person": 3, "number": "Plur", "subject": "sie"}], missing=(3, "Plur"))
    assert targets == []
    assert report["excluded"][0]["reason"] == "auxiliary_finite_slot_not_sourced"


@pytest.mark.parametrize("extra", [{"person": 1}, {"person": 1, "number": "Sing", "subject": "wir"}])
def test_partial_or_inconsistent_finite_seed_is_rejected(extra):
    with pytest.raises(ValueError):
        Seed(skill="perfekt_aux", lemma="gehen", **extra)


def test_generation_setting_requires_opt_in_and_retains_slot(tmp_path, monkeypatch):
    seeds = [{"skill": "perfekt_aux", "lemma": "gehen", "generation_setting": "At the library."}]
    with pytest.raises(ValueError, match="explicit content policy"):
        _compile(tmp_path, monkeypatch, seeds)
    targets, _, _ = _compile(tmp_path, monkeypatch, seeds, policy=_policy())
    assert targets[0].content_policy.generation_setting == "At the library."
    assert targets[0].unit.form_id == "perfekt.aux.v1"


def test_opt_in_two_option_mc_becomes_typing_with_consistent_material():
    old, _ = _entry("partizip_ii", sentence="Ich habe heute mit meiner Schwester ein Geschenk gemacht.")
    new, adapter = _entry("partizip_ii", gated=True,
                         sentence="Ich habe heute mit meiner Schwester ein Geschenk gemacht.")
    assert old.exercise.format == "multiple_choice" and len(old.exercise.choices) == 2
    assert new.exercise.format == "type_form" and not new.exercise.choices
    assert not new.item.answer_key.distractors and not new.material.certificates
    assert new.item.answer_key.canonical_sentence == old.item.answer_key.canonical_sentence
    assert new.item.answer_key.accepted_cell_ids == old.item.answer_key.accepted_cell_ids
    new.material.validate_for(new.item, new.exercise)
    assert adapter.preparation_report["entry"]["reason"] == "fewer_than_three_certified_options"
    assert adapter.preparation_report["entry"]["available_certified_options"] == 2
    assert diversity_counts([old])["two_option_multiple_choice"] == 1


def test_opt_in_three_or_four_options_remain_certified():
    entry, _ = _entry("praesens_form", gated=True)
    assert 3 <= len(entry.exercise.choices) <= 4
    assert len(entry.material.certificates) == len(entry.exercise.choices) - 1
    entry.material.validate_for(entry.item, entry.exercise)


def test_visible_adjective_case_cue_downgrades_before_certification_binding():
    sentence = "Ich spreche heute mit dem alten Mann über seine Wohnung."
    legacy, _ = _entry("prep_case", 6, sentence=sentence)
    gated, adapter = _entry("prep_case", 6, sentence=sentence, gated=True)
    assert legacy.exercise.format == "multiple_choice" and len(legacy.exercise.choices) >= 3
    assert gated.exercise.format == "type_form"
    assert adapter.preparation_report["entry"]["reason"] == "visible_adjective_case_cue"
    gated.material.validate_for(gated.item, gated.exercise)


def test_selection_is_stable_preserves_objects_and_reports_all_rejections():
    first, _ = _entry(identity="a")
    duplicate, _ = _entry(identity="b")
    near, _ = _entry(identity="c", sentence="Ich fahre heute mit meiner Schwester gemeinsam zur Schule und Bibliothek.")
    separate, _ = _entry(identity="d", sentence="Morgen fahre ich wegen eines Arzttermins allein in eine andere Stadt.")
    entries = [near, separate, duplicate, first]
    snapshots = {e.item.item_id: e.model_dump_json() for e in entries}
    result = select_diverse_entries(entries, per_field_lemma_cap=8)
    reverse = select_diverse_entries(list(reversed(entries)), per_field_lemma_cap=8)
    assert result == reverse
    assert [e.item.item_id for e in result.entries] == ["a", "d"]
    assert {r["reason"] for r in result.rejections} == {"duplicate_masked_template", "near_duplicate_context"}
    assert all(any(e is source for source in entries) for e in result.entries)
    assert snapshots == {e.item.item_id: e.model_dump_json() for e in entries}
    assert len(result.entries) + len(result.rejections) == len(entries)
    assert result.quotas["cell_deficits"]["general|praesens_form"] == 3
    assert not result.quotas["perfect_sein_satisfied"]


@pytest.mark.parametrize("caps,reason", [({"per_lemma_cap": 1}, "lemma_cap"),
    ({"per_field_lemma_cap": 1}, "field_lemma_cap"), ({"per_cell_cap": 1}, "cell_cap")])
def test_selection_caps_have_explicit_evidence(caps, reason):
    first, _ = _entry(identity="a")
    second, _ = _entry(identity="b", sentence="Morgen fahre ich wegen eines Arzttermins allein in eine andere Stadt.")
    result = select_diverse_entries([first, second], **caps)
    assert len(result.entries) == 1
    assert result.rejections[0]["reason"] == reason
    assert result.rejections[0]["evidence"]["cap"] == 1


def test_collection_counts_report_actual_auxiliary_and_person_quotas():
    perfect, _ = _entry("perfekt_aux", 0, identity="perfect", sentence="Ich bin heute nach dem Unterricht mit meiner Schwester zur Schule gegangen.")
    passive, _ = _entry("passive_aux", 0, identity="passive", sentence="Ich werde heute im Krankenhaus vor meiner langen Reise geimpft.")
    result = select_diverse_entries([perfect, passive], expected_topics=["general", "housing"])
    assert result.counts["perfect_answer_keys"] == {"bin": 1}
    assert result.quotas["perfect_sein_satisfied"]
    assert result.quotas["passive_other_person_satisfied"]
    assert result.quotas["cell_deficits"]["housing|passive_aux"] == 5


def test_preparation_rejects_rebinding_a_validated_opt_in_item():
    entry, adapter = _entry(gated=True)
    target = SimpleNamespace(content_policy=_policy(), target_id="entry")
    item = entry.item.model_copy(update={"status": "ready"})
    with pytest.raises(ValueError, match="before validation"):
        adapter.prepare(target, item, entry.exercise)


def test_corpus_preference_is_opt_in_and_preserves_inputs():
    # Source flags are selector inputs; this fixture does not claim source admission.
    generated, _ = _entry(identity="a-generated")
    corpus, _ = _entry(identity="z-corpus", sentence="Morgen fahre ich wegen eines Arzttermins allein in eine andere Stadt.")
    generated = generated.model_copy(update={"item": generated.item.model_copy(update={"source_kind": "llm"})})
    corpus = corpus.model_copy(update={"item": corpus.item.model_copy(update={"source_kind": "tatoeba"})})
    before = [entry.model_dump_json() for entry in (generated, corpus)]
    ordinary = select_diverse_entries([corpus, generated], per_cell_cap=1)
    preferred = select_diverse_entries([generated, corpus], per_cell_cap=1, prefer_corpus=True)
    assert ordinary.entries == [generated]
    assert preferred.entries == [corpus]
    assert [entry.model_dump_json() for entry in (generated, corpus)] == before
