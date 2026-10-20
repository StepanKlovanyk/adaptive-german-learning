"""Integration check against the pinned German spaCy model."""
import pytest

pytestmark = pytest.mark.integration


def test_pinned_german_model_loads_and_emits_morphology():
    import de_core_news_md
    import spacy

    assert de_core_news_md.__version__ == "3.8.0"
    nlp = spacy.load("de_core_news_md")
    doc = nlp("Der Mann liest ein Buch.")
    mann = next(token for token in doc if token.text == "Mann")
    assert mann.pos_ == "NOUN"
    assert mann.morph.get("Case") == ["Nom"]
    assert mann.morph.get("Gender") == ["Masc"]
    assert mann.morph.get("Number") == ["Sing"]


@pytest.mark.parametrize("declaration,particle,expected", [(None, "ab", "pass"), (True, "ab", "pass"), (False, "ab", "abstain"), (True, None, "abstain"), (False, None, "abstain"), (True, "an", "abstain")])
def test_pinned_model_separability_uses_confirmed_particle(declaration, particle, expected):
    from delearn.domain.contracts import Constraint, Morph
    from delearn.generation.checks import SpacyAnalyzer
    from delearn.generation.models import Candidate, Target, construct
    from tests.diagnosis_cases import SOURCE, cell, task

    morph = Morph(pos="VERB", person=3, number="Sing", tense="Pres", mood="Ind", verb_form="Fin", separable=declaration)
    form = cell("de:VERB:abfahren", "fährt", morph, "present")
    constraint = Constraint(
        constraint_id="abfahren-present", skill="praesens_form", kind="paradigm_cell",
        target_lemma_id=form.lemma_id, lookup_lemma_ids=[form.lemma_id],
        assessed_feature_names=["person", "tense"] + (["separable"] if declaration is not None else []),
        expected_cells=[form.cell_id], expected_morph=morph,
        fixed_context_spans=[], construction="present", evidence_sources=[SOURCE],
    )
    key, lexicon = task([form], [form.cell_id], constraint, sentence="Er {gap} heute mit dem Zug nach Berlin ab.")
    target = Target(
        target_id="abfahren-present", unit=key.target_units[0], constraint=constraint, cells=[form],
        required_surface="fährt", dictionary_manifest_sha256=lexicon.manifest_sha256,
        fixed_argument_facts={"subject": "Er", **({"separable_particle": particle} if particle else {})},
    )
    candidate = Candidate(sentence=key.canonical_sentence, source_kind="llm", sources=[], cluster_id="authored", generator_call_id="authored", generator_model="authored")
    item, _ = construct(target, candidate, "abfahren-present", 0)
    key = item.answer_key
    analyzer = SpacyAnalyzer()
    token = next(t for t in analyzer.nlp(key.canonical_sentence) if t.text == "fährt")
    assert token.morph.get("separable") == []
    assert [(t.text, t.dep_) for t in token.children if t.dep_ == "svp"] == [("ab", "svp")]
    result = analyzer(target, key)
    assert result.result == expected, result.model_dump()
