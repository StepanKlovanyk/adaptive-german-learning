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
