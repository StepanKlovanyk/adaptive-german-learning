"""Accepted limitations add sensitivity without changing the primary contract."""
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from delearn.data.duolingo import parse_lexeme
from delearn.data.resolution import documented_tag_map
from delearn.repro import ROOT, digest, load_json, sha256


def test_primary_registration_is_unchanged_by_the_sensitivity_addition():
    protocol = load_json(ROOT / "experiments/e1/protocol.json")
    original = {k: v for k, v in protocol.items() if k not in {"additional_sensitivity_analyses", "optimizer_amendments", "reporting_amendments", "computational_amendments"}}
    original["fit"] = {**original["fit"], "initialization": protocol["optimizer_amendments"][0]["replaced_initialization"], "max_iterations": protocol["computational_amendments"][0]["previous_max_iterations"]}
    assert digest(original) == "8cd9111c3caa4cebeda5fc870b2d6da5c487fb105a743a7182aaea7c4fc27962"
    analysis = protocol["additional_sensitivity_analyses"]
    assert len(analysis) == 1 and analysis[0]["registered_by"] == "maintainer"


def test_accepted_findings_are_explicit_and_timestamped():
    findings = load_json(ROOT / "experiments/e1/findings.json")
    assert findings["approved_by"] == "maintainer"
    assert findings["model_claims_status"] == "unblocked"
    assert findings["approved_at"].endswith("Z")
    for finding in findings["findings"]:
        assert finding["approved_by"] == "maintainer"
        assert finding["approved_at"] == findings["approved_at"]


def test_documented_tags_and_unsupported_extensions():
    tags = documented_tag_map()
    parsed = parse_lexeme("authored/lemma<adj><pst><attr><sw><nom><@formal><suff>", tags)
    assert {"degree:pst", "adjective_function:attr", "inflection:sw", "case:nom"} <= set(parsed.known_morph_tags)
    assert parsed.unmapped_tags == ("@formal", "suff")
    no_surface = parse_lexeme("<*sf>/lemma<adj><pst><attr><sw><nom>", tags)
    assert not no_surface.known_morph_tags


@pytest.mark.real_data
def test_tag_revision_matches_pinned_primary_declarations():
    revision = load_json(ROOT / "configs/duolingo-tags-v2.json")
    path = ROOT / "data/tag-sources/apertium-deu.deu.dix"
    if not path.exists():
        pytest.skip("Explicit primary-documentation fetch has not been run")
    assert sha256(path) == revision["source"]["sha256"]
    declarations = {e.attrib["n"]: e.attrib.get("c") for e in ET.parse(path).getroot().find("sdefs")}
    for tag, entry in revision["mappings"].items():
        assert declarations[tag] == entry["description"]
        assert revision["source"]["commit"] in revision["source"]["url"]


def test_exact_byte_attributes_are_present():
    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "* text=auto eol=lf" in attributes
    assert "vendor/** -text" in attributes
    assert "fixtures/manifests/*.json text eol=crlf" in attributes
