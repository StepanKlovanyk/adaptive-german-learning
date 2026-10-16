"""Offline evidence-bearing checks; real records are read only from ignored data."""
import csv
import gzip
import itertools
import socket
import subprocess

import pytest

from delearn.data.duolingo import COLUMNS, numeric_reasons, parse_lexeme, source_tag_map
from delearn.data.fetch import REFERENCE_FILES
from delearn.repro import ROOT, load_json, sha256, source_inventory
from delearn.verify import public_scan


def test_default_tests_cannot_open_network():
    with pytest.raises(AssertionError, match="Network access"):
        socket.create_connection(("example.com", 443))
    with pytest.raises(AssertionError, match="Network access"):
        socket.socket().connect(("127.0.0.1", 1))
    with pytest.raises(AssertionError, match="Network access"):
        subprocess.run(["curl", "https://example.com"])


@pytest.mark.research
def test_registration_freezes_model_matrix_and_decision_rule():
    protocol = load_json(ROOT / "experiments/e1/protocol.json")
    assert protocol["primary_contrast"]["metric"] == "user_macro_log_loss"
    assert protocol["primary_contrast"]["difference"] == "hlr_history - hlr_lex"
    assert len(protocol["models"]) == 8
    assert set(protocol["decision_rule"]) == {"A_invalid", "guardrail", "B_positive", "C_valid_null", "D_stop"}
    assert protocol["fit"]["lambda_grid"] == [1e-6, 1e-4, 1e-2, 1]
    assert protocol["bootstrap"]["unit"] == "held-out user"
    assert protocol["bootstrap"]["seed"] == 860281
    assert set(protocol["freeze_contract"]["required_before_first_test_score"]) >= {"data", "reference_code", "features", "split", "environment", "fitted_models"}


@pytest.mark.real_data
def test_real_resource_header_and_sampled_rows():
    recipe = load_json(ROOT / "fixtures/manifests/duolingo.json")
    path = ROOT / recipe["path"]
    if not path.exists():
        pytest.skip("Frozen local resource absent; run explicit resource acquisition")
    assert path.stat().st_size == recipe["bytes"]
    tags = source_tag_map(ROOT / "vendor/hlr_reference/lexeme_reference.txt")
    wildcard = no_surface = False
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames) == COLUMNS
        for row in itertools.islice(reader, 2000):
            typed = {**row, **{k: int(row[k]) for k in ("timestamp", "delta", "history_seen", "history_correct", "session_seen", "session_correct")}, "p_recall": float(row["p_recall"])}
            assert not numeric_reasons(typed)
            parsed = parse_lexeme(row["lexeme_string"], tags)
            wildcard |= bool(parsed.wildcard_tags)
            no_surface |= parsed.surface is None and parsed.status == "parsed"
            if parsed.surface is None:
                assert parsed.known_morph_tags == ()
    assert wildcard and no_surface


@pytest.mark.research
def test_reference_is_exact_licensed_source_not_an_imported_port():
    recipe = load_json(ROOT / "fixtures/manifests/hlr_reference.json")
    assert len(recipe["commit"]) == 40
    assert recipe["license"] == "MIT"
    for name in REFERENCE_FILES:
        path = ROOT / "vendor/hlr_reference" / name
        assert sha256(path) == recipe["files"][name]["sha256"]
    assert "Permission is hereby granted" in (ROOT / "vendor/hlr_reference/LICENSE.md").read_text()


def test_public_candidate_files_contain_no_datasets_or_credentials():
    assert public_scan()["findings"] == []
    inventory = source_inventory()
    assert "src/delearn/data/audit.py" in inventory
    assert "src/delearn/data/duolingo.py" in inventory
    assert "src/delearn/data/fetch.py" in inventory
    assert not any(name.startswith(("data/", "runs/")) for name in inventory)
