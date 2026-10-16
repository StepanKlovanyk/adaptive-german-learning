"""Research check: real normalized forms must resolve to their Kaikki source lines."""
from pathlib import Path

import pytest

from delearn.linguistics.paradigms import round_trip_forms

pytestmark = pytest.mark.real_data
ROOT = Path(__file__).resolve().parents[2]


def test_one_hundred_real_forms_round_trip_to_source_lines():
    database = ROOT / "data/processed/linguistics/lexicon.sqlite"
    source = ROOT / "data/raw/linguistics/kaikki/de-extract.jsonl.gz"
    if not database.is_file() or not source.is_file():
        pytest.skip("frozen Kaikki data or extracted lexicon is absent")
    result = round_trip_forms(database, source, sample_size=100, seed=31415)
    assert result["sample_size"] == 100
    assert result["result"] == "passed"
