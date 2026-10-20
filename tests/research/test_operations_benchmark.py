"""Offline checks of operational evidence helpers (TCP runs are explicit)."""
import json

import pytest

from experiments.operations import benchmark

pytestmark = pytest.mark.research


def test_linear_percentiles_retain_support_and_extremes():
    assert benchmark.quantiles([10., 20., 30.]) == {
        "n": 3, "min": 10., "p50": 20., "p95": 29., "max": 30.,
    }


def test_storage_timing_creates_one_durable_sample_per_fixture(tmp_path):
    result = benchmark.storage_trial(tmp_path / "storage", 2)
    assert len(result["samples_ms"]) == result["latency_ms"]["n"] == 2
    assert all(value > 0 for value in result["samples_ms"])


def test_parallel_phase_preserves_all_results_and_wall_time():
    rows, elapsed = benchmark.parallel_phase(lambda value: value * 2, range(8), 4)
    assert rows == list(range(0, 16, 2))
    assert elapsed > 0


@pytest.mark.parametrize("correct", [False, True])
def test_choice_payload_uses_available_option_even_when_typed_error_is_absent(correct):
    public = {"format": "multiple_choice", "options": [
        {"id": "alias-correct", "text": "fahre"},
        {"id": "alias-wrong", "text": "fahren"},
        {"id": "alias-other", "text": "fahrt"},
    ]}
    raw, choice = benchmark.answer_content(public, "fahre", "fuhr", correct)
    assert raw is None
    assert choice == ("alias-correct" if correct else "alias-wrong")
    public["options"].reverse()
    assert benchmark.answer_content(public, "fahre", "fuhr", correct) == (raw, choice)


def test_machine_description_contains_no_user_host_or_local_paths():
    description = benchmark.machine()
    assert {"cpu", "ram_bytes", "os", "python", "sqlite"} <= description.keys()
    assert not {"hostname", "username", "path", "executable"} & description.keys()
    encoded = json.dumps(description)
    assert ":\\\\" not in encoded and "/Users/" not in encoded
