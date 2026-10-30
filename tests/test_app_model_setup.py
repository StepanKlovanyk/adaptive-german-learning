"""Network-free local setup controls; synthetic coefficients are not research data."""

import json

import pytest

from delearn.api.models import PredictorConfig
from delearn.app_setup.model import DEFAULT_TEMPERATURE, catalog, setup_model
from delearn.experiments.controls import synthetic_recovery
from delearn.learning.predictor import FrozenHLR
from delearn.repro import config, load_json, save_json, sha256
from tests.e2e.support import bundle
from tests.unit.test_learning_predictor import artifact


@pytest.fixture(scope="module")
def fitted():
    return synthetic_recovery(config()["fit"])


@pytest.fixture
def inputs(tmp_path, fitted):
    directory = artifact(tmp_path, fitted)
    raw = load_json(directory / "model.json")
    raw["model_id"] = "hlr_history"
    save_json(directory / "model.json", raw)
    bank = tmp_path / "bank.json"
    bank.write_text(bundle()[0].model_dump_json(), encoding="utf-8")
    maps = tmp_path / "maps.json"
    save_json(
        maps,
        {
            "fits": [
                {
                    "model": "hlr_history",
                    "method": "temperature",
                    "temperature": DEFAULT_TEMPERATURE,
                    "parameter": 1 / DEFAULT_TEMPERATURE,
                    "optimizer_success": True,
                    "training_users": 1438,
                    "training_rows": 141861,
                }
            ]
        },
    )
    return directory, maps, bank


def test_setup_copies_and_loads_frozen_model_and_map(tmp_path, inputs):
    directory, maps, bank = inputs
    output = tmp_path / "installed"
    result = setup_model(directory, maps, bank, output)
    cfg = PredictorConfig.model_validate_json((output / "predictor.json").read_text())
    predictor = FrozenHLR.load(
        output,
        cfg.encodings,
        expected_sha256=cfg.model_sha256,
        calibration=cfg.calibration,
    )
    assert result["predictor_artifact_sha256"] == predictor.artifact_sha256
    assert result["calibrators_sha256"] == sha256(maps)
    assert result["units"] == 6  # seven fixture skills share six units: article gender and case drills use different forms
    assert cfg.calibration.parameter == DEFAULT_TEMPERATURE
    assert load_json(output / "setup.json") == result
    assert all(
        sha256(output / name) == value for name, value in result["model_files"].items()
    )
    with pytest.raises(ValueError, match="overwrite"):
        setup_model(directory, maps, bank, output)


@pytest.mark.parametrize("changed", ["coefficients.npy", "feature_indices.npy"])
def test_setup_rejects_changed_model_without_publishing(tmp_path, inputs, changed):
    directory, maps, bank = inputs
    (directory / changed).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="hash mismatch"):
        setup_model(directory, maps, bank, tmp_path / "installed")
    assert not (tmp_path / "installed").exists()


@pytest.mark.parametrize(
    "invalid", ["temperature", "optimizer_success", "duplicate", "training_users"]
)
def test_setup_rejects_wrong_or_unaccepted_map(tmp_path, inputs, invalid):
    directory, maps, bank = inputs
    raw = load_json(maps)
    if invalid == "duplicate":
        raw["fits"].append(raw["fits"][0].copy())
    else:
        raw["fits"][0][invalid] = False if invalid == "optimizer_success" else 1.0
    save_json(maps, raw)
    with pytest.raises(ValueError, match="[Mm]ap|default"):
        setup_model(directory, maps, bank, tmp_path / "installed")


def test_setup_records_equivalent_source_and_product_float(tmp_path, inputs):
    directory, maps, bank = inputs
    raw = load_json(maps)
    raw["fits"][0]["temperature"] = 2.503054844877511
    save_json(maps, raw)
    result = setup_model(directory, maps, bank, tmp_path / "installed")
    assert result["temperature"] == DEFAULT_TEMPERATURE
    assert result["artifact_temperature"] == 2.503054844877511
    assert float("2.503054844877511") == DEFAULT_TEMPERATURE


def test_catalog_only_maps_supported_assessed_tags():
    bank = bundle()[0]
    values = catalog(
        bank, ["morph_history_success|gender:m", "morph_history_success|person:p3"]
    )
    assert all(v.lexeme_key is None and v.model_lemma_id is None for v in values)
    assert all(set(v.tags.values()) <= {"gender:m", "person:p3"} for v in values)
    # This fixture deliberately has unknown unit slots: do not guess even from
    # the context-specific constraint values.
    assert all(not v.tags for v in values)
    from delearn.app_setup.model import TAG_VALUES

    assert TAG_VALUES["gender"]["Masc"] == "gender:m"


def test_setup_model_cli_is_network_free(tmp_path, inputs, monkeypatch, capsys):
    from delearn.cli import main

    directory, maps, bank = inputs
    monkeypatch.setattr(
        "sys.argv",
        [
            "dlab",
            "app",
            "setup-model",
            "--model-dir",
            str(directory),
            "--calibrators",
            str(maps),
            "--bank",
            str(bank),
            "--output",
            str(tmp_path / "installed"),
        ],
    )
    main()
    assert json.loads(capsys.readouterr().out)["model_id"] == "hlr_history"
