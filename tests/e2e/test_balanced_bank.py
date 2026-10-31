"""The balanced bank on its way to a learner: valid units, a model setup, a new database, an exact replay, and the quota gate on the build profile."""

import itertools
import random
import uuid
from unittest import mock
from importlib.resources import files

import pytest
from fastapi.testclient import TestClient

from delearn.api.http import create_app
from delearn.api.models import BankBundle, PredictorConfig
from delearn.api.service import Application
from delearn.app_setup.bank_balance import QuotaViolation
from delearn.app_setup.bank_bundle import export_bundle
from delearn.app_setup.model import DEFAULT_TEMPERATURE, catalog, setup_model
from delearn.domain.contracts import UnitRef, is_rule_cell
from delearn.experiments.controls import synthetic_recovery
from delearn.learning.dose import load_dose_shares
from delearn.learning.predictor import FrozenHLR
from delearn.repro import config, load_json, save_json
from tests.e2e.support import SECRET, Clock
from tests.e2e.test_stacked_tasks import answers
from tests.unit.test_learning_predictor import artifact

DOSE = files("delearn").joinpath("data/dose-shares.json")


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    path = tmp_path_factory.mktemp("balanced") / "bank.json"
    export_bundle(path, translation=True, lexical=True, balanced=True)
    return path


@pytest.fixture(scope="module")
def installed(tmp_path_factory, exported):
    """A model setup built the way the real one is, from synthetic coefficients (they are not research data)."""
    root = tmp_path_factory.mktemp("setup")
    directory = artifact(root, synthetic_recovery(config()["fit"]))
    raw = load_json(directory / "model.json")
    raw["model_id"] = "hlr_history"
    save_json(directory / "model.json", raw)
    maps = root / "maps.json"
    save_json(maps, {"fits": [{"model": "hlr_history", "method": "temperature", "temperature": DEFAULT_TEMPERATURE, "parameter": 1 / DEFAULT_TEMPERATURE,
                               "optimizer_success": True, "training_users": 1438, "training_rows": 141861}]})
    output = root / "installed"
    setup_model(directory, maps, exported, output, stacked=True, dose_shares_file=DOSE)
    return output


def test_every_unit_of_the_balanced_bank_is_valid_and_encoded(exported):
    bank = BankBundle.model_validate_json(exported.read_text(encoding="utf-8"))
    units = {u.unit_id: u for e in bank.entries for u in (e.item.answer_key.target_units[0], *(s.unit for s in (e.composite.task.slots if e.composite else ())))}
    for unit in units.values():
        UnitRef.model_validate(unit.model_dump())
    rules = [u for u in units.values() if is_rule_cell(u)]
    assert rules and all(u.form_id.endswith(".v1") for u in rules)
    encodings = {e.unit.unit_id for e in catalog(bank, [])}
    assert encodings == set(units)


def test_the_new_setup_loads_with_an_encoding_for_every_unit_of_the_bank(installed, exported):
    cfg = PredictorConfig.model_validate_json((installed / "predictor.json").read_text(encoding="utf-8"))
    assert cfg.learning_policy == "learning_state_v2" and cfg.dose_shares is not None
    predictor = FrozenHLR.load(installed, cfg.encodings, expected_sha256=cfg.model_sha256, calibration=cfg.calibration)
    bank = BankBundle.model_validate_json(exported.read_text(encoding="utf-8"))
    assert {e.unit.unit_id for e in cfg.encodings} >= {e.item.answer_key.target_units[0].unit_id for e in bank.entries}
    assert predictor.artifact_sha256


def play(path, predictor, policy, bank, steps=16):
    """A scripted learner against a new database; returns the exercises served and the replay checks."""
    clock = Clock()
    counter = itertools.count(1)
    # The scheduler breaks ties with a hash of the session id: equal ids make two runs comparable.
    with mock.patch("delearn.api.service.uuid4", lambda: uuid.UUID(int=next(counter))):
        return run(path, predictor, policy, bank, steps, clock)


def run(path, predictor, policy, bank, steps, clock):
    application = Application(path, predictor, clock=clock, policy=policy, dose=load_dose_shares(DOSE))
    application.import_bank(bank)
    client = TestClient(create_app(application, SECRET))
    client.headers["Authorization"] = "Bearer " + SECRET
    by_id = {e.exercise.exercise_id: e for e in bank.entries}
    rng, served = random.Random(5), []
    sid = client.post("/sessions", json={"budget_seconds": 40 * steps}).json()["id"]
    for _ in range(steps):
        response = client.get(f"/sessions/{sid}/next")
        assert response.status_code == 200
        ex = response.json()
        served.append((ex["exercise_id"], ex["type"]))
        body = {"presentation_id": ex["presentation_id"], "exercise_id": ex["exercise_id"], "exercise_revision": ex["revision"],
                "submitted_at_ms": clock.advance(15000), "elapsed_ms": 15000}
        good = rng.random() < .8
        if ex["type"] == "stacked":
            body.update(kind="slots", values=answers(bank, ex, wrong=() if good else (ex["slots"][-1]["slot_id"],)))
        else:
            accepted = by_id[ex["exercise_id"]].item.answer_key.accepted_answers
            options = ex.get("options") or ex.get("choices")
            if not good:
                body.update(kind="dont_know")
            elif options:
                body.update(kind="choice", choice_id=next(o["id"] for o in options if o["text"] in accepted))
            else:
                body.update(kind="text", raw_text=accepted[0])
        result = client.post("/answers", json=body, headers={"Idempotency-Key": ex["presentation_id"]}).json()
        client.post(f"/feedback/{result['answer_id']}/ack", json={"received_at_ms": clock.advance(3000), "elapsed_ms": 18000})
    return served, [client.post("/state/replay").json()["equal"] for _ in range(2)]


def test_a_new_database_imports_the_bank_and_the_decision_log_replays_exactly_twice(tmp_path, installed, exported):
    cfg = PredictorConfig.model_validate_json((installed / "predictor.json").read_text(encoding="utf-8"))
    predictor = FrozenHLR.load(installed, cfg.encodings, expected_sha256=cfg.model_sha256, calibration=cfg.calibration)
    bank = BankBundle.model_validate_json(exported.read_text(encoding="utf-8"))
    first, replays = play(tmp_path / "first.sqlite", predictor, cfg.learning_policy, bank)
    assert replays == [True, True]
    second, _ = play(tmp_path / "second.sqlite", predictor, cfg.learning_policy, bank)
    assert first == second


def test_the_build_profile_refuses_a_bank_that_breaks_a_quota(tmp_path, monkeypatch):
    from delearn.app_setup import bank_bundle

    def broken(entries, **kwargs):
        raise QuotaViolation([])

    monkeypatch.setattr("delearn.app_setup.bank_balance.gate", broken)
    with pytest.raises(QuotaViolation):
        bank_bundle.export_bundle(tmp_path / "out.json", translation=True, lexical=True, balanced=True)
    assert not (tmp_path / "out.json").exists()


def test_the_profile_needs_the_translation_and_lexical_banks(tmp_path):
    with pytest.raises(ValueError, match="balanced bank"):
        export_bundle(tmp_path / "out.json", balanced=True)
