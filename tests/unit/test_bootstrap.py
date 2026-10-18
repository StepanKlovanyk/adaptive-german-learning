"""Current setup and the explicit historical environment gate are distinct."""

import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

import delearn.cli as cli
import delearn.repro as repro
import delearn.verify as verify
from delearn.experiments import evaluation_provenance

pytestmark = pytest.mark.unit


def collector(path):
    messages = []
    return SimpleNamespace(path=path, log=messages.append), messages


def test_current_checkout_bootstrap_reports_both_locks_without_historical_gate(tmp_path):
    run, messages = collector(tmp_path)
    verify.bootstrap(run)
    result = repro.load_json(tmp_path / "checks.json")
    assert result["contract"] == "current_checkout"
    assert result["historical_environment"] == "not_checked"
    assert result["model_execution"] == "not_run"
    locks = result["resource_environment"]["uv_lock_sha256"]
    assert locks["current"] == repro.sha256(repro.ROOT / "uv.lock")
    assert locks["historical"] == repro.load_json(repro.ROOT / "experiments/e1/protocol.json")["frozen_resources"]["uv_lock_sha256"]
    assert locks["current"] != locks["historical"]
    assert messages


@pytest.fixture
def historical_environment(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    cfg = repro.config()
    names = ["configs/e1.yaml", "experiments/e1/protocol.json", cfg["data"]["manifest"], cfg["reference"]["manifest"]]
    for name in names:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repro.ROOT / name, target)
    (root / "uv.lock").write_text("authored historical lock\n", encoding="utf-8")
    protocol = repro.load_json(root / "experiments/e1/protocol.json")
    protocol["frozen_resources"]["uv_lock_sha256"] = repro.sha256(root / "uv.lock")
    repro.save_json(root / "experiments/e1/protocol.json", protocol)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "-c", "core.autocrlf=false", "add", *names, "uv.lock"], check=True)
    subprocess.run(["git", "-C", str(root), "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "test: author environment fixture"], check=True)
    for module in (verify, repro, evaluation_provenance, cli):
        monkeypatch.setattr(module, "ROOT", root)
    return root, cfg


def test_historical_environment_authenticates_matching_snapshot(historical_environment, tmp_path):
    run, messages = collector(tmp_path / "evidence")
    result = verify.verify_e1_environment(run, "HEAD")
    assert result["status"] == "passed"
    assert len(result["authenticated_snapshot_commit"]) == 40
    assert all(pair["current"] == pair["historical"] for pair in result["resource_environment"].values())
    assert messages


@pytest.mark.parametrize("changed", ["uv.lock", "data", "reference", "protocol", "source"])
def test_historical_environment_rejects_mutation_and_keeps_hash_evidence(historical_environment, tmp_path, changed):
    root, cfg = historical_environment
    source = "HEAD"
    if changed == "source":
        source = "missing-snapshot"
    else:
        path = root / (cfg[changed]["manifest"] if changed in {"data", "reference"} else "experiments/e1/protocol.json" if changed == "protocol" else changed)
        path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    run, messages = collector(tmp_path / "evidence")
    with pytest.raises((ValueError, subprocess.CalledProcessError)) as error:
        verify.verify_e1_environment(run, source)
    result = repro.load_json(run.path / "checks.json")
    assert result["status"] == "failed"
    for pair in result["resource_environment"].values():
        assert set(pair) == {"current", "historical"}
    if changed in {"uv.lock", "data", "reference"}:
        name = {"uv.lock": "uv_lock_sha256", "data": "dataset_recipe_sha256", "reference": "reference_recipe_sha256"}[changed]
        pair = result["resource_environment"][name]
        assert pair["current"] != pair["historical"]
        assert all(value in str(error.value) and value in messages[0] for value in pair.values())
    assert messages


def test_historical_cli_requires_source(historical_environment, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["dlab", "verify", "e1-environment", "--run", "environment"])
    with pytest.raises(ValueError, match="requires --source"):
        cli.main()


def test_historical_cli_records_success(historical_environment, monkeypatch):
    root, _ = historical_environment
    monkeypatch.setattr(sys, "argv", ["dlab", "verify", "e1-environment", "--source", "HEAD", "--run", "environment"])
    cli.main()
    result = repro.load_json(root / "runs/environment/checks.json")
    assert result["status"] == "passed"
    assert repro.load_json(root / "runs/environment/manifest.json")["exit_code"] == 0
