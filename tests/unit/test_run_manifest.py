"""Serialization, immutability and adversarial artifact checks."""
import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

import delearn.repro as repro

pytestmark = pytest.mark.unit


@pytest.fixture
def isolated_root(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/e1.yaml").write_text("seeds: {split: 1729, bootstrap: 860281}\nnetwork_enabled: false\n")
    (tmp_path / "experiments/e1").mkdir(parents=True)
    (tmp_path / "experiments/e1/protocol.json").write_text('{"registered": true}\n')
    (tmp_path / "uv.lock").write_text("handcrafted lock fixture\n")
    (tmp_path / "fixture.txt").write_text("authored test content\n")
    monkeypatch.setattr(repro, "ROOT", tmp_path)
    monkeypatch.setattr(repro, "source_inventory", lambda: {"fixture.txt": repro.sha256(tmp_path / "fixture.txt")})
    return tmp_path


def test_hash_is_canonical_and_config_sensitive():
    a = {"seed": 1729, "nested": {"value": 0.1, "language": "de"}}
    assert repro.digest(a) == repro.digest(yaml.safe_load(yaml.safe_dump(a)))
    assert repro.digest(a) == repro.digest(json.loads(json.dumps(a)))
    assert repro.digest(a) == repro.digest(dict(reversed(list(a.items()))))
    assert repro.digest(a) != repro.digest({**a, "seed": 1730})
    assert repro.derive_seed(1729, "train") == repro.derive_seed(1729, "train")
    assert repro.derive_seed(1729, "train") != repro.derive_seed(1729, "test")


def test_run_serialization_and_immutable_directory(isolated_root):
    with repro.Run("authored", "bootstrap", ["dlab", "doctor", "--offline"]) as run:
        run.log("authored output")
    result = repro.verify_run(run.path)
    assert result.seeds == {"split": 1729, "bootstrap": 860281}
    assert result.config_hash == repro.digest(repro.config())
    assert result.code_commit is None or len(result.code_commit) == 40
    with pytest.raises(FileExistsError):
        repro.Run("authored", "bootstrap", [])
    with pytest.raises(ValueError):
        repro.Run("../escape", "bootstrap", [])


@pytest.mark.parametrize("mutation", ["output", "source", "lock", "config", "extra_file"])
def test_verifier_detects_changed_evidence(isolated_root, mutation):
    with repro.Run("authored", "bootstrap", []) as run:
        run.log("original")
    if mutation == "output":
        (run.path / "stdout.log").write_text("altered")
    elif mutation == "source":
        (isolated_root / "fixture.txt").write_text("changed source")
    elif mutation == "lock":
        (isolated_root / "uv.lock").write_text("changed lock")
    elif mutation == "config":
        (run.path / "config.resolved.yaml").write_text("seeds: {}")
    else:
        (run.path / "unexpected.txt").write_text("not recorded")
    with pytest.raises(ValueError):
        repro.verify_run(run.path)


def test_failure_record_does_not_swallow_exception(isolated_root):
    with pytest.raises(ValueError):
        with repro.Run("failed", "bootstrap", []) as run:
            raise ValueError("handcrafted failure")
    m = repro.RunManifest.model_validate(repro.load_json(run.path / "manifest.json"))
    assert m.exit_code == 1 and m.status == "failed"
    assert (run.path / "stderr.log").read_text() == "ValueError"
    with pytest.raises(ValueError, match="did not complete"):
        repro.verify_run(run.path)
    assert repro.verify_run(run.path, allow_failed=True).status == "failed"


def test_blocked_fit_verification_saves_diagnostics_and_still_exits_nonzero(isolated_root, monkeypatch):
    import sys
    import delearn.cli as cli
    import delearn.experiments.runtime as runtime
    import delearn.experiments.verification as verification
    monkeypatch.setattr(cli, "ROOT", isolated_root)
    monkeypatch.setattr(runtime, "configure_threads", lambda: None)
    monkeypatch.setattr(verification, "verify_fit", lambda path: {"status": "blocked_nonconvergence", "ready_for_test_scoring": False})
    monkeypatch.setattr(sys, "argv", ["dlab", "verify", "e1-fit", "--run", "authored-blocked"])
    with pytest.raises(RuntimeError, match="nonconvergence"):
        cli.main()
    evidence = list((isolated_root / "runs").glob("authored-blocked-verify-*"))
    assert len(evidence) == 1
    assert repro.load_json(evidence[0] / "verification.json")["status"] == "blocked_nonconvergence"
    assert repro.load_json(evidence[0] / "manifest.json")["exit_code"] == 1


def test_manifest_rejects_extra_fields(isolated_root):
    with repro.Run("authored", "bootstrap", []) as run:
        pass
    data = repro.load_json(run.path / "manifest.json")
    data["surprise"] = True
    with pytest.raises(ValidationError):
        repro.RunManifest.model_validate(data)
