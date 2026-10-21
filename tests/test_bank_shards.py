"""Real spawned orchestration with frozen authored bank entries, without services."""

import json
import os
import time
from pathlib import Path

import pytest

from delearn.api.models import BankBundle
from delearn.app_setup import bank_shards
from delearn.app_setup.bank_config import load_build_config
from delearn.repro import ROOT, save_json
from tests.e2e.support import bundle


def _offline_build(config, *, mode, cache):
    """Inject only the build boundary; exercise actual process launch and merge."""
    _, paths = load_build_config(config)
    task = json.loads(paths["runtime_config"].read_text(encoding="utf-8"))
    print("private transport payload must not enter stdout")
    if task.get("fail"):
        raise ValueError("private transport payload must not enter stderr")
    start = time.monotonic_ns()
    marker = paths["bundle"].with_suffix(".started")
    marker.write_text("started", encoding="utf-8")
    if task["barrier"]:
        deadline = time.monotonic() + 15
        while not all((ROOT / value).is_file() for value in task["barrier"]):
            if time.monotonic() >= deadline:
                raise TimeoutError("Offline process barrier failed")
            time.sleep(0.01)
    bank = BankBundle.model_validate_json(paths["dictionary_manifest"].read_text(encoding="utf-8"))
    save_json(paths["bundle"], bank.model_dump(mode="json"))
    return {
        "target_count": len(bank.entries), "bundle": {"entries": len(bank.entries)},
        "generation": {"calls": 0, "unresolved_calls": 0, "corpus_queries": len(bank.entries),
                       "corpus_hits": len(bank.entries), "physical_transport_retries": 0,
                       "schema_repairs": 0, "known_metered_usd": "0",
                       "jobs": [{"status": "ready"} for _ in bank.entries],
                       "conditional_stage_arrivals": {"contract": {"arrivals": len(bank.entries), "pass": len(bank.entries)}}},
        "worker_pid": os.getpid(), "start": start, "end": time.monotonic_ns(),
        "cache": None if cache is None else cache.name,
    }


def _relative(path):
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _plan(tmp_path, name="build", *, barrier=False, empty=False):
    root = tmp_path / name
    root.mkdir()
    bank, _, _ = bundle()
    configs = []
    markers = [_relative(root / f"shard-{index}" / "bank.started") for index in range(2)]
    for index, entry in enumerate(bank.entries[:2]):
        fixture = root / f"fixture-{index}.json"
        save_json(fixture, BankBundle(entries=[] if empty else [entry]).model_dump(mode="json"))
        curriculum = root / f"curriculum-{index}.json"
        save_json(curriculum, [{"lemma": entry.item.answer_key.target_units[0].lemma,
                               "skill": entry.item.target_skill}])
        index_path = root / "corpus.sqlite"
        index_path.touch()
        runtime = root / f"runtime-{index}.json"
        save_json(runtime, {"barrier": markers if barrier else []})
        config = json.loads((ROOT / "configs/app-bank.example.json").read_text(encoding="utf-8"))
        config.update(database=_relative(root / f"shard-{index}" / "app.sqlite"),
                      bundle=_relative(root / f"shard-{index}" / "bank.json"),
                      curriculum=_relative(curriculum), runtime_config=_relative(runtime),
                      topics=["general"])
        config["dictionary"].update(database=_relative(fixture), manifest=_relative(fixture))
        config["corpus"].update(index=_relative(index_path), detailed=_relative(fixture),
                                cc0=_relative(fixture), manifest=_relative(fixture), reservation=_relative(fixture))
        config_path = root / f"config-{index}.json"
        save_json(config_path, config)
        configs.append(_relative(config_path))
    path = root / "plan.json"
    save_json(path, {"shards": configs, "bundle": _relative(root / "merged.json"),
                     "report": _relative(root / "report.json")})
    return path, root


def test_spawned_serial_and_parallel_preserve_entries_and_match_exactly(tmp_path):
    serial_plan, serial = _plan(tmp_path, "serial")
    parallel_plan, parallel = _plan(tmp_path, "parallel", barrier=True)
    first = bank_shards.execute_plan(serial_plan, workers=1, mode="record", cache=serial / "cache", _build=_offline_build)
    second = bank_shards.execute_plan(parallel_plan, workers=2, mode="record", cache=parallel / "cache", _build=_offline_build)
    assert (serial / "merged.json").read_bytes() == (parallel / "merged.json").read_bytes()
    assert first["counts"] == second["counts"]
    assert second["counts"]["entries"] == 2
    assert second["counts"]["conditional_stage_arrivals"]["contract"] == {"arrivals": 2, "pass": 2}
    builds = [row["build"] for row in second["shards"]]
    assert len({row["worker_pid"] for row in builds}) == 2
    assert all(row["worker_pid"] != os.getpid() for row in builds)
    # The two-file barrier proves both were active; Windows can give equal ticks.
    assert max(row["start"] for row in builds) <= min(row["end"] for row in builds)
    assert {row["cache"] for row in builds} == {"shard-000", "shard-001"}
    original, _, _ = bundle()
    merged = BankBundle.model_validate_json((parallel / "merged.json").read_text(encoding="utf-8"))
    assert {row.item.item_id: row.model_dump() for row in merged.entries} == {
        row.item.item_id: row.model_dump() for row in original.entries[:2]}
    assert bank_shards.merge_bundles([BankBundle(entries=list(reversed(merged.entries)))]) == merged
    for index in range(2):
        assert (parallel / f"shard-{index}" / "stdout.log").read_text(encoding="utf-8") == '{"event":"started"}\n{"event":"complete"}\n'
        assert not (parallel / f"shard-{index}" / "stderr.log").read_text(encoding="utf-8")


def test_no_ready_entries_is_a_valid_pending_build_result(tmp_path):
    plan, root = _plan(tmp_path, empty=True)
    result = bank_shards.execute_plan(plan, workers=2, _build=_offline_build)
    assert result["bundle"]["entries"] == 0
    assert BankBundle.model_validate_json((root / "merged.json").read_text(encoding="utf-8")).entries == []


@pytest.mark.parametrize("change,reason", [
    ("duplicate_config", "Duplicate shard config"),
    ("database_collision", "output directories overlap"),
    ("bundle_collision", "one output directory"),
    ("input_collision", "overwrite build inputs"),
    ("combined_collision", "Colliding"),
    ("missing_index", "Prebuild"),
    ("multiple_skills", "exactly one skill"),
    ("outside_config", "repository-relative"),
])
def test_preflight_rejects_unsafe_plan_before_launch(tmp_path, monkeypatch, change, reason):
    plan, root = _plan(tmp_path)
    raw = json.loads(plan.read_text(encoding="utf-8"))
    config_path = root / "config-1.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if change == "duplicate_config":
        raw["shards"][1] = raw["shards"][0]
    elif change == "database_collision":
        config["database"] = _relative(root / "shard-0" / "app.sqlite")
        config["bundle"] = _relative(root / "shard-0" / "other.json")
    elif change == "bundle_collision":
        config["bundle"] = _relative(root / "shard-0" / "bank.json")
    elif change == "input_collision":
        raw["bundle"] = raw["shards"][0]
    elif change == "combined_collision":
        raw["bundle"] = raw["report"]
    elif change == "missing_index":
        config["corpus"]["index"] = _relative(root / "missing.sqlite")
    elif change == "multiple_skills":
        save_json(root / "curriculum-1.json", [{"lemma": "Arzt", "skill": "noun_gender"},
                                               {"lemma": "Arzt", "skill": "prep_case"}])
    elif change == "outside_config":
        raw["shards"][0] = str((root / "config-0.json").resolve())
    save_json(config_path, config)
    save_json(plan, raw)
    monkeypatch.setattr(bank_shards.multiprocessing, "get_context", lambda *args: pytest.fail("Launched before preflight"))
    with pytest.raises(ValueError, match=reason):
        bank_shards.execute_plan(plan, _build=_offline_build)
    assert not (root / "shard-0").exists()


def test_memory_gate_pauses_launch_and_times_out_without_dispatch(tmp_path, monkeypatch):
    plan, root = _plan(tmp_path)
    monkeypatch.setattr(bank_shards.psutil, "virtual_memory", lambda: type("Memory", (), {"available": 0})())
    with pytest.raises(RuntimeError, match="4 GiB"):
        bank_shards.execute_plan(plan, memory_wait_seconds=0.05, _build=_offline_build)
    assert not (root / "shard-0").exists()
    report = json.loads((root / "report.json").read_text(encoding="utf-8"))
    assert all(row["status"] == "not_started" for row in report["shards"])


def test_memory_gate_resumes_when_memory_is_available(tmp_path, monkeypatch):
    plan, root = _plan(tmp_path)
    amounts = iter([0, 0])
    monkeypatch.setattr(bank_shards.psutil, "virtual_memory", lambda: type("Memory", (), {
        "available": next(amounts, bank_shards.MINIMUM_AVAILABLE_BYTES)})())
    assert bank_shards.execute_plan(plan, memory_wait_seconds=1, _build=_offline_build)["status"] == "complete"
    assert (root / "merged.json").is_file()


def test_failed_worker_has_safe_error_report_and_stops_further_launches(tmp_path):
    plan, root = _plan(tmp_path)
    save_json(root / "runtime-0.json", {"fail": True})
    with pytest.raises(RuntimeError, match="shard failed"):
        bank_shards.execute_plan(plan, workers=1, _build=_offline_build)
    report = json.loads((root / "report.json").read_text(encoding="utf-8"))
    assert report["shards"][0]["error_type"] == "ValueError"
    assert report["shards"][1]["status"] == "not_started"
    assert "private transport" not in (root / "report.json").read_text(encoding="utf-8")
    assert (root / "shard-0" / "stderr.log").read_text(encoding="utf-8") == '{"event":"failed"}\n'
    assert not (root / "merged.json").exists()


def test_duplicate_item_revision_is_rejected_and_merge_failure_is_reported(tmp_path):
    plan, root = _plan(tmp_path)
    (root / "fixture-1.json").write_bytes((root / "fixture-0.json").read_bytes())
    with pytest.raises(RuntimeError, match="validation or merge"):
        bank_shards.execute_plan(plan, _build=_offline_build)
    assert json.loads((root / "report.json").read_text(encoding="utf-8"))["status"] == "failed"
    assert not (root / "merged.json").exists()


@pytest.mark.parametrize("workers", [0, 9, True])
def test_worker_bound_is_explicit(workers, tmp_path):
    with pytest.raises(ValueError, match="Workers"):
        bank_shards.execute_plan(tmp_path / "unused.json", workers=workers)
