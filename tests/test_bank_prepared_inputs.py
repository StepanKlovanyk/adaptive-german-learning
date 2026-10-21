"""Parent-verified immutable build inputs without services or large resources."""

import bz2
import json
import pickle
from collections import Counter
from pathlib import Path

import pytest

from delearn.app_setup import bank_build, bank_shards
from delearn.app_setup.bank_config import load_build_config
from delearn.repro import ROOT, digest, save_json, sha256
from tests.test_bank_shards import _offline_build, _plan


def _configs(root, count=2):
    root.mkdir()
    dictionary = root / "dictionary.sqlite"
    dictionary.write_bytes(b"dictionary")
    dictionary_manifest = root / "dictionary.json"
    save_json(dictionary_manifest, {})
    sentence = "Anna arbeitet heute mit dem Kind in der Schule."
    detailed = root / "detailed.tsv.bz2"
    with bz2.open(detailed, "wt", encoding="utf-8") as stream:
        stream.write(f"1\tdeu\t{sentence}\tauthor\t\t\n")
        stream.write("2\tdeu\tHeute lernt Anna in der Schule neue Wörter.\tauthor\t\t\n")
    cc0 = root / "cc0.tsv.bz2"
    with bz2.open(cc0, "wt", encoding="utf-8") as stream:
        stream.write("2\n")
    manifest = root / "corpus.json"
    save_json(manifest, {"dataset": "tatoeba", "upstream_release": "test-release",
                         "provenance": {"artifacts": [
                             {"path": path.name, "sha256": sha256(path)}
                             for path in (detailed, cc0)]}})
    reservation = root / "reservation.jsonl"
    reservation.write_text(json.dumps({"cluster_id": "selected", "source_record_id": "1",
                                       "normalized_sentence_sha256": digest(sentence)}) + "\n",
                           encoding="utf-8")
    runtime, curriculum = root / "runtime.json", root / "curriculum.json"
    save_json(runtime, {})
    save_json(curriculum, [{"lemma": "Kind", "skill": "noun_gender"}])
    paths = []
    for index in range(count):
        path = root / f"config-{index}.json"
        save_json(path, {
            "cohort": f"build-{index}", "database": str(root / f"app-{index}.sqlite"),
            "bundle": str(root / f"bank-{index}.json"), "runtime_config": str(runtime),
            "curriculum": str(curriculum), "topics": ["general"],
            "dictionary": {"database": str(dictionary), "database_sha256": sha256(dictionary),
                           "manifest": str(dictionary_manifest),
                           "manifest_sha256": sha256(dictionary_manifest)},
            "corpus": {"index": str(root / "index.sqlite"), "detailed": str(detailed),
                       "detailed_sha256": sha256(detailed), "cc0": str(cc0),
                       "cc0_sha256": sha256(cc0), "manifest": str(manifest),
                       "manifest_sha256": sha256(manifest), "release": "test-release",
                       "reservation": str(reservation)},
        })
        paths.append(path)
    return paths


def test_shared_resources_are_verified_once_and_snapshot_survives_spawn_serialization(tmp_path, monkeypatch):
    configs = _configs(tmp_path / "inputs")
    calls = Counter()
    for name in ("_verify_inputs", "expand_reservation", "_build_or_check_index"):
        original = getattr(bank_build, name)

        def counted(*args, _name=name, _original=original, **kwargs):
            calls[_name] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(bank_build, name, counted)
    prepared = bank_build.prepare_build_inputs(configs)
    first = prepared[configs[0].resolve()]
    assert first is prepared[configs[1].resolve()]
    assert calls == {name: 1 for name in calls}
    assert len(calls) == 3
    for path in configs:
        config, paths = load_build_config(path)
        pinned, reserved, reservation, index = bank_build._use_prepared_inputs(
            pickle.loads(pickle.dumps(first)), config, paths)
        assert pinned["corpus_detailed_sha256"] == config.corpus.detailed_sha256
        assert reserved == {"1"}
        assert reservation["expanded_reserved_ids"] == 1
        assert index["counts"]["indexed"] == 1
        reserved.add("unshared")
        pinned.clear()
    assert first.reserved_ids == frozenset({"1"})
    assert calls == {name: 1 for name in calls}


@pytest.mark.parametrize("change", ["path", "pin"])
def test_distinct_resource_paths_or_pins_do_not_share_validation(tmp_path, change):
    configs = _configs(tmp_path / "inputs")
    raw = json.loads(configs[1].read_text(encoding="utf-8"))
    if change == "path":
        original = Path(raw["dictionary"]["database"])
        replacement = original.with_name("other.sqlite")
        replacement.write_bytes(original.read_bytes())
        raw["dictionary"]["database"] = str(replacement)
        save_json(configs[1], raw)
        prepared = bank_build.prepare_build_inputs(configs)
        assert prepared[configs[0].resolve()] is not prepared[configs[1].resolve()]
    else:
        raw["dictionary"]["database_sha256"] = "a" * 64
        save_json(configs[1], raw)
        with pytest.raises(ValueError, match="Dictionary database hash mismatch"):
            bank_build.prepare_build_inputs(configs)


@pytest.mark.parametrize("resource", [
    "build_config", "dictionary_database", "dictionary_manifest", "corpus_detailed",
    "corpus_cc0", "corpus_manifest", "reservation", "corpus_index", "runtime_config", "curriculum",
])
def test_child_rejects_any_changed_input(tmp_path, resource):
    configs = _configs(tmp_path / "inputs", count=1)
    prepared = bank_build.prepare_build_inputs(configs)[configs[0].resolve()]
    config, paths = load_build_config(configs[0])
    with paths[resource].open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="Prepared input file changed"):
        bank_build._use_prepared_inputs(prepared, config, paths)


def test_unprepared_config_and_changed_resolved_paths_are_rejected(tmp_path):
    configs = _configs(tmp_path / "inputs", count=3)
    prepared = bank_build.prepare_build_inputs(configs[:2])[configs[0].resolve()]
    config, paths = load_build_config(configs[2])
    with pytest.raises(ValueError, match="not included"):
        bank_build._use_prepared_inputs(prepared, config, paths)
    config, paths = load_build_config(configs[0])
    with pytest.raises(ValueError, match="config paths changed"):
        bank_build._use_prepared_inputs(prepared, config, {**paths, "runtime_config": configs[1]})
    changed = config.model_copy(update={"dictionary": config.dictionary.model_copy(
        update={"database_sha256": "a" * 64})})
    with pytest.raises(ValueError, match="group mismatch"):
        bank_build._use_prepared_inputs(prepared, changed, paths)


def test_full_config_hash_is_checked_even_when_file_identity_is_unchanged(tmp_path, monkeypatch):
    configs = _configs(tmp_path / "inputs", count=1)
    prepared = bank_build.prepare_build_inputs(configs)[configs[0].resolve()]
    raw = json.loads(configs[0].read_text(encoding="utf-8"))
    raw["cohort"] = "changed-cohort"
    save_json(configs[0], raw)
    config, paths = load_build_config(configs[0])
    monkeypatch.setattr(bank_build._InputFile, "check", lambda self: None)
    with pytest.raises(ValueError, match="config hash mismatch"):
        bank_build._use_prepared_inputs(prepared, config, paths)


@pytest.mark.parametrize("resource", ["dictionary_database", "corpus_index"])
def test_mutation_during_parent_verification_is_rejected(tmp_path, monkeypatch, resource):
    configs = _configs(tmp_path / "inputs", count=1)
    bank_build.prepare_build_inputs(configs)
    original = bank_build._build_or_check_index

    def mutate(config, paths, reserved):
        result = original(config, paths, reserved)
        with paths[resource].open("ab") as stream:
            stream.write(b" ")
        return result

    monkeypatch.setattr(bank_build, "_build_or_check_index", mutate)
    with pytest.raises(ValueError, match="Prepared input file changed"):
        bank_build.prepare_build_inputs(configs)


def test_ordinary_build_without_snapshot_keeps_full_verification(tmp_path, monkeypatch):
    configs = _configs(tmp_path / "inputs", count=1)

    def verify(config, paths):
        raise RuntimeError("full-verification-called")

    monkeypatch.setattr(bank_build, "_verify_inputs", verify)
    with pytest.raises(RuntimeError, match="full-verification-called"):
        bank_build.execute_build(configs[0])


@pytest.mark.parametrize("duplicate", [False, True])
def test_shards_compare_full_seed_identity_including_finite_slot(tmp_path, duplicate):
    plan, root = _plan(tmp_path)
    first = {"lemma": "lernen", "skill": "praesens_form", "person": 1,
             "number": "Sing", "subject": "ich"}
    second = first if duplicate else {**first, "person": 2, "subject": "du"}
    save_json(root / "curriculum-0.json", [first, second])
    model = bank_shards.ShardPlan.model_validate_json(plan.read_text(encoding="utf-8"))
    if duplicate:
        with pytest.raises(ValueError, match="Duplicate curriculum seed"):
            bank_shards._prepare(model, None)
    else:
        assert len(bank_shards._prepare(model, None)[0]) == 2


def test_ordinary_shard_runner_passes_only_parent_prepared_snapshot(tmp_path, monkeypatch):
    plan, root = _plan(tmp_path)
    prepared = {}
    calls = []

    def prepare(configs):
        calls.append(tuple(configs))
        prepared.update({path.resolve(): object() for path in configs})
        return prepared

    def build(config, *, mode, cache, _prepared):
        assert _prepared is prepared[config.resolve()]
        return _offline_build(config, mode=mode, cache=cache)

    class Process:
        def __init__(self, *, target, args):
            self.target, self.args, self.exitcode = target, args, None

        def start(self):
            self.target(*self.args)
            self.exitcode = 0

        def is_alive(self):
            return False

        def join(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(bank_build, "prepare_build_inputs", prepare)
    monkeypatch.setattr(bank_build, "execute_build", build)
    monkeypatch.setattr(bank_shards.multiprocessing, "get_context", lambda _: type("Context", (), {"Process": Process}))
    monkeypatch.setattr(bank_shards.psutil, "virtual_memory", lambda: type("Memory", (), {"available": bank_shards.MINIMUM_AVAILABLE_BYTES})())
    assert bank_shards.execute_plan(plan)["status"] == "complete"
    assert calls == [tuple(ROOT / value for value in json.loads(plan.read_text(encoding="utf-8"))["shards"])]
    assert (root / "merged.json").is_file()
