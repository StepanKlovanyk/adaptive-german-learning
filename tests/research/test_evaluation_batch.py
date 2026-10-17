"""Offline integration coverage for frozen multi-cohort evaluation batches."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl
import pytest

import delearn.evaluation.cli as evaluation_cli
import delearn.evaluation.transport as evaluation_transport
from delearn.evaluation.adapters import prepare as prepare_item
from delearn.evaluation.batch import ledger_anchor, owner_lock, prepare as prepare_batch
from delearn.evaluation.io import publish_json, verify_artifacts
from delearn.evaluation.transport import Budget, FixtureTransport, prompt
from delearn.generation.models import CheckResult
from delearn.repro import digest, save_json, sha256
from tests.integration.test_diagnosis_validation_runner import development_fixture, save_gold
from tests.research.test_evaluation_transport import response, route


def _forbid_live_transport(monkeypatch):
    monkeypatch.setattr(
        evaluation_transport.HTTPTransport,
        "__call__",
        lambda *args, **kwargs: pytest.fail("Authored batch tests must not use HTTP"),
    )


def _batch_args(command, plan, out, *, resume=False, estimate_only=False):
    parser = argparse.ArgumentParser()
    evaluation_cli.register(parser.add_subparsers(dest="command", required=True))
    values = [command, "batch", "--plan", str(plan), "--out", str(out)]
    if resume:
        values.append("--resume")
    if estimate_only:
        values.append("--estimate-only")
    return parser.parse_args(values)


def _authored_cohort(root, name, source_items, source_gold, resources):
    cohort_root = root / name
    data = cohort_root / "data"
    inputs = data / "inputs"
    inputs.mkdir(parents=True)
    gold_by_id = {row.example_id: row for row in source_gold}
    items = []
    gold = []
    for source_item in source_items[:2]:
        example_id = f"{name}-{source_item.example_id}"
        item = source_item.model_copy(update={"example_id": example_id})
        row = gold_by_id[source_item.example_id].model_copy(
            update={"example_id": example_id, "cluster": f"{name}-{gold_by_id[source_item.example_id].cluster}"}
        )
        items.append(item)
        gold.append(row)

    input_path = inputs / "development.jsonl"
    input_path.write_text("\n".join(item.model_dump_json() for item in items) + "\n", encoding="utf8")
    manifest_path = data / "development_manifest.json"
    save_json(manifest_path, {"split": "development", "example_ids": [item.example_id for item in items]})
    save_json(
        data / "sealed_manifest.json",
        {
            "reviewer_status": "authored_fixture",
            "source_commit": "authored_fixture",
            "artifacts": [
                {
                    "name": path.relative_to(data).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
                for path in (input_path, manifest_path)
            ],
        },
    )

    resources_path = cohort_root / "resources.json"
    save_json(resources_path, resources.model_dump(mode="json"))
    gold_path = cohort_root / "development-gold.jsonl"
    save_gold(gold_path, gold)
    fixture_dir = cohort_root / "llm-fixtures"
    fixture_dir.mkdir()
    return {
        "name": name,
        "items": items,
        "gold_rows": gold,
        "data": data,
        "resources": resources_path,
        "gold": gold_path,
        "fixture_dir": fixture_dir,
        "resources_object": resources,
    }


def _write_llm_fixtures(cohort, frozen_route, component, items=None):
    selected = items if items is not None else cohort["items"]
    for item in selected:
        text, _ = prompt(component, item)
        payload = frozen_route.payload(text)
        if component == "diagnosis_baseline":
            content = {
                "outcome": "unknown",
                "violated_skills": [],
                "task_compatibility": "undetermined",
                "grammaticality": "undetermined",
                "reason": "Authored offline response",
            }
        else:
            content = {
                "grammaticality": "valid",
                "task_fit": "valid",
                "key_unique": "yes",
                "reason_codes": [],
                "note": "Authored offline response",
            }
        save_json(
            cohort["fixture_dir"] / (digest(payload) + ".json"),
            {"request_sha256": digest(payload), "response": response(content)},
        )


def _write_languagetool_fixtures(cohort):
    records = {}
    for item in cohort["items"]:
        key, _, _ = prepare_item(item, cohort["resources_object"])
        texts = {item.candidate_sentence}
        texts.update(
            item.canonical_sentence[: key.gap_span.start]
            + answer
            + item.canonical_sentence[key.gap_span.end :]
            for answer in key.accepted_answers
        )
        for text in texts:
            fields = {"text": text, "language": "de-DE", "enabledOnly": "false"}
            request_hash = digest(fields)
            records[request_hash] = {
                "input_sha256": request_hash,
                "response": {
                    "language": {"code": "de-DE"},
                    "software": {"version": "6.6"},
                    "matches": [],
                },
            }
    path = cohort["fixture_dir"].parent / "languagetool-fixtures.json"
    save_json(path, records)
    return path


def _write_panel(cohort, frozen_route):
    body = {
        "status": "frozen",
        "example_ids": [cohort["items"][0].example_id],
        "repeat_ids": [],
        "required_inputs": 1,
        "realized_inputs": 1,
        "route_snapshots": {"fixture": frozen_route.model_dump(mode="json")},
    }
    panel = {**body, "panel_sha256": digest(body)}
    path = cohort["fixture_dir"].parent / "panel.json"
    save_json(path, panel)
    return path


def _write_plan(tmp_path, command, cohorts, frozen_route, *, cap="40"):
    config = {
        "route": frozen_route.model_dump(mode="json"),
        "cap_usd": cap,
        "generator_family": "authored-generator-family",
        "endpoint_retries_disabled": True,
        "languagetool_policy": {
            "blocking_rules": ["AUTHORED_BLOCK"],
            "blocking_categories": [],
            "nonblocking_rules": [],
            "nonblocking_categories": ["TYPOS"],
            "server_version": "6.6",
        },
    }
    config_path = tmp_path / "config.json"
    save_json(config_path, config)
    spec_cohorts = []
    for cohort in cohorts:
        entry = {
            "name": cohort["name"],
            "data": str(cohort["data"]),
            "resources": str(cohort["resources"]),
            "gold": str(cohort["gold"]),
            "fixture_dir": str(cohort["fixture_dir"]),
        }
        if cohort.get("panel"):
            entry["panel"] = str(cohort["panel"])
        if cohort.get("languagetool_fixtures"):
            entry["languagetool_fixtures"] = str(cohort["languagetool_fixtures"])
        spec_cohorts.append(entry)
    spec = {
        "mode": "fixtures",
        "split": "development",
        "config": str(config_path),
        "budget_db": str(tmp_path / "authored-batch-ledger.sqlite"),
        "datasets": spec_cohorts,
    }
    plan_path = tmp_path / f"{command}-batch-plan.json"
    save_json(plan_path, spec)
    return plan_path, config_path


def _cohorts(tmp_path, names=("alpha", "beta")):
    source_items, source_gold, resources = development_fixture()
    return [
        _authored_cohort(tmp_path / "cohorts", name, source_items, source_gold, resources)
        for name in names
    ]


def _small_bootstrap(monkeypatch, name, draws=24):
    original = getattr(evaluation_cli, name)

    def run_small(*args, **kwargs):
        kwargs.setdefault("draws", draws)
        return original(*args, **kwargs)

    monkeypatch.setattr(evaluation_cli, name, run_small)


def _prediction_snapshot(by_method):
    return {
        method: [
            (row.example_id, row.outcome, tuple(row.labels), row.call_id, row.actual_model)
            for row in rows
        ]
        for method, rows in by_method.items()
    }


def test_e2_interruption_recovers_offline_predictions_without_redispatch(tmp_path, monkeypatch):
    _forbid_live_transport(monkeypatch)
    frozen_route = route()
    cohort = _cohorts(tmp_path, names=("recovery",))[0]
    cohort["panel"] = _write_panel(cohort, frozen_route)
    _write_llm_fixtures(cohort, frozen_route, "diagnosis_baseline", cohort["items"][:1])
    plan, _ = _write_plan(tmp_path, "e2", [cohort], frozen_route)
    _small_bootstrap(monkeypatch, "summarize_e2")

    original_transport = FixtureTransport.__call__
    calls = []

    def count_fixture_dispatch(self, payload):
        calls.append(payload)
        return original_transport(self, payload)

    monkeypatch.setattr(FixtureTransport, "__call__", count_fixture_dispatch)
    original_summary = evaluation_cli.summarize_e2
    first_predictions = []
    resumed_predictions = []
    interrupted = False

    def crash_after_saved_predictions(artifacts, items, by_method, raw, **kwargs):
        nonlocal interrupted
        snapshot = _prediction_snapshot(by_method)
        if not interrupted:
            first_predictions.append(snapshot)
            original_summary(artifacts, items, by_method, raw, **kwargs)
            interrupted = True
            raise RuntimeError("Authored interruption before final cohort publication")
        resumed_predictions.append(snapshot)
        return original_summary(artifacts, items, by_method, raw, **kwargs)

    monkeypatch.setattr(evaluation_cli, "summarize_e2", crash_after_saved_predictions)
    out = tmp_path / "e2-recovery-out"
    with pytest.raises(RuntimeError, match="Authored interruption"):
        evaluation_cli.execute(_batch_args("e2", plan, out))

    assert len(calls) == 1
    ledger = Budget(Path(json.loads(plan.read_text(encoding="utf8"))["budget_db"]), "40")
    records_after_crash = ledger.report()["records"]
    assert len(records_after_crash) == 1
    assert records_after_crash[0]["source"] == "fixture"
    assert records_after_crash[0]["outcome"] == "completed"

    evaluation_cli.execute(_batch_args("e2", plan, out, resume=True))

    assert len(calls) == 1, "A settled logical request must not be redispatched on resume"
    assert resumed_predictions == first_predictions
    artifact_dir = out / "e2-recovery"
    assert verify_artifacts(artifact_dir)["status"] == "completed"
    assert (artifact_dir / "completion.json").is_file()


def test_e2_batch_scores_two_sealed_cohorts_and_completed_resume_skips_transport(tmp_path, monkeypatch, capsys):
    _forbid_live_transport(monkeypatch)
    frozen_route = route()
    cohorts = _cohorts(tmp_path)
    for cohort in cohorts:
        cohort["panel"] = _write_panel(cohort, frozen_route)
        _write_llm_fixtures(cohort, frozen_route, "diagnosis_baseline", cohort["items"][:1])

    plan, _ = _write_plan(tmp_path, "e2", cohorts, frozen_route)
    _small_bootstrap(monkeypatch, "summarize_e2")
    original_transport = FixtureTransport.__call__
    calls = []
    estimate_at_first_dispatch = []

    def observe_fixture_dispatch(self, payload):
        calls.append(payload)
        if len(calls) == 1:
            output = capsys.readouterr().out
            lines = [line for line in output.splitlines() if line.strip()]
            assert lines, "The combined estimate must be printed before fixture dispatch"
            estimate_at_first_dispatch.append(json.loads(lines[0]))
        return original_transport(self, payload)

    monkeypatch.setattr(FixtureTransport, "__call__", observe_fixture_dispatch)
    out = tmp_path / "batch-out"
    evaluation_cli.execute(_batch_args("e2", plan, out))

    assert len(calls) == 2
    estimate = estimate_at_first_dispatch[0]
    assert estimate["experiment"] == "e2"
    assert set(estimate["cohorts"]) == {"alpha", "beta"}
    assert estimate["prior_accrued_micro_usd"] == 0
    assert estimate["existing_liability_micro_usd"] == 0
    assert estimate["cap_micro_usd"] == 40_000_000
    assert estimate["resume"] is False
    assert estimate["full_tree_micro_usd"] == 0
    batch_result = json.loads((out / "batch-completed.json").read_text(encoding="utf8"))
    assert batch_result["status"] == "completed"
    for cohort in cohorts:
        artifact_dir = out / f"e2-{cohort['name']}"
        assert verify_artifacts(artifact_dir)["status"] == "completed"
        marker = json.loads((artifact_dir / "completion.json").read_text(encoding="utf8"))
        index = json.loads((artifact_dir / "artifact_index.json").read_text(encoding="utf8"))
        assert marker["artifact_index_sha256"] == sha256(artifact_dir / "artifact_index.json")
        assert {"predictions.parquet", "metrics.json"} <= set(index["files"])
        predictions = pl.read_parquet(artifact_dir / "predictions.parquet")
        llm_ids = set(predictions.filter(pl.col("method") == "llm")["example_id"].to_list())
        assert llm_ids == {cohort["items"][0].example_id}
        attempted = json.loads((artifact_dir / "attempted_panel.json").read_text(encoding="utf8"))
        assert attempted["ids"] == [cohort["items"][0].example_id]

    evaluation_cli.execute(_batch_args("e2", plan, out, resume=True))
    assert len(calls) == 2, "A completed batch resume must skip both fixture transports"
    assert json.loads((out / "batch-completed.json").read_text(encoding="utf8"))["status"] == "completed"


def test_e3_fixture_batch_recovers_settled_calls_and_preserves_local_stage_decisions(tmp_path, monkeypatch):
    _forbid_live_transport(monkeypatch)
    frozen_route = route()
    cohorts = _cohorts(tmp_path, names=("validation",))
    cohort = cohorts[0]
    _write_llm_fixtures(cohort, frozen_route, "judge")
    cohort["languagetool_fixtures"] = _write_languagetool_fixtures(cohort)
    plan, _ = _write_plan(tmp_path, "e3", cohorts, frozen_route)
    _small_bootstrap(monkeypatch, "summarize_e3")

    analyzer_calls = []

    class AuthoredAnalyzer:
        def evaluate(self, target, key, *, candidate_sentence=None, candidate_span=None):
            analyzer_calls.append((candidate_sentence, candidate_span))
            return CheckResult(result="pass", reason_codes=[], evidence={"fixture": "authored analyzer"})

    monkeypatch.setattr(evaluation_cli, "SpacyAnalyzer", lambda: AuthoredAnalyzer())
    import delearn.generation.checks as checks

    monkeypatch.setattr(
        checks.urllib.request,
        "urlopen",
        lambda *args, **kwargs: pytest.fail("The authored E3 test must not call a service"),
    )

    original_transport = FixtureTransport.__call__
    calls = []

    def count_fixture_dispatch(self, payload):
        calls.append(payload)
        return original_transport(self, payload)

    monkeypatch.setattr(FixtureTransport, "__call__", count_fixture_dispatch)
    original_summary = evaluation_cli.summarize_e3
    first_stages = []
    resumed_stages = []
    interrupted = False

    def crash_after_settled_outputs(artifacts, items, stages, **kwargs):
        nonlocal interrupted
        snapshot = [
            (row.example_id, row.mode, row.stage, row.verdict, row.task_verdict, row.grammar_verdict)
            for row in stages
        ]
        if not interrupted:
            first_stages.extend(snapshot)
            interrupted = True
            raise RuntimeError("Authored technical crash before cohort publication")
        resumed_stages.extend(snapshot)
        kwargs.setdefault("draws", 24)
        return original_summary(artifacts, items, stages, **kwargs)

    monkeypatch.setattr(evaluation_cli, "summarize_e3", crash_after_settled_outputs)
    out = tmp_path / "e3-batch-out"
    with pytest.raises(RuntimeError, match="Authored technical crash"):
        evaluation_cli.execute(_batch_args("e3", plan, out))

    first_count = len(calls)
    assert 0 < first_count <= 2 * len(cohort["items"])
    assert analyzer_calls
    local_stages = [row for row in first_stages if row[2] in {"analyzer", "languagetool"}]
    assert local_stages and any(row[3] == "pass" for row in local_stages)
    assert all(row[3] in {"pass", "not_run"} for row in local_stages)
    report_after_crash = Budget(Path(json.loads(plan.read_text(encoding="utf8"))["budget_db"]), "40").report()
    assert len(report_after_crash["records"]) == first_count
    assert all(row["source"] == "fixture" and row["outcome"] == "completed" for row in report_after_crash["records"])
    calls_before_resume = len(calls)
    analyzer_calls_before_resume = len(analyzer_calls)

    evaluation_cli.execute(_batch_args("e3", plan, out, resume=True))

    assert len(calls) == calls_before_resume, "Completed fixture calls must not be dispatched again"
    assert len(analyzer_calls) == analyzer_calls_before_resume, "Completed local analyzer stages must be restored from the ledger"
    assert resumed_stages == first_stages
    artifact_dir = out / "e3-validation"
    assert verify_artifacts(artifact_dir)["status"] == "completed"
    assert (artifact_dir / "completion.json").is_file()
    assert json.loads((out / "batch-completed.json").read_text(encoding="utf8"))["status"] == "completed"


def test_combined_funding_rejection_happens_before_any_fixture_dispatch(tmp_path, monkeypatch, capsys):
    _forbid_live_transport(monkeypatch)
    frozen_route = route()
    cohorts = _cohorts(tmp_path)
    for cohort in cohorts:
        cohort["panel"] = _write_panel(cohort, frozen_route)
    plan, _ = _write_plan(tmp_path, "e2", cohorts, frozen_route)

    # Model a nonzero reserved commitment offline; no live route is enabled.
    monkeypatch.setattr(evaluation_cli, "tree_commitment", lambda _route, count, *, live=True: 25_000_000 * count)
    calls = []
    monkeypatch.setattr(FixtureTransport, "__call__", lambda self, payload: calls.append(payload))
    out = tmp_path / "underfunded-batch"
    with pytest.raises(ValueError, match="Combined full-tree funding exceeds"):
        evaluation_cli.execute(_batch_args("e2", plan, out))

    printed = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    estimate = json.loads(printed[0])
    assert estimate["full_tree_micro_usd"] == 50_000_000
    assert not calls
    assert not (out / "batch-completed.json").exists()


@pytest.mark.parametrize("drift", ["source", "config"])
def test_resume_blocks_authored_source_or_config_drift_before_dispatch(tmp_path, monkeypatch, drift):
    _forbid_live_transport(monkeypatch)
    frozen_route = route()
    cohorts = _cohorts(tmp_path)
    for cohort in cohorts:
        cohort["panel"] = _write_panel(cohort, frozen_route)
        _write_llm_fixtures(cohort, frozen_route, "diagnosis_baseline", cohort["items"][:1])
    plan, config_path = _write_plan(tmp_path, "e2", cohorts, frozen_route)
    args = _batch_args("e2", plan, tmp_path / "drifted-batch", resume=True)
    original_fingerprint, _, _, _, _ = prepare_batch(args)
    args.out.mkdir()
    publish_json(args.out / "batch-frozen.json", original_fingerprint)

    if drift == "source":
        resources = json.loads(cohorts[0]["resources"].read_text(encoding="utf8"))
        resources["note"] = "Changed authored resource fixture"
        save_json(cohorts[0]["resources"], resources)
    else:
        config = json.loads(config_path.read_text(encoding="utf8"))
        config["generator_family"] = "changed-authored-generator-family"
        save_json(config_path, config)

    calls = []
    monkeypatch.setattr(FixtureTransport, "__call__", lambda self, payload: calls.append(payload))
    with pytest.raises(ValueError, match="Resume source/config/worklist drift"):
        evaluation_cli.execute(args)
    assert not calls


def test_partial_overlap_owner_lock_blocks_a_second_output_root(tmp_path, monkeypatch):
    _forbid_live_transport(monkeypatch)
    frozen_route = route()
    cohorts = _cohorts(tmp_path)
    for cohort in cohorts:
        cohort["panel"] = _write_panel(cohort, frozen_route)
        _write_llm_fixtures(cohort, frozen_route, "diagnosis_baseline", cohort["items"][:1])

    primary_root = tmp_path / "primary-plan"
    copied_root = tmp_path / "copied-plan"
    primary_root.mkdir()
    copied_root.mkdir()
    primary_plan, _ = _write_plan(primary_root, "e2", cohorts[:1], frozen_route)
    copied_plan, _ = _write_plan(copied_root, "e2", cohorts, frozen_route)
    primary_spec = json.loads(primary_plan.read_text(encoding="utf8"))
    copied_spec = json.loads(copied_plan.read_text(encoding="utf8"))
    copied_spec["budget_db"] = primary_spec["budget_db"]
    save_json(copied_plan, copied_spec)

    primary_args = _batch_args("e2", primary_plan, tmp_path / "primary-output")
    copied_args = _batch_args("e2", copied_plan, tmp_path / "copied-output")
    _, budget, _, primary_entries, _ = prepare_batch(primary_args)
    _, _, _, copied_entries, _ = prepare_batch(copied_args)
    owned_panel = primary_entries[0]["id"]
    assert owned_panel in {entry["id"] for entry in copied_entries}
    overlapping_lock = budget.path.resolve().parent / ".evaluation-owners" / digest(owned_panel)
    overlapping_lock.mkdir(parents=True, exist_ok=True)
    other_panel = next(entry["id"] for entry in copied_entries if entry["id"] != owned_panel)
    other_lock = budget.path.resolve().parent / ".evaluation-owners" / digest(other_panel)
    other_lock.mkdir(parents=True, exist_ok=True)

    original_transport = FixtureTransport.__call__
    calls = []

    def count_fixture_dispatch(self, payload):
        calls.append(payload)
        return original_transport(self, payload)

    monkeypatch.setattr(FixtureTransport, "__call__", count_fixture_dispatch)
    with owner_lock(overlapping_lock):
        with pytest.raises(ValueError, match="Another process owns this batch"):
            evaluation_cli.execute(copied_args)
        assert not copied_args.out.exists()
        # A non-overlapping lock acquired before the conflict must be released.
        with owner_lock(other_lock):
            pass
    assert not calls


def test_live_ledger_anchor_is_required_without_opening_any_provider_database(tmp_path):
    authored_ledger = Budget(tmp_path / "authored-empty-ledger.sqlite", "40")
    with pytest.raises(ValueError, match="existing-ledger anchor"):
        ledger_anchor(authored_ledger, None)
