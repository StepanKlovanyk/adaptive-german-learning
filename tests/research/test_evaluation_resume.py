"""Authored offline checks for durable evaluation calls and batch reservations."""
from __future__ import annotations

import json
import sqlite3
import urllib.error
from decimal import Decimal

import pytest

from delearn.domain.contracts import Morph, Span
from delearn.evaluation.batch import completed as batch_completed
from delearn.evaluation.runner import e3_stages
from delearn.evaluation.transport import Budget, EvaluationClient, prompt, tree_commitment
from delearn.evaluation_data.records import ModelInput
from delearn.generation.ledger import Tariff
from delearn.generation.llm import Route
from delearn.generation.models import CheckResult
from delearn.repro import digest, save_json, sha256
from tests.integration.test_diagnosis_validation_runner import development_fixture


def authored_item(example_id="authored-example"):
    return ModelInput(
        example_id=example_id,
        canonical_sentence="Du fährst heute mit dem Zug nach Berlin.",
        candidate_sentence="Du fahrst heute mit dem Zug nach Berlin.",
        key_span=Span(start=3, end=9),
        candidate_span=Span(start=3, end=9),
        key_surface="fährst",
        candidate_surface="fahrst",
        lemma_id="de:VERB:fahren",
        required_construction="present",
        expected_form=Morph(pos="VERB", person=2, number="Sing", tense="Pres", verb_form="Fin", mood="Ind"),
        fixed_context_facts=[],
    )


def authored_route():
    return Route(
        alias="fixture",
        actual_model="fixture-model",
        family="fixture-family",
        tariff=Tariff(
            snapshot_id="authored-tariff",
            rates={"input_uncached": ".3", "input_cache_read": ".006", "output_total": "1.2"},
        ),
        max_input_tokens=16000,
        max_output_tokens=512,
        hard_output_limit=True,
        capability_snapshot={"source": "authored-test"},
    )


def response(content, *, usage=True):
    return {
        "model": "fixture-model",
        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(content)}}],
        "usage": {
            "prompt_tokens": 100,
            "prompt_cache_hit_tokens": 20,
            "prompt_cache_miss_tokens": 80,
            "completion_tokens": 20,
            "completion_tokens_details": {"reasoning_tokens": 10},
        } if usage else None,
    }


def valid_baseline():
    return {
        "outcome": "unknown",
        "violated_skills": [],
        "task_compatibility": "undetermined",
        "grammaticality": "undetermined",
        "reason": "Authored fixture response.",
    }


def valid_judge():
    return {
        "grammaticality": "valid",
        "task_fit": "valid",
        "key_unique": "yes",
        "reason_codes": [],
        "note": "Authored fixture response.",
    }


def slot(example_id, component="diagnosis_baseline", replicate=0, mode="diagnosis"):
    return {
        "example_id": example_id,
        "component": component,
        "replicate": replicate,
        "evaluation_mode": mode,
    }


def plan_for(route, slots, *, live=True):
    per_request = tree_commitment(route, 1, live=live)
    return {
        "requests": len(slots),
        "logical_slots": slots,
        "per_logical_commitment_micro_usd": per_request,
    }


def reserve(budget, panel_id, route, slots, *, live=True):
    plan = plan_for(route, slots, live=live)
    amount = plan["requests"] * plan["per_logical_commitment_micro_usd"]
    assert budget.reserve_batch([{"id": panel_id, "plan": plan, "amount": amount}])
    return plan, amount


def identity_for(item, route, *, component="diagnosis_baseline", replicate=0, mode="diagnosis", source="live"):
    text, schema = prompt(component, item)
    return {
        "example_id": item.example_id,
        "component": component,
        "replicate": replicate,
        "evaluation_mode": mode,
        "source": source,
        "prompt_sha256": digest(text),
        "schema_sha256": digest(schema.model_json_schema()),
        "route_sha256": digest(route.model_dump(mode="json")),
    }


def test_completed_logical_call_replays_after_restart_without_transport(tmp_path):
    path = tmp_path / "budget.sqlite"
    route = authored_route()
    item = authored_item()
    budget = Budget(path, "1")
    reserve(budget, "panel", route, [slot(item.example_id)])
    calls = []
    first = EvaluationClient(
        budget, "panel", live=True, journal=True,
        transport=lambda payload: calls.append(payload) or response(valid_baseline()),
    )

    result, original_call_id = first.complete(item, "diagnosis_baseline", route)
    assert result.outcome == "unknown"
    assert len(calls) == 1

    restarted_budget = Budget(path, "1")
    restarted = EvaluationClient(
        restarted_budget, "panel", live=True, journal=True,
        transport=lambda payload: pytest.fail("A completed logical call must not be redispatched."),
    )
    replayed, replayed_call_id = restarted.complete(item, "diagnosis_baseline", route)

    assert replayed == result
    assert replayed_call_id == original_call_id
    assert restarted.recovered_latency_ms is not None
    assert len(calls) == 1


def test_settled_output_recovers_if_logical_cache_commit_was_interrupted(tmp_path):
    path = tmp_path / "budget.sqlite"
    route = authored_route()
    item = authored_item()
    budget = Budget(path, "1")
    reserve(budget, "panel", route, [slot(item.example_id)])
    identity = identity_for(item, route)
    key, created, _ = budget.claim_logical("panel", identity)
    assert created
    call_id = budget.allocate("panel", route.maximum, {**identity, "logical_key": key})

    raw = response(valid_baseline())
    usage, components, actual = route.tariff.bill(raw["usage"])
    assert actual is not None and actual < Decimal(route.maximum) / 1_000_000
    record = {
        **identity,
        "logical_key": key,
        "call_id": call_id,
        "outcome": "completed",
        "raw_response": raw,
        "parsed_output": valid_baseline(),
        "usage": usage.model_dump(mode="json"),
        "billed_components": [component.model_dump(mode="json") for component in components],
        "accrued_usd": str(actual),
        "latency_ms": 9.0,
    }
    budget.settle(call_id, record, actual)

    restarted = EvaluationClient(
        Budget(path, "1"), "panel", live=True, journal=True,
        transport=lambda payload: pytest.fail("A settled response must recover without redispatch."),
    )
    result, recovered_call_id = restarted.complete(item, "diagnosis_baseline", route)

    assert result.outcome == "unknown"
    assert recovered_call_id == call_id
    assert restarted.recovered_latency_ms == 9.0
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT state FROM logical_outcomes WHERE id=?", (key,)).fetchone()[0] == "completed"


def test_terminal_schema_failure_is_replayed_without_another_attempt(tmp_path):
    path = tmp_path / "budget.sqlite"
    route = authored_route()
    item = authored_item()
    budget = Budget(path, "1")
    reserve(budget, "panel", route, [slot(item.example_id)])
    calls = []

    def invalid_transport(payload):
        calls.append(payload)
        return response({"not": "the required schema"})

    first = EvaluationClient(budget, "panel", live=True, journal=True, transport=invalid_transport)
    with pytest.raises(ValueError, match="invalid_output_after_one_repair"):
        first.complete(item, "diagnosis_baseline", route)
    assert len(calls) == 2

    restarted = EvaluationClient(
        Budget(path, "1"), "panel", live=True, journal=True,
        transport=lambda payload: pytest.fail("A terminal schema failure must not be retried on resume."),
    )
    with pytest.raises(ValueError, match="invalid_output_after_one_repair"):
        restarted.complete(item, "diagnosis_baseline", route)
    records = Budget(path, "1").report("panel")["records"]
    assert len(records) == 2
    assert all(row["outcome"] == "invalid_output" for row in records)


def test_changed_prompt_route_or_source_fingerprint_is_rejected(tmp_path):
    path = tmp_path / "budget.sqlite"
    route = authored_route()
    item = authored_item()
    budget = Budget(path, "1")
    reserve(budget, "panel", route, [slot(item.example_id)])
    calls = []
    first = EvaluationClient(
        budget, "panel", live=True, journal=True,
        transport=lambda payload: calls.append(payload) or response(valid_baseline()),
    )
    first.complete(item, "diagnosis_baseline", route)
    assert len(calls) == 1

    variants = [
        (item.model_copy(update={"candidate_surface": "fahrtest"}), route, True),
        (item, route.model_copy(update={"alias": "different-fixture"}), True),
        (item, route, False),
    ]
    for changed_item, changed_route, live in variants:
        client = EvaluationClient(
            Budget(path, "1"), "panel", live=live, journal=True,
            transport=lambda payload: pytest.fail("Fingerprint drift must be rejected before transport."),
        )
        with pytest.raises(ValueError, match="Logical identity changed"):
            client.complete(changed_item, "diagnosis_baseline", changed_route)
    assert len(calls) == 1


def test_interrupted_active_request_keeps_liability_and_is_never_redispatched(tmp_path):
    path = tmp_path / "budget.sqlite"
    route = authored_route()
    item = authored_item()
    budget = Budget(path, "1")
    plan, amount = reserve(budget, "panel", route, [slot(item.example_id)])
    identity = identity_for(item, route)
    key, created, _ = budget.claim_logical("panel", identity)
    assert created
    call_id = budget.allocate("panel", route.maximum, {**identity, "logical_key": key})
    budget.close_panel("panel")

    before = budget.report("panel")
    assert before["unresolved_attempts"] == 1
    assert before["liability_micro_usd"] == route.maximum
    assert before["records"][0]["call_id"] == call_id
    assert before["records"][0]["outcome"] == "interrupted_unknown_usage"

    calls = []
    restarted = EvaluationClient(
        Budget(path, "1"), "panel", live=True, journal=True,
        transport=lambda payload: calls.append(payload),
    )
    with pytest.raises(RuntimeError, match="interrupted_logical_request_not_redispatched"):
        restarted.complete(item, "diagnosis_baseline", route)

    after = Budget(path, "1").report("panel")
    assert calls == []
    assert after["unresolved_attempts"] == 1
    assert after["liability_micro_usd"] == route.maximum
    assert after["records"][0]["call_id"] == call_id
    assert amount == plan["requests"] * plan["per_logical_commitment_micro_usd"]


def test_modes_and_replicates_claim_distinct_logical_slots(tmp_path):
    route = authored_route()
    item = authored_item()
    slots = [
        slot(item.example_id, "judge", 0, "normal"),
        slot(item.example_id, "judge", 0, "shadow"),
        slot(item.example_id, "judge", 1, "normal"),
        slot(item.example_id, "judge", 1, "shadow"),
    ]
    budget = Budget(tmp_path / "budget.sqlite", "1")
    reserve(budget, "panel", route, slots)
    calls = []
    client = EvaluationClient(
        budget, "panel", live=True, journal=True,
        transport=lambda payload: calls.append(payload) or response(valid_judge()),
    )

    returned = []
    for mode, replicate in (("normal", 0), ("shadow", 0), ("normal", 1), ("shadow", 1)):
        _, call_id = client.complete(item, "judge", route, replicate, evaluation_mode=mode)
        returned.append(call_id)

    assert len(calls) == 4
    assert len(set(returned)) == 4
    assert {
        (row["evaluation_mode"], row["replicate"])
        for row in Budget(tmp_path / "budget.sqlite", "1").report("panel")["records"]
    } == {(mode, replicate) for mode, replicate in (("normal", 0), ("shadow", 0), ("normal", 1), ("shadow", 1))}
    with sqlite3.connect(tmp_path / "budget.sqlite") as db:
        assert db.execute("SELECT COUNT(*) FROM logical_outcomes WHERE panel=?", ("panel",)).fetchone()[0] == 4


def test_combined_cohort_reservation_rejects_atomically_without_panel_inserts(tmp_path):
    budget = Budget(tmp_path / "budget.sqlite", ".01")
    entries = [
        {"id": "cohort-one", "plan": {"requests": 1, "per_logical_commitment_micro_usd": 6000}, "amount": 6000},
        {"id": "cohort-two", "plan": {"requests": 1, "per_logical_commitment_micro_usd": 6000}, "amount": 6000},
    ]

    assert budget.reserve_batch(entries) is False
    with sqlite3.connect(tmp_path / "budget.sqlite") as db:
        assert db.execute("SELECT COUNT(*) FROM panels").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM panels WHERE id IN (?, ?)", ("cohort-one", "cohort-two")).fetchone()[0] == 0
    assert budget.available()["global_remaining_micro_usd"] == 10_000


def test_resume_refunds_only_completed_logical_tree_and_funds_unclaimed_work_once(tmp_path):
    path = tmp_path / "budget.sqlite"
    route = authored_route()
    first_item = authored_item("authored-first")
    second_item = authored_item("authored-second")
    slots = [slot(first_item.example_id), slot(second_item.example_id)]
    plan = plan_for(route, slots)
    amount = plan["requests"] * plan["per_logical_commitment_micro_usd"]
    budget = Budget(path, "1")
    entry = {"id": "panel", "plan": plan, "amount": amount}
    assert budget.reserve_batch([entry])

    calls = []
    client = EvaluationClient(
        budget, "panel", live=True, journal=True,
        transport=lambda payload: calls.append(payload) or response(valid_baseline()),
    )
    _, first_call_id = client.complete(first_item, "diagnosis_baseline", route)
    spent_after_first = budget.report()["accrued_micro_usd"]
    assert spent_after_first > 0

    assert budget.reserve_batch([entry], resume=True)
    after_resume = budget.report()
    assert after_resume["liability_micro_usd"] == plan["per_logical_commitment_micro_usd"]
    remaining_before_repeat = budget.available()["global_remaining_micro_usd"]
    assert budget.reserve_batch([entry], resume=True)
    assert budget.available()["global_remaining_micro_usd"] == remaining_before_repeat

    replayed, replayed_call_id = client.complete(first_item, "diagnosis_baseline", route)
    assert replayed.outcome == "unknown"
    assert replayed_call_id == first_call_id
    _, second_call_id = client.complete(second_item, "diagnosis_baseline", route)
    assert second_call_id != first_call_id
    assert len(calls) == 2
    assert budget.report()["accrued_micro_usd"] >= spent_after_first


def test_journal_allows_at_most_the_reserved_six_physical_attempts(tmp_path):
    path = tmp_path / "budget.sqlite"
    route = authored_route()
    item = authored_item()
    budget = Budget(path, "1")
    reserve(budget, "panel", route, [slot(item.example_id)])
    calls = []

    def bounded_transport(payload):
        calls.append(payload)
        if len(calls) in {1, 2, 4, 5}:
            raise urllib.error.URLError("authored transient failure")
        return response({"not": "the required schema"})

    client = EvaluationClient(budget, "panel", live=True, journal=True, transport=bounded_transport)
    with pytest.raises(ValueError, match="invalid_output_after_one_repair"):
        client.complete(item, "diagnosis_baseline", route)

    records = Budget(path, "1").report("panel")["records"]
    assert len(calls) == len(records) == 6
    assert [row["physical_attempt"] for row in records] == [1, 2, 3, 1, 2, 3]
    assert len({row["logical_key"] for row in records}) == 1
    assert sum(row["repair_of"] is not None for row in records) == 3


def test_e3_local_check_failure_checkpoint_replays_without_service_request(tmp_path):
    items, _, resources = development_fixture()
    items = items[:2]
    route = authored_route()
    slots = [slot(item.example_id, "judge", 0, mode) for item in items for mode in ("normal", "shadow")]
    budget = Budget(tmp_path / "budget.sqlite", "1")
    reserve(budget, "panel", route, slots, live=False)
    judge_calls = []
    client = EvaluationClient(
        budget, "panel", journal=True,
        transport=lambda payload: judge_calls.append(payload) or response(valid_judge()),
    )

    class PassingAnalyzer:
        def evaluate(self, target, key, **kwargs):
            return CheckResult(result="pass", reason_codes=[])

    class FailingLocalService:
        def __init__(self):
            self.calls = 0

        def evaluate(self, target, key, **kwargs):
            self.calls += 1
            raise OSError("authored local service failure")

    service = FailingLocalService()
    first = e3_stages(items, resources, PassingAnalyzer(), service, client, route)
    calls_after_first = service.calls
    assert calls_after_first > 0
    assert any(row.stage == "languagetool" and row.verdict == "error" for row in first)

    second = e3_stages(items, resources, PassingAnalyzer(), service, client, route)
    assert service.calls == calls_after_first
    assert second == first
    assert judge_calls


def write_completed_fixture(path, frozen):
    path.mkdir(parents=True, exist_ok=True)
    save_json(path / "attempted_panel.json", frozen)
    save_json(path / "manifest.json", {
        "status": "completed",
        "experiment": frozen["experiment"],
        "source": frozen["source"],
        "code_commit": frozen["code_commit"],
        "source_inventory_hash": frozen["source_inventory_sha256"],
    })
    files = {}
    for name in ("attempted_panel.json", "manifest.json"):
        artifact = path / name
        files[name] = {"sha256": sha256(artifact), "bytes": artifact.stat().st_size}
    save_json(path / "artifact_index.json", {"files": files})


def test_batch_skip_requires_a_verified_final_completion_marker(tmp_path):
    frozen = {
        "experiment": "e2",
        "source": {"split": "development", "seal_sha256": digest("authored-seal")},
        "code_commit": "0" * 40,
        "source_inventory_sha256": digest("authored-inventory"),
        "worklist": ["authored-example"],
    }
    path = tmp_path / "cohort-run"
    write_completed_fixture(path, frozen)

    assert batch_completed(path, frozen) is False

    save_json(path / "completion.json", {
        "artifact_index_sha256": sha256(path / "artifact_index.json"),
        "attempted_panel_sha256": sha256(path / "attempted_panel.json"),
    })
    assert batch_completed(path, frozen) is True


def test_metered_model_drift_keeps_unknown_charge_and_full_physical_liability(tmp_path):
    path = tmp_path / "budget.sqlite"
    route = authored_route()
    item = authored_item()
    budget = Budget(path, "1")
    plan, amount = reserve(budget, "panel", route, [slot(item.example_id)])

    def drifted_model(payload):
        body = response(valid_baseline())
        body["model"] = "unexpected-fixture-model"
        return body

    client = EvaluationClient(budget, "panel", live=True, journal=True, transport=drifted_model)
    with pytest.raises(RuntimeError, match="ValueError"):
        client.complete(item, "diagnosis_baseline", route)

    report = Budget(path, "1").report("panel")
    record = report["records"][0]
    assert record["returned_model"] == "unexpected-fixture-model"
    assert record["accrued_usd"] is None
    assert record["raw_provider_usage"] == response(valid_baseline())["usage"]
    assert report["accrued_micro_usd"] == 0
    assert report["unresolved_attempts"] == 1
    assert report["liability_micro_usd"] == amount == plan["per_logical_commitment_micro_usd"]


def test_over_maximum_settlement_is_persisted_and_halts_future_dispatch(tmp_path):
    path = tmp_path / "budget.sqlite"
    route = authored_route()
    item = authored_item()
    budget = Budget(path, "1")
    reserve(budget, "panel", route, [slot(item.example_id)])

    def over_bound_usage(payload):
        body = response(valid_baseline())
        body["usage"] = {
            "prompt_tokens": 20000,
            "prompt_cache_hit_tokens": 0,
            "prompt_cache_miss_tokens": 20000,
            "completion_tokens": 10000,
            "completion_tokens_details": {"reasoning_tokens": 0},
        }
        return body

    client = EvaluationClient(budget, "panel", live=True, journal=True, transport=over_bound_usage)
    with pytest.raises(ValueError, match="Actual cost exceeds physical commitment"):
        client.complete(item, "diagnosis_baseline", route)

    report = Budget(path, "1").report("panel")
    record = report["records"][0]
    assert Decimal(record["accrued_usd"]) * 1_000_000 > route.maximum
    assert record["reservation_micro_usd"] == route.maximum
    assert report["dispatch_halted"] is True
    with pytest.raises(ValueError, match="Physical cost bound violated"):
        Budget(path, "1").allocate("panel", 0, {"example_id": "later-authored-call"})
