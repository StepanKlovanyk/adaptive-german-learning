"""Exact bounds and authentication controls using authored temporary records."""
from __future__ import annotations

import itertools
import json
from fractions import Fraction
from pathlib import Path

import polars as pl
import pytest

from experiments.supplementary import admission_risk as risk


pytestmark = pytest.mark.research


def _json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _reseal_run(run: Path) -> str:
    _json(run / "artifact_index.json", {"files": {
        name: {"sha256": risk.digest(run / name), "bytes": (run / name).stat().st_size}
        for name in risk.REQUIRED_ARTIFACTS
    }})
    _json(run / "completion.json", {
        "artifact_index_sha256": risk.digest(run / "artifact_index.json"),
        "attempted_panel_sha256": risk.digest(run / "attempted_panel.json"),
    })
    return risk.digest(run / "completion.json")


@pytest.fixture
def saved_panel(tmp_path):
    run, source = tmp_path / "run", tmp_path / "source"
    run.mkdir()
    _json(source / "sealed_manifest.json", {"authored": True})
    _json(source / "test_manifest.json", {"split": "test"})
    ids = ["admitted", "unadmitted", "fixed-invalid"]
    _jsonl(source / "inputs/test.jsonl", [{"example_id": i} for i in ids])
    source_gold, gold = [], {}
    for i in ids:
        bad = i == "fixed-invalid"
        g = {"example_id": i, "task_validity": "invalid" if bad else "valid",
             "grammaticality": "invalid" if bad else "unknown",
             "grammar_strength": "source_annotated" if bad else "unknown",
             "cluster": f"cluster-{i}", "variant": "corrupted" if bad else "clean",
             "outcome": "incorrect" if bad else "correct"}
        gold[i] = g
        source_gold.append({"example_id": i, "task_validity": g["task_validity"],
                            "grammaticality": g["grammaticality"],
                            "grammar_label_strength": g["grammar_strength"],
                            "source_cluster_id": g["cluster"], "variant": g["variant"],
                            "gold_outcome": g["outcome"]})
    gold_path = source / "gold_exports/fixture/test.jsonl"
    _jsonl(gold_path, source_gold)
    lineage = {"split": "test", "input_sha256": risk.digest(source / "inputs/test.jsonl"),
               "seal_sha256": risk.digest(source / "sealed_manifest.json"),
               "split_manifest_sha256": risk.digest(source / "test_manifest.json")}
    _json(run / "attempted_panel.json", {"experiment": "e3", "ids": ids, "source": lineage,
          "code_commit": "f" * 40, "gold_sha256": risk.digest(gold_path)})
    _json(run / "manifest.json", {"experiment": "e3", "run_id": "fixture", "source": lineage,
          "code_commit": "f" * 40, "source_manifest_hash": lineage["seal_sha256"],
          "status": "completed", "split": "test"})
    for name in ("metrics.json", "preregistration.json"):
        _json(run / name, {})
    raw, scored = [], []
    for i in ids:
        prior_pass = True
        for mode in ("normal", "shadow"):
            for stage in risk.STAGES if mode == "normal" else risk.STAGES[1:]:
                arrived = prior_pass if mode == "normal" else True
                verdict = "pass"
                if not arrived:
                    verdict = "not_run"
                elif i == "fixed-invalid" and stage == "preflight":
                    verdict = "fail"
                elif i == "unadmitted" and stage == "analyzer":
                    verdict = "abstain"
                s = {"example_id": i, "mode": mode, "stage": stage, "arrived": arrived,
                     "executed": arrived, "verdict": verdict, "grammar_verdict": verdict,
                     "task_verdict": verdict, "reason": [], "evidence": {}}
                raw.append({**s, "reason": "[]", "evidence": "{}", "run_id": "fixture",
                            "source_manifest_hash": lineage["seal_sha256"], "split": "test"})
                scored.append({"example_id": i, "gold": json.dumps(gold[i]), "stage_result": json.dumps(s),
                               "source_manifest_hash": lineage["seal_sha256"], "split": "test"})
                if mode == "normal":
                    prior_pass = prior_pass and verdict == "pass"
    pl.DataFrame(raw).write_parquet(run / "stage_results.parquet")
    pl.DataFrame(scored).write_parquet(run / "scored_stages.parquet")
    return run, source, _reseal_run(run)


def test_sharp_bounds_against_independent_exhaustive_subsets():
    for n in range(8):
        population = set(range(n))
        for admitted_tuple in itertools.chain.from_iterable(itertools.combinations(range(n), a) for a in range(n + 1)):
            admitted = set(admitted_tuple)
            a = len(admitted)
            for k in range(n + 1):
                counts = {len(admitted & set(bad)) for bad in itertools.combinations(population, k)}
                lo, hi = risk.extrema(n, a, k)
                assert counts == set(range(lo, hi + 1))
                cumulative = {len(admitted & set(bad)) for j in range(k + 1)
                              for bad in itertools.combinations(population, j)}
                assert cumulative == set(range(min(k, a) + 1))
                if a:
                    assert [Fraction(item["fraction"]) for item in risk.risk_bounds(n, a, k)] == [Fraction(min(counts), a), Fraction(max(counts), a)]
                    assert [Fraction(item["fraction"]) for item in risk.risk_bounds(n, a, k, at_most=True)] == [Fraction(min(cumulative), a), Fraction(max(cumulative), a)]
                else:
                    assert risk.risk_bounds(n, 0, k) is None
                    assert risk.risk_bounds(n, 0, k, at_most=True) is None


@pytest.mark.parametrize("n,a", [(310, 38), (55, 6)])
def test_one_percent_finite_budget_threshold_is_strict(n, a):
    threshold = Fraction(1, n)
    assert risk.integer_budget(n, threshold - Fraction(1, 10 * n)) == 0
    assert risk.integer_budget(n, threshold) == 1
    assert risk.integer_budget(n, threshold + Fraction(1, 10 * n)) == 1
    assert Fraction(risk.risk_bounds(n, a, 1, at_most=True)[1]["fraction"]) > Fraction(1, 100)
    assert Fraction(risk.risk_bounds(n, a, 0, at_most=True)[1]["fraction"]) <= Fraction(1, 100)
    assert risk.integer_budget(55, Fraction(1, 100)) == 0


@pytest.mark.parametrize("args", [(-1, 0, 0), (2, 3, 0), (2, 1, 3), (2, 1, -1), (True, 1, 0)])
def test_bad_count_inputs_fail(args):
    with pytest.raises(ValueError):
        risk.extrema(*args)


def test_full_exhaustive_control_and_iid_design_are_deterministic():
    assert risk.exhaustive_check()["assignments"] == 20481
    assert risk.exhaustive_check()["n_a_k_configurations"] == 506
    design = risk.iid_zero_error_design()
    assert design["not_inference_from_current_fixed_panels"] is True
    assert design["conditional_on_fresh_independent_identically_distributed_admitted_samples"]["1/100"]["minimum_n"] == 299


def test_authenticated_analysis_preserves_denominators_and_hypothetical_provenance(saved_panel):
    run, source, expected = saved_panel
    result, provenance, witnesses = risk.audit_domain("fixture", run, source, expected)
    assert (result["attempted"], result["task_valid"], result["task_valid_final_admitted"]) == (3, 2, 1)
    assert result["independent_grammar"] == {"valid": 0, "invalid": 1, "unknown": 2}
    assert result["unknown_grammar_risk_interval_hull"] == [risk.exact(0), risk.exact(1)]
    assert result["task_valid_yield"] == risk.exact(Fraction(1, 2))
    assert result["unconditional_bad_admissions_per_attempt_bounds"] == [risk.exact(0), risk.exact(Fraction(1, 3))]
    assert provenance["original_stage_projections_checked"] == 21
    assert provenance["completion_sha256"] == expected
    assert "path" not in json.dumps(provenance)
    assert witnesses["assignments_are_hypothetical_not_observed"] is True
    for witness in witnesses["witnesses"]:
        assert witness["hypothetical_only"] is True
        for key in ("minimal_risk_bad_ids", "maximal_risk_bad_ids"):
            assert len(witness[key]) == len(set(witness[key])) == witness["exact_bad_count"]
            assert set(witness[key]) <= {"admitted", "unadmitted"}
            assert "fixed-invalid" not in witness[key]


@pytest.mark.parametrize("name", ["completion.json", "artifact_index.json", "attempted_panel.json", "metrics.json", "stage_results.parquet"])
def test_hash_chain_rejects_tampering(saved_panel, name):
    run, source, expected = saved_panel
    with (run / name).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        risk.authenticate_domain(run, source, expected)


@pytest.mark.parametrize("name", ["inputs/test.jsonl", "sealed_manifest.json", "test_manifest.json", "gold_exports/fixture/test.jsonl"])
def test_source_lineage_rejects_tampering(saved_panel, name):
    run, source, expected = saved_panel
    with (source / name).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        risk.authenticate_domain(run, source, expected)


def test_authenticated_bytes_still_require_raw_scored_projection_agreement(saved_panel):
    run, source, _ = saved_panel
    rows = pl.read_parquet(run / "scored_stages.parquet").to_dicts()
    stage = json.loads(rows[0]["stage_result"])
    stage["verdict"] = "fail"
    rows[0]["stage_result"] = json.dumps(stage)
    pl.DataFrame(rows).write_parquet(run / "scored_stages.parquet")
    with pytest.raises(ValueError, match="stage projection mismatch"):
        risk.authenticate_domain(run, source, _reseal_run(run))


def test_authenticated_bytes_still_require_gold_export_projection_agreement(saved_panel):
    run, source, _ = saved_panel
    path = source / "gold_exports/fixture/test.jsonl"
    rows = risk.read_jsonl(path)
    rows[0]["grammaticality"] = "valid"
    _jsonl(path, rows)
    panel = risk.read_json(run / "attempted_panel.json")
    panel["gold_sha256"] = risk.digest(path)
    _json(run / "attempted_panel.json", panel)
    with pytest.raises(ValueError, match="Gold-export projection mismatch"):
        risk.authenticate_domain(run, source, _reseal_run(run))


def test_authentication_preserves_complete_normal_and_shadow_panel(saved_panel):
    run, source, _ = saved_panel
    for filename in ("stage_results.parquet", "scored_stages.parquet"):
        rows = pl.read_parquet(run / filename).to_dicts()
        pl.DataFrame(rows[:-1]).write_parquet(run / filename)
    with pytest.raises(ValueError, match="seven normal/shadow stages"):
        risk.authenticate_domain(run, source, _reseal_run(run))


def test_normal_arrival_masks_are_reconstructed_from_preceding_passes(saved_panel):
    run, source, _ = saved_panel
    raw = pl.read_parquet(run / "stage_results.parquet").to_dicts()
    scored = pl.read_parquet(run / "scored_stages.parquet").to_dicts()
    for raw_row, scored_row in zip(raw, scored, strict=True):
        stage = json.loads(scored_row["stage_result"])
        if stage["example_id"] == "unadmitted" and stage["mode"] == "normal" and stage["stage"] == "judge":
            stage["arrived"] = raw_row["arrived"] = True
            scored_row["stage_result"] = json.dumps(stage)
    pl.DataFrame(raw).write_parquet(run / "stage_results.parquet")
    pl.DataFrame(scored).write_parquet(run / "scored_stages.parquet")
    with pytest.raises(ValueError, match="Normal arrival mask mismatch"):
        risk.audit_domain("fixture", run, source, _reseal_run(run))


def test_witness_requires_admitted_ids_from_its_population():
    with pytest.raises(ValueError, match="source population"):
        risk.hypothetical_witness("fixture", {"a"}, {"foreign"}, 1)


def test_challenge_summary_requires_its_own_trust_anchor(tmp_path):
    path = tmp_path / "challenge.json"
    _json(path, {"metrics": {"blocks": [{"reference": "authored", "policies": {"policy": True}}]}})
    result = risk.challenge_summary(path, risk.digest(path))
    assert result["records"] == 1
    assert result["cannot_constrain_historical_missing_truth_or_natural_generation_risk"] is True
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        risk.challenge_summary(path, "0" * 64)


def test_cli_requires_explicit_real_inputs(capsys):
    with pytest.raises(SystemExit) as error:
        risk.main([])
    assert error.value.code == 2
    assert "--synthetic-completion-sha256" in capsys.readouterr().err


def test_output_preflight_preserves_sentinel_before_input_reads(tmp_path):
    destination = tmp_path / "existing.json"
    destination.write_bytes(b"retained output sentinel\n")
    missing = str(tmp_path / "missing-input")
    args = ["--output", str(destination), "--challenge-summary", missing,
            "--challenge-sha256", "0" * 64]
    for domain in ("synthetic", "merlin"):
        args.extend([f"--{domain}-run", missing, f"--{domain}-source", missing,
                     f"--{domain}-completion-sha256", "0" * 64])
    with pytest.raises(FileExistsError, match="Output already exists"):
        risk.main(args)
    assert destination.read_bytes() == b"retained output sentinel\n"
