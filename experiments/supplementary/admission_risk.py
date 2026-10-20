"""Exact finite-population admission-risk bounds from authenticated saved records.

This supplementary analysis reuses fixed outputs. It performs no validation
inference or independent grammar adjudication. Every truth assignment emitted
as a witness is hypothetical, never an observed label.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

import polars as pl


STAGES = ("preflight", "analyzer", "languagetool", "judge")
FRACTIONS = tuple(map(Fraction, ("0", ".001", ".005", ".01", ".02", ".05", ".10", "1")))
REQUIRED_ARTIFACTS = (
    "attempted_panel.json", "stage_results.parquet", "scored_stages.parquet",
    "manifest.json", "metrics.json", "preregistration.json",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def verify_hash(path: Path, expected: str) -> str:
    require(isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected) is not None,
            f"Invalid expected SHA-256 for {path.name}")
    actual = digest(path)
    require(actual == expected, f"SHA-256 mismatch: {path.name}")
    return actual


def exact(value: Fraction | int) -> dict:
    value = Fraction(value)
    return {"fraction": str(value), "decimal": float(value)}


def extrema(n: int, a: int, k: int) -> tuple[int, int]:
    """Sharp admitted bad-count endpoints for exactly k bad source records."""
    require(all(type(value) is int for value in (n, a, k)) and 0 <= a <= n and 0 <= k <= n,
            "Expected integer counts with 0 <= A,k <= N")
    return max(0, k - (n - a)), min(k, a)


def risk_bounds(n: int, a: int, k: int, *, at_most: bool = False) -> list[dict] | None:
    lo, hi = extrema(n, a, k)
    if a == 0:
        return None  # Conditional admitted risk is undefined for empty admission.
    return [exact(Fraction(0 if at_most else lo, a)), exact(Fraction(hi, a))]


def integer_budget(n: int, q: Fraction) -> int:
    require(type(n) is int and n >= 0 and isinstance(q, Fraction) and 0 <= q <= 1,
            "Expected a nonnegative population and an exact fraction in [0,1]")
    return q.numerator * n // q.denominator


def exhaustive_check() -> dict:
    """Enumerate binary truth directly, including empty populations/admissions."""
    assignments = configurations = 0
    for n in range(11):
        for a in range(n + 1):
            attainable = {k: set() for k in range(n + 1)}
            for truth in itertools.product((False, True), repeat=n):
                attainable[sum(truth)].add(sum(truth[:a]))
                assignments += 1
            for k, values in attainable.items():
                lo, hi = extrema(n, a, k)
                require(values == set(range(lo, hi + 1)), "Exact-count exhaustive control failed")
                at_most = set().union(*(attainable[j] for j in range(k + 1)))
                require(at_most == set(range(min(k, a) + 1)), "At-most-count exhaustive control failed")
                configurations += 1
    return {"n_range_inclusive": [0, 10], "assignments": assignments,
            "n_a_k_configurations": configurations, "exact_and_at_most_k_verified": True,
            "includes_empty_admission_count_but_risk_undefined_when_a_zero": True}


def hypothetical_witness(domain: str, nominal: set[str], admitted: set[str], k: int) -> dict:
    """Assign missing truth inside/outside admission first; preserve other labels."""
    require(admitted <= nominal, "Witness admission must belong to its source population")
    lo, hi = extrema(len(nominal), len(admitted), k)
    maximal = (sorted(admitted) + sorted(nominal - admitted))[:k]
    minimal = (sorted(nominal - admitted) + sorted(admitted))[:k]
    for ids, endpoint in ((maximal, hi), (minimal, lo)):
        require(len(ids) == len(set(ids)) == k and set(ids) <= nominal,
                "Hypothetical witness has invalid source provenance")
        require(len(admitted & set(ids)) == endpoint, "Hypothetical witness misses endpoint")
    return {"dataset": domain, "hypothetical_only": True, "exact_bad_count": k,
            "maximal_risk_bad_ids": maximal, "minimal_risk_bad_ids": minimal}


def authenticate_domain(run: Path, source: Path, expected_completion: str) -> tuple[dict, dict, dict]:
    """Authenticate pinned completion, indexed artifacts and source projections.

    The expected completion digest is an external trust anchor supplied by the
    caller. Hash agreement authenticates saved bytes, not linguistic truth.
    """
    verify_hash(run / "completion.json", expected_completion)
    completion = read_json(run / "completion.json")
    verify_hash(run / "artifact_index.json", completion["artifact_index_sha256"])
    verify_hash(run / "attempted_panel.json", completion["attempted_panel_sha256"])
    index = read_json(run / "artifact_index.json")
    verified = {}
    for name in REQUIRED_ARTIFACTS:
        record = index["files"][name]
        verified[name] = verify_hash(run / name, record["sha256"])
        require((run / name).stat().st_size == record["bytes"], f"Byte-size mismatch: {name}")
    panel, manifest = read_json(run / "attempted_panel.json"), read_json(run / "manifest.json")
    require(panel["experiment"] == manifest["experiment"] == "e3", "Expected validation-stage records")
    require(manifest["status"] == "completed" and manifest["split"] == "test", "Expected completed test run")
    require(panel["source"] == manifest["source"], "Panel/manifest source mismatch")
    require(panel["code_commit"] == manifest["code_commit"], "Panel/manifest code identity mismatch")
    require(panel["source"]["split"] == "test", "Expected test source")
    source_hashes = {
        "source_test_input_sha256": verify_hash(source / "inputs/test.jsonl", panel["source"]["input_sha256"]),
        "source_seal_sha256": verify_hash(source / "sealed_manifest.json", panel["source"]["seal_sha256"]),
        "source_test_manifest_sha256": verify_hash(source / "test_manifest.json", panel["source"]["split_manifest_sha256"]),
    }
    require(manifest["source_manifest_hash"] == panel["source"]["seal_sha256"], "Source seal identity mismatch")
    gold_exports = sorted((source / "gold_exports").glob("*/test.jsonl"))
    require(len(gold_exports) == 1, "Expected exactly one test gold export")
    source_hashes["source_gold_export_sha256"] = verify_hash(gold_exports[0], panel["gold_sha256"])
    source_rows, inputs = read_jsonl(gold_exports[0]), read_jsonl(source / "inputs/test.jsonl")
    source_gold = {row["example_id"]: row for row in source_rows}
    input_ids = {row["example_id"] for row in inputs}
    require(len(source_gold) == len(source_rows) and len(input_ids) == len(inputs), "Duplicate source ID")
    panel_ids = set(panel["ids"])
    require(len(panel_ids) == len(panel["ids"]) and len(panel_ids) > 0, "Empty or duplicate attempted IDs")
    require(panel_ids <= input_ids and panel_ids <= source_gold.keys(), "Attempted ID missing from source")

    raw_rows = pl.read_parquet(run / "stage_results.parquet").to_dicts()
    raw = {(row["example_id"], row["mode"], row["stage"]): row for row in raw_rows}
    require(len(raw) == len(raw_rows), "Duplicate raw-stage key")
    scored, gold = {}, {}
    for row in pl.read_parquet(run / "scored_stages.parquet").to_dicts():
        g, s = json.loads(row["gold"]), json.loads(row["stage_result"])
        i = row["example_id"]
        key = i, s["mode"], s["stage"]
        require(key not in scored and key in raw, "Duplicate or unmatched scored-stage key")
        require(i not in gold or gold[i] == g, "Inconsistent repeated gold")
        require(row["split"] == "test" and i == s["example_id"] == g["example_id"], "Stage/gold identity mismatch")
        require(row["source_manifest_hash"] == manifest["source_manifest_hash"], "Scored source identity mismatch")
        require(set(raw[key]) == set(s) | {"run_id", "source_manifest_hash", "split"},
                "Raw/scored stage fields differ")
        require(raw[key]["split"] == "test" and raw[key]["run_id"] == manifest["run_id"]
                and raw[key]["source_manifest_hash"] == manifest["source_manifest_hash"],
                "Raw-stage source identity mismatch")
        for name, value in s.items():
            expected = json.loads(raw[key][name]) if name in ("reason", "evidence") else raw[key][name]
            require(expected == value, f"Raw/scored stage projection mismatch: {name}")
        require(i in source_gold, "Scored ID absent from gold export")
        for target, origin in (("task_validity", "task_validity"), ("grammaticality", "grammaticality"),
                               ("grammar_strength", "grammar_label_strength"), ("cluster", "source_cluster_id"),
                               ("variant", "variant"), ("outcome", "gold_outcome")):
            require(g[target] == source_gold[i][origin], f"Gold-export projection mismatch: {target}")
        scored[key], gold[i] = s, g
    require(set(raw) == set(scored) and set(gold) == panel_ids, "Stage/panel coverage mismatch")
    require(len(scored) == 7 * len(panel_ids), "Expected seven normal/shadow stages per attempted ID")
    expected_stages = {("normal", s) for s in STAGES} | {("shadow", s) for s in STAGES[1:]}
    for i in panel_ids:
        require({(m, s) for j, m, s in scored if j == i} == expected_stages, "Normal/shadow identity mismatch")
    lineage = {"code_commit": panel["code_commit"], "completion_sha256": expected_completion,
               "artifact_index_sha256": digest(run / "artifact_index.json"), "verified_files": verified,
               **source_hashes, "original_stage_projections_checked": len(scored)}
    return scored, gold, lineage


def audit_domain(domain: str, run: Path, source: Path, expected_completion: str) -> tuple[dict, dict, dict]:
    scored, gold, lineage = authenticate_domain(run, source, expected_completion)
    panel_ids = set(gold)
    admitted, stage_counts = set(), []
    for position, name in enumerate(STAGES):
        tally, grammar_axes, task_axes = Counter(), Counter(), Counter()
        for i in sorted(panel_ids):
            r, g = scored[i, "normal", name], gold[i]
            arrive = all(scored[i, "normal", earlier]["verdict"] == "pass" for earlier in STAGES[:position])
            require(type(r["arrived"]) is bool and r["arrived"] == arrive, "Normal arrival mask mismatch")
            require(type(r["executed"]) is bool, "Expected boolean stage execution")
            require(not r["executed"] or arrive, "Executed normal stage did not arrive")
            require(r["executed"] or r["verdict"] in ("error", "not_run"), "Unexecuted stage has decisive verdict")
            tally["all"] += 1
            tally["arrived"] += arrive
            tally["executed"] += r["executed"]
            tally["arrived_not_executed"] += arrive and not r["executed"]
            tally["arrived_task_valid"] += arrive and g["task_validity"] == "valid"
            tally["arrived_task_invalid"] += arrive and g["task_validity"] == "invalid"
            if arrive:
                tally[r["verdict"]] += 1
                grammar_axes[r["grammar_verdict"]] += 1
                task_axes[r["task_verdict"]] += 1
            if name == STAGES[-1] and arrive and r["verdict"] == "pass":
                admitted.add(i)
        stage_counts.append({"stage": name, **dict(tally), "arrived_grammar_axis": dict(grammar_axes),
                             "arrived_task_axis": dict(task_axes)})
    nominal = {i for i, g in gold.items() if g["task_validity"] == "valid"}
    eligible = {i for i in nominal if scored[i, "normal", "preflight"]["verdict"] == "pass"}
    require(admitted <= nominal, "Analysis requires all admissions to be source-task-valid")
    n, a, t = len(nominal), len(admitted), len(panel_ids)
    require(n > 0 and a > 0, "Historical-panel analysis requires positive source/admission counts")
    by_labels = Counter((g["task_validity"], g["grammaticality"], g["grammar_strength"]) for g in gold.values())
    admitted_labels = Counter((gold[i]["grammaticality"], gold[i]["grammar_strength"]) for i in admitted)
    unresolved = ("unknown", "corpus_silver")
    known_bad = {i for i, g in gold.items() if g["grammaticality"] == "invalid" and g["grammar_strength"] not in unresolved}
    known_good = {i for i, g in gold.items() if g["grammaticality"] == "valid" and g["grammar_strength"] not in unresolved}
    require(not known_good and not (nominal & known_bad), "Sensitivity population must have unresolved independent truth")
    require(all(scored[i, "normal", "preflight"]["verdict"] != "pass" for i in known_bad),
            "Source-supported grammar-invalid record passed preflight")
    admitted_bad, admitted_good = len(admitted & known_bad), len(admitted & known_good)
    admitted_unknown = a - admitted_bad - admitted_good
    low, high = Fraction(admitted_bad, a), Fraction(admitted_bad + admitted_unknown, a)
    sensitivity, witnesses = [], []
    for q in FRACTIONS:
        k = integer_budget(n, q)
        sensitivity.append({"assumed_fraction": str(q), "max_bad_integer": k,
                            "risk_exact_k": risk_bounds(n, a, k),
                            "risk_at_most_k": risk_bounds(n, a, k, at_most=True),
                            "upper_fractional_relaxation": exact(min(Fraction(1), q * n / a))})
        witnesses.append(hypothetical_witness(domain, nominal, admitted, k))
    for k in range(n + 1):
        hypothetical_witness(domain, nominal, admitted, k)
    # With A < 100, one bad admission exceeds 1%, so floor(qN) must be zero.
    require(a < 100, "One-percent strict-threshold summary requires fewer than 100 admissions")
    result = {"attempted": t, "source_clusters": len({g["cluster"] for g in gold.values()}),
              "task_valid": n, "task_invalid": t - n, "preflight_pass_task_valid": len(eligible),
              "preflight_pass_task_invalid": stage_counts[1]["arrived_task_invalid"], "normal_stages": stage_counts,
              "task_valid_final_admitted": a, "task_invalid_final_admitted": 0,
              "task_valid_yield": exact(Fraction(a, n)),
              "task_valid_yield_conditional_preflight": exact(Fraction(a, len(eligible))),
              "source_label_counts": [{"task": k[0], "grammar": k[1], "strength": k[2], "n": v} for k, v in sorted(by_labels.items())],
              "accepted_source_label_counts": [{"grammar": k[0], "strength": k[1], "n": v} for k, v in sorted(admitted_labels.items())],
              "independent_grammar": {"valid": len(known_good), "invalid": len(known_bad), "unknown": t - len(known_good) - len(known_bad)},
              "accepted_independent_grammar": {"valid": admitted_good, "invalid": admitted_bad, "unknown": admitted_unknown},
              "unknown_grammar_risk_interval_hull": [exact(low), exact(high)],
              "unconditional_bad_admissions_per_attempt_bounds": [exact(Fraction(admitted_bad, t)), exact(Fraction(admitted_bad + admitted_unknown, t))],
              "selection_amplification_full_nominal": exact(Fraction(n, a)),
              "selection_amplification_preflight_eligible": exact(Fraction(len(eligible), a)),
              "fractional_q_threshold_for_one_percent_risk": exact(Fraction(a, 100 * n)),
              "integer_q_strict_upper_threshold_for_one_percent_risk": exact(Fraction(1, n)),
              "integer_q_threshold_is_strict": True, "one_bad_admitted_risk": exact(Fraction(1, a)),
              "minimum_k_permitting_risk_one": a,
              "minimum_bad_fraction_permitting_risk_one": exact(Fraction(a, n)),
              "sensitivity": sensitivity, "all_actual_size_k_witnesses_checked": n + 1}
    return result, lineage, {"dataset": domain, "assignments_are_hypothetical_not_observed": True, "witnesses": witnesses}


def challenge_summary(path: Path, expected_hash: str) -> dict:
    """Count saved controlled-study policy outcomes; do not replay validators."""
    verify_hash(path, expected_hash)
    rows = read_json(path)["metrics"]["blocks"]
    tally = Counter()
    for row in rows:
        for policy, decision in row["policies"].items():
            require(type(decision) is bool, "Expected boolean controlled-study decision")
            tally[policy, row["reference"], decision] += 1
    return {"file_sha256": expected_hash, "records": len(rows),
            "counts": [{"policy": k[0], "reference": k[1], "accepted": k[2], "n": v} for k, v in sorted(tally.items())],
            "cannot_constrain_historical_missing_truth_or_natural_generation_risk": True}


def iid_zero_error_design() -> dict:
    """Check design arithmetic for fresh iid admissions, not these fixed panels."""
    result = {}
    for target, count in ((Fraction(1, 100), 299), (Fraction(1, 20), 59)):
        require((1 - target) ** count <= Fraction(1, 20) < (1 - target) ** (count - 1),
                "Zero-error sample-size minimality control failed")
        result[str(target)] = {"minimum_n": count,
                               "upper_one_sided_95_at_n": 1 - 0.05 ** (1 / count),
                               "upper_one_sided_95_at_n_minus_one": 1 - 0.05 ** (1 / (count - 1))}
    return {"conditional_on_fresh_independent_identically_distributed_admitted_samples": result,
            "not_inference_from_current_fixed_panels": True}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for domain in ("synthetic", "merlin"):
        parser.add_argument(f"--{domain}-run", type=Path, required=True, help="Directory containing completion and saved stage artifacts")
        parser.add_argument(f"--{domain}-source", type=Path, required=True, help="Sealed source root containing inputs and gold_exports")
        parser.add_argument(f"--{domain}-completion-sha256", required=True, help="Independently retained expected completion digest")
    parser.add_argument("--challenge-summary", type=Path, required=True)
    parser.add_argument("--challenge-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    output = {"classification": "supplementary_saved_record_exact_risk_analysis", "seed": None,
              "seed_reason": "No sampling: exhaustive enumeration, exact rational arithmetic, deterministic ID witnesses.",
              "checker_sha256": digest(Path(__file__)),
              "environment": {"python": platform.python_version(), "polars": pl.__version__},
              "exhaustive_checks": exhaustive_check(), "domains": {}, "provenance": {}, "hypothetical_witnesses": []}
    for domain in ("synthetic", "merlin"):
        result, lineage, witnesses = audit_domain(domain, getattr(args, f"{domain}_run"),
            getattr(args, f"{domain}_source"), getattr(args, f"{domain}_completion_sha256"))
        output["domains"][domain], output["provenance"][domain] = result, lineage
        output["hypothetical_witnesses"].append(witnesses)
    output["controlled_challenge_saved_summary"] = challenge_summary(args.challenge_summary, args.challenge_sha256)
    output["hypothetical_iid_zero_error_design"] = iid_zero_error_design()
    output["assumptions"] = [
        "Risk is true grammar-invalid count divided by observed final admitted count, separately by domain.",
        "Unadjudicated corpus-silver and unknown positive records have unconstrained binary truth for the identified set.",
        "Construction-certified/source-annotated invalid records retain their frozen labels, all outside admission.",
        "Contamination budgets are hypothetical bounds on task-valid source records, not estimates from the records.",
        "No independence between admission and hidden grammar errors is assumed.",
        "Risk intervals are interval hulls; actual finite-population risk lies on the integer-count grid.",
        "At A=0 conditional admitted risk is undefined, never automatically zero.",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(output, ensure_ascii=True, indent=2) + "\n")
    print(json.dumps({"output_sha256": digest(args.output), "checker_sha256": output["checker_sha256"],
                      "exhaustive_checks": output["exhaustive_checks"],
                      "counts": {d: {k: output["domains"][d][k] for k in ("attempted", "task_valid", "task_valid_final_admitted")}
                                 for d in output["domains"]}}, indent=2))


if __name__ == "__main__":
    main()
