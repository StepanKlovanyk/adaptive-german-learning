"""Exploratory reachability at fixed realized introduction cardinality.

For the saved simulator, unintroduced units have recall probability zero and
introduced units have probability at most one. Thus retained value K <= I.
The signed shortfall K_comparator - I_proposed is an obstruction to catching
the observed comparator by recall improvement alone at that fixed I. It is
neither a causal quota effect nor a prediction for a rerun with changed I.

Run with explicit --runs-root, --learner-source and --output paths. Inputs are
authenticated against the original experiment's immutable SHA-256 identities;
the learner source is checked as bytes, never imported or executed.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics

import numpy as np
import polars as pl

POLICIES = ("proposed", "leitner", "fixed")
SCENARIOS = (
    "all_cold", "budget_1200", "budget_300", "half_life_multiplier",
    "missed_practice", "power_curve", "primary_nested_family", "variable_duration",
)
PARQUET_HASHES = dict(zip(SCENARIOS, (
    "9fe47a9ce4af77a3df3098b29020f040dac4b73887916df8b1036dd9fbd7e504",
    "585920a4327ee15c463f4fb7595e4ec67d1b6a0f8d1f89b2a0bf209a81a8ddf3",
    "6f6c60eefc87bfee271a9cd37a9f293ac7e3565bd328e4835b3d935801fa007e",
    "f4421ebbfda50b5746c77ddd431e8e13f934662ea91ee17b95b9ea505daa9a20",
    "fc12348367d30499a52610303816094cb00b5a82bf7ee831380f9253c8a86a2d",
    "4f91359a310e6d16ec3169ee7bb4029f81137a8f010a7205906ada05d34ef5e5",
    "770e889adc48757ef530c7b06d9955d4271273a5d627affeb6bfa40f6e9281b5",
    "8d92285ee2c4c71913b2cdbf0a254c33a4b0832371d98e84d446bbe3e2a92004",
), strict=True))
LEARNER_SOURCE_SHA256 = "4fe9712f56f4ccaf44625706c44e88981641c1130af013a5095efded5679a81a"
SEED = 884021
BOOTSTRAP_DRAWS = 5000
ENDPOINT_SCHEMA = {
    "learner": pl.Int64, "policy": pl.String, "scenario": pl.String,
    "day": pl.Int64, "retained": pl.Float64, "above_target": pl.Int64,
    "introduced": pl.Int64, "total_failures": pl.Int64,
    "review_seconds": pl.Float64, "new_seconds": pl.Float64,
    "total_used": pl.Float64, "total_unused": pl.Float64, "backlog": pl.Int64,
    "initial_observation_sha256": pl.String, "initial_truth_sha256": pl.String,
    "final_checkpoint_sha256": pl.String, "factor": pl.Float64,
    "actions": pl.Int64, "time_violations": pl.Int64, "anti_loop_violations": pl.Int64,
    "true_half_life_catalog_mean": pl.Float64, "true_half_life_lower_count": pl.Int64,
    "true_half_life_upper_count": pl.Int64, "candidate_duration_mean": pl.Float64,
    "sampled_candidate_encounters": pl.Int64, "actual_review_duration_mean": pl.Float64,
    "actual_introduction_duration_mean": pl.Float64,
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def authenticate(path: Path, expected_sha256: str) -> None:
    require(digest(path) == expected_sha256, f"SHA-256 mismatch: {path.name}")


def endpoint_path(scenario: str) -> Path:
    require(scenario in SCENARIOS, "Unknown scenario")
    run = ("simulation-primary-registered" if scenario == "primary_nested_family"
           else "simulation-sensitivity-recovered")
    return Path(run) / scenario / "endpoints.parquet"


def validate_rows(rows: list[dict], scenario: str, n_learners: int) -> dict[int, dict]:
    """Require complete, unique paired policies and common initial states."""
    groups: dict[int, dict] = {}
    for row in rows:
        require(set(row) == set(ENDPOINT_SCHEMA), "Endpoint columns differ")
        require(type(row["day"]) is int and row["day"] == 90
                and row["scenario"] == scenario, "Wrong scenario/day")
        learner, policy = row["learner"], row["policy"]
        require(type(learner) is int and learner >= 0 and policy in POLICIES,
                "Invalid endpoint identity")
        count, value = row["introduced"], row["retained"]
        require(type(count) is int and 0 <= count <= 500, "Invalid introduced count")
        require(type(value) in (int, float) and math.isfinite(value)
                and 0 <= value <= count, "Impossible probability sum")
        require(type(row["total_used"]) in (int, float)
                and math.isfinite(row["total_used"]) and row["total_used"] >= 0,
                "Invalid total used time")
        for key in ("time_violations", "anti_loop_violations"):
            require(type(row[key]) is int and row[key] == 0, "Endpoint violation")
        require(policy not in groups.setdefault(learner, {}), "Duplicate endpoint")
        groups[learner][policy] = row
    require(sorted(groups) == list(range(n_learners)), "Unexpected complete learner support")
    for group in groups.values():
        require(set(group) == set(POLICIES), "Missing paired policy")
        for key in ("initial_observation_sha256", "initial_truth_sha256"):
            hashes = {row[key] for row in group.values()}
            require(len(hashes) == 1, "Unequal paired initial hashes")
            value = next(iter(hashes))
            require(isinstance(value, str) and len(value) == 64
                    and set(value) <= set("0123456789abcdef"), "Invalid initial hash")
    return groups


def load_endpoints(path: Path, scenario: str, expected_sha256: str,
                   n_learners: int) -> dict[int, dict]:
    authenticate(path, expected_sha256)
    frame = pl.read_parquet(path)
    require(dict(frame.schema) == ENDPOINT_SCHEMA, "Endpoint schema differs")
    return validate_rows(frame.to_dicts(), scenario, n_learners)


def components(a: dict, b: dict) -> dict:
    """Comparator minus focal; two substitution paths averaged descriptively."""
    ia, ib = a["introduced"], b["introduced"]
    ka, kb = a["retained"], b["retained"]
    base = dict(ceiling_shortfall=kb - ia, observed_retained_difference=kb - ka)
    base["positive_part_ceiling_shortfall"] = max(0., base["ceiling_shortfall"])
    if not ia or not ib:
        return base
    ra, rb = ka / ia, kb / ib
    coverage_first, retention_after = (ib - ia) * ra, ib * (rb - ra)
    retention_first, coverage_after = ia * (rb - ra), (ib - ia) * rb
    coverage = (coverage_first + coverage_after) / 2
    retention = (retention_after + retention_first) / 2
    residual = abs(math.fsum((coverage, retention, ka, -kb)))
    if residual >= 1e-10:
        raise ArithmeticError("Decomposition identity failed")
    return dict(**base, coverage_component=coverage, conditional_retention_component=retention,
                coverage_first=coverage_first, retention_after_coverage=retention_after,
                retention_first=retention_first, coverage_after_retention=coverage_after,
                identity_residual=residual)


def counterexample() -> dict:
    """Exact witness: identical factual endpoints, opposite quota effects."""
    half, quarter = Fraction(1, 2), Fraction(1, 4)

    def first_model(a, i):
        return half + quarter * a

    def second_model(a, i):
        return max(Fraction(0), min(Fraction(1),
                   half + Fraction(3, 5) * a - Fraction(7, 20) * (i - 1)))

    factual, effects = [], []
    for model in (first_model, second_model):
        endpoints = [(1 + a, model(a, 1 + a), (1 + a) * model(a, 1 + a)) for a in (0, 1)]
        factual.append([[str(v) for v in point] for point in endpoints])
        effects.append(2 * model(0, 2) - model(0, 1))
    if factual[0] != factual[1] or effects != [Fraction(1, 2), Fraction(-1, 5)]:
        raise ArithmeticError("Counterexample failed")
    return dict(factual_endpoints=factual[0], symmetric_coverage="5/8",
                symmetric_retention="3/8", intervention_effects=[str(v) for v in effects],
                scope="Authored mathematical nonidentification witness, not a fitted learner model")


def quantile_scalar(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def wilson(count: int, n: int) -> list[float]:
    z = 1.959963984540054
    p, divisor = count / n, 1 + z * z / n
    center = (p + z * z / (2 * n)) / divisor
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / divisor
    return [center - radius, center + radius]


def summarize(values: list, indices: np.ndarray, *, family: bool = False) -> dict:
    """Resample whole learners, excluding only undefined zero-I ratios."""
    valid = [float(value) for value in values if value is not None]
    if len(valid) == len(values):
        draws = np.asarray(valid)[indices].mean(axis=1)
    else:
        samples = np.asarray([np.nan if v is None else v for v in values])[indices]
        counts = np.sum(~np.isnan(samples), axis=1)
        draws = np.nansum(samples, axis=1)[counts > 0] / counts[counts > 0]
    result = dict(mean=math.fsum(valid) / len(valid) if valid else None, n=len(valid),
                  sd=statistics.stdev(valid) if len(valid) > 1 else None,
                  min=min(valid) if valid else None, max=max(valid) if valid else None,
                  ci95=np.quantile(draws, [.025, .975], method="linear").tolist()
                  if len(draws) else None)
    if family:
        result["family_ci975"] = (np.quantile(draws, [.0125, .9875], method="linear").tolist()
                                  if len(draws) else None)
    if len(valid) != len(values):
        result.update(n_excluded=len(values) - len(valid), valid_bootstrap_draws=len(draws))
    return result


def analyze_scenario(groups: dict[int, dict], indices: np.ndarray, *, primary: bool) -> dict:
    learners = sorted(groups)
    n = len(learners)
    item = dict(n_learners=n, n_policy_rows=n * len(POLICIES),
                paired_initial_hashes_equal=True, policies={}, contrasts={})
    for policy in POLICIES:
        ordered = [groups[i][policy] for i in learners]
        item["policies"][policy] = {
            "introduced": summarize([r["introduced"] for r in ordered], indices),
            "retained": summarize([r["retained"] for r in ordered], indices),
            "retention_given_introduced": summarize(
                [r["retained"] / r["introduced"] if r["introduced"] else None for r in ordered], indices),
            "total_used_seconds": summarize([r["total_used"] for r in ordered], indices),
        }
    for comparator in ("leitner", "fixed"):
        values = [components(groups[i]["proposed"], groups[i][comparator]) for i in learners]
        contrast = {}
        for field in ("ceiling_shortfall", "positive_part_ceiling_shortfall",
                      "observed_retained_difference", "coverage_component", "conditional_retention_component"):
            contrast[field] = summarize([v.get(field) for v in values], indices,
                                        family=field == "ceiling_shortfall")
        for path, first, second in (("path_coverage_first", "coverage_first", "retention_after_coverage"),
                                   ("path_retention_first", "coverage_after_retention", "retention_first")):
            contrast[path] = dict(coverage=summarize([v.get(first) for v in values], indices),
                                  retention=summarize([v.get(second) for v in values], indices))
        count = sum(v["ceiling_shortfall"] > 0 for v in values)
        contrast["impossible_at_fixed_introduced_count"] = dict(
            count=count, denominator=n, fraction=count / n, wilson_ci95=wilson(count, n))
        residuals = [v["identity_residual"] for v in values if "identity_residual" in v]
        contrast["max_identity_error"] = max(residuals) if residuals else None
        if primary:
            raw = [v["ceiling_shortfall"] for v in values]
            scalar_draws = [math.fsum(raw[int(i)] for i in draw) / n for draw in indices]
            scalar_ci = [quantile_scalar(scalar_draws, p) for p in (.0125, .025, .975, .9875)]
            summary = contrast["ceiling_shortfall"]
            vector_ci = [summary["family_ci975"][0], *summary["ci95"], summary["family_ci975"][1]]
            error = max(abs(a - b) for a, b in zip(scalar_ci, vector_ci, strict=True))
            if error >= 1e-10:
                raise ArithmeticError("Scalar bootstrap mismatch")
            contrast["scalar_fsum_bootstrap_check"] = dict(
                draws=len(indices), quantiles=scalar_ci, max_error=error)
        item["contrasts"][comparator + "_minus_proposed"] = contrast
    return item


def run(runs_root: Path, learner_source: Path) -> dict:
    authenticate(learner_source, LEARNER_SOURCE_SHA256)
    result = dict(
        status="exploratory fixed-cardinality analysis of saved endpoints",
        environment=dict(python=platform.python_version(), numpy=np.__version__, polars=pl.__version__),
        analysis_sha256=digest(Path(__file__)),
        protocol=dict(seed=SEED, generator="NumPy PCG64", draws=BOOTSTRAP_DRAWS,
            index_dtype="int32", ordering=list(SCENARIOS), learner_order="ascending integer",
            shared_indices_per_scenario=True, quantile="linear", ci95=[.025, .975],
            two_comparator_marginal_ci975=[.0125, .9875],
            family_coverage_note="Each mean interval is nominal 97.5%; Bonferroni across the two means targets approximate 95% joint coverage, not 97.5% joint coverage. This does not cover all scenarios or Wilson intervals jointly.",
            interpretation="Conditional virtual-learner Monte Carlo; no human or model-fitting uncertainty"),
        assumptions=dict(
            bound="K=sum(exposed probabilities)<=I; unintroduced probabilities are zero",
            scope="Fixed realized introduction cardinality, not a causal quota benefit or a rerun with changed introductions",
            decomposition="Descriptive symmetric endpoint identity, not causal mediation",
            nonpositive_shortfall="No obstruction from this bound; attainability is not established"),
        source_semantics=dict(sha256=LEARNER_SOURCE_SHA256,
            checked_lines="learner.py:33-42 and 55-58; zero-before-exposure and probability-sum probe",
            source_executed=False),
        controls=dict(constructive_counterexample=counterexample()), inputs={}, scenarios={})
    rng = np.random.Generator(np.random.PCG64(SEED))
    for scenario in SCENARIOS:
        relative = endpoint_path(scenario)
        path = runs_root / relative
        n = 500 if scenario == "primary_nested_family" else 200
        groups = load_endpoints(path, scenario, PARQUET_HASHES[scenario], n)
        result["inputs"][scenario] = dict(path=relative.as_posix(),
            sha256=PARQUET_HASHES[scenario], bytes=path.stat().st_size)
        indices = rng.integers(0, n, size=(BOOTSTRAP_DRAWS, n), dtype=np.int32)
        result["scenarios"][scenario] = analyze_scenario(
            groups, indices, primary=scenario == "primary_nested_family")
    result["verification"] = dict(
        policy_rows=sum(s["n_policy_rows"] for s in result["scenarios"].values()),
        paired_comparator_rows=sum(2 * s["n_learners"] for s in result["scenarios"].values()),
        endpoint_hashes_authenticated=True, complete_schema_and_pairing_checked=True,
        simulator_rerun=False)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True,
                        help="Directory containing the original primary and sensitivity run directories")
    parser.add_argument("--learner-source", type=Path, required=True,
                        help="Original learner.py whose bytes establish the bound's simulator premise")
    parser.add_argument("--output", type=Path, required=True, help="Destination JSON report")
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(f"Output already exists: {args.output}")
    result = run(args.runs_root, args.learner_source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(result["verification"], sort_keys=True))


if __name__ == "__main__":
    main()
