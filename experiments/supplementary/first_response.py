"""Supplementary count-based bounds on a first response within a released trace.

The released lesson/practice-by-lexeme counts do not record response order.
Bounds are sharp over unrestricted compatible binary orders, conditional on
these count semantics. They do not recover actual order, unaided recall or
first lifetime exposure. No application or primary experiment policy is changed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform

import numpy as np


HEADER = (
    "p_recall", "timestamp", "delta", "user_id", "learning_language",
    "ui_language", "lexeme_id", "lexeme_string", "history_seen",
    "history_correct", "session_seen", "session_correct",
)
METRICS = ("lower", "upper", "width", "session_proportion", "multiple_attempt_fraction")
RAW_SHA256 = "26cf9b33f2e9b2e8aa9a8f262a017b30699ca2f625c56a12ce699d4ea7076873"
RAW_MD5 = "0a1cae5eb7ad4b0bd9c0de91d74fcced"
RAW_BYTES = 379004009
README_SHA256 = "5f826cb353e271c16e67219ba8abc7dbc7d23d1ca59bd74833b429a738b38fb6"
DATASET_DOI = "10.7910/DVN/N8XJME"
UPSTREAM_README = (
    "https://github.com/duolingo/halflife-regression/blob/"
    "0041df0dcd436bf1b4aa7a17a020d9c670db70d8/README.md"
)


def file_identity(path: Path) -> dict:
    """Hash input bytes without persisting a local path or filename."""
    sha256, md5 = hashlib.sha256(), hashlib.md5()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            sha256.update(block)
            md5.update(block)
    return {"bytes": path.stat().st_size, "sha256": sha256.hexdigest(), "md5": md5.hexdigest()}


def authenticate(raw: Path, metadata_path: Path, readme: Path) -> tuple[dict, dict, dict]:
    """Authenticate the compressed release and pinned official count definitions."""
    identity = file_identity(raw)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))["data"]["latestVersion"]
    upstream = next(entry["dataFile"] for entry in metadata["files"]
                    if entry["dataFile"]["id"] == 3091087)
    readme_identity = file_identity(readme)
    checks = {
        "known_release_size": identity["bytes"] == RAW_BYTES,
        "known_release_sha256": identity["sha256"] == RAW_SHA256,
        "known_release_md5": identity["md5"] == RAW_MD5,
        "official_metadata_size": identity["bytes"] == upstream["filesize"],
        "official_metadata_md5": upstream["checksum"]["type"] == "MD5"
        and identity["md5"] == upstream["checksum"]["value"],
        "release_1_0": (metadata["versionNumber"], metadata["versionMinorNumber"]) == (1, 0),
        "released": metadata["versionState"] == "RELEASED",
        "metadata_cc_by_nc_4_0": "creativecommons.org/licenses/by-nc/4.0/" in metadata["termsOfUse"],
        "pinned_official_readme": readme_identity["sha256"] == README_SHA256,
    }
    if not all(checks.values()):
        raise ValueError(f"Input authentication failed: {checks}")
    return identity, checks, {
        "metadata": file_identity(metadata_path), "pinned_upstream_readme": readme_identity,
    }


@dataclass
class Totals:
    rows: int = 0
    lower: int = 0
    upper: int = 0
    mixed: int = 0
    multiple: int = 0
    attempts: int = 0
    correct: int = 0
    single: int = 0
    zero_lag: int = 0
    no_prior_exposures: int = 0
    sum_p: float = 0.0
    p_compensation: float = 0.0
    sum_ratio: float = 0.0
    ratio_compensation: float = 0.0

    def add(self, n: int, s: int, p: float, delta: int, history_seen: int) -> None:
        self.rows += 1
        self.lower += int(s == n)
        self.upper += int(s > 0)
        self.mixed += int(0 < s < n)
        self.multiple += int(n > 1)
        self.attempts += n
        self.correct += s
        self.single += int(n == 1)
        self.zero_lag += int(delta == 0)
        self.no_prior_exposures += int(history_seen == 0)
        # Preserve compensated additions and the source row order.
        for value, total_name, correction_name in (
            (p, "sum_p", "p_compensation"),
            (s / n, "sum_ratio", "ratio_compensation"),
        ):
            term = value - getattr(self, correction_name)
            old = getattr(self, total_name)
            new = old + term
            setattr(self, correction_name, (new - old) - term)
            setattr(self, total_name, new)

    def export(self) -> dict:
        return {key: value for key, value in vars(self).items() if not key.endswith("compensation")}


def sharpness_controls() -> dict:
    sequences, cases = 0, 0
    for n in range(1, 9):
        possible = {s: set() for s in range(n + 1)}
        for order in itertools.product((0, 1), repeat=n):
            sequences += 1
            possible[sum(order)].add(order[0])
        for s, attainable in possible.items():
            assert min(attainable) == max(0, s - n + 1)
            assert max(attainable) == min(1, s)
            assert max(attainable) - min(attainable) == int(0 < s < n)
            if n == 1 or s in (0, n):
                assert len(attainable) == 1
            cases += 1
    witness = [(0, 1), (1, 0)]
    assert len({(len(x), sum(x)) for x in witness}) == 1
    assert {x[0] for x in witness} == {0, 1}
    return {
        "status": "pass", "lengths": [1, 8], "sequences_exhausted": sequences,
        "count_configurations": cases,
        "mixed_witness": {"orders": witness, "same_n": 2, "same_s": 1,
                          "first_values": [x[0] for x in witness]},
        "single_attempt_and_homogeneous_width": 0,
        "aggregate_sharpness": (
            "Positive weights and independently compatible orders attain each weighted endpoint. "
            "No additional sequence restrictions are assumed. The interval gives extrema; "
            "not every interior real value need be attainable by a finite set of orders."
        ),
    }


def linear_quantile(values: np.ndarray, q: float) -> float:
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * q
    index = math.floor(position)
    fraction = position - index
    if fraction == 0:
        return ordered[index]
    return ordered[index] * (1 - fraction) + ordered[index + 1] * fraction


def scan(raw: Path, *, max_rows: int | None = None) -> tuple[dict, dict, dict[str, Totals]]:
    """Scan all languages; include German exactly when learning_language == 'de'.

    Invalid numeric/count rows are counted and excluded from aggregates. Callers
    must reject a report with any invalid rows. A limit selects a source prefix,
    never a representative sample or a complete-source result.
    """
    if max_rows is not None and (type(max_rows) is not int or max_rows <= 0):
        raise ValueError("max_rows must be a positive integer or None")
    language_rows: Counter = Counter()
    invalid: Counter = Counter()
    german_invalid: Counter = Counter()
    source_users, german_lexemes = set(), set()
    german_ui_languages: Counter = Counter()
    users: dict[str, Totals] = {}
    german = Totals()
    rows = german_raw = source_zero_lag = mismatch = 0
    max_discrepancy = 0.0
    with gzip.open(raw, "rt", encoding="utf-8", newline="") as source:
        reader = csv.reader(source)
        if tuple(next(reader, ())) != HEADER:
            raise ValueError("Unexpected raw CSV header")
        for row in itertools.islice(reader, max_rows):
            rows += 1
            if len(row) != len(HEADER):
                raise ValueError(f"Wrong field count at source data row {rows}")
            language = row[4]
            language_rows[language] += 1
            source_users.add(row[3])
            is_german = language == "de"
            german_raw += is_german
            reasons = []
            try:
                p = float(row[0])
                timestamp, delta, h_seen, h_correct, n, s = (
                    int(row[index]) for index in (1, 2, 8, 9, 10, 11)
                )
            except ValueError:
                reasons.append("numeric_parse_error")
            else:
                if not math.isfinite(p) or not 0 <= p <= 1:
                    reasons.append("invalid_probability")
                if timestamp < 0 or delta < 0:
                    reasons.append("invalid_time")
                if not 0 <= h_correct <= h_seen:
                    reasons.append("invalid_history_counts")
                if not (n > 0 and 0 <= s <= n):
                    reasons.append("invalid_session_counts")
                source_zero_lag += delta == 0
            if reasons:
                invalid["rows"] += 1
                invalid.update(reasons)
                if is_german:
                    german_invalid["rows"] += 1
                    german_invalid.update(reasons)
                continue
            discrepancy = abs(p - s / n)
            max_discrepancy = max(max_discrepancy, discrepancy)
            mismatch += discrepancy > 5e-7
            lower, upper = max(0, s - n + 1), min(1, s)
            assert lower <= s / n <= upper
            assert upper - lower == int(0 < s < n)
            if is_german:
                german.add(n, s, p, delta, h_seen)
                record = users.get(row[3])
                if record is None:
                    record = users[row[3]] = Totals()
                record.add(n, s, p, delta, h_seen)
                german_lexemes.add(row[6])
                german_ui_languages[row[5]] += 1
            if rows % 2_000_000 == 0:
                print(f"raw scan: {rows} rows", flush=True)
    return (
        {"rows": rows, "users": len(source_users), "language_rows": dict(sorted(language_rows.items())),
         "invalid_by_reason": dict(invalid), "zero_lag_rows": source_zero_lag,
         "serialized_target_disagreements_above_5e_7": mismatch,
         "maximum_serialized_target_discrepancy": max_discrepancy},
        {"raw_rows": german_raw, "users": len(users), "lexeme_ids": len(german_lexemes),
         "ui_language_rows": dict(sorted(german_ui_languages.items())),
         "invalid_by_reason": dict(german_invalid), "totals": german.export()}, users,
    )


def user_estimates(users: dict[str, Totals]) -> tuple[dict, dict]:
    if not users or any(user.rows <= 0 for user in users.values()):
        raise ValueError("At least one nonempty German user is required")
    ordered = [users[key] for key in sorted(users)]
    vectors = {
        "lower": np.array([u.lower / u.rows for u in ordered]),
        "upper": np.array([u.upper / u.rows for u in ordered]),
        "width": np.array([u.mixed / u.rows for u in ordered]),
        "session_proportion": np.array([u.sum_p / u.rows for u in ordered]),
        "multiple_attempt_fraction": np.array([u.multiple / u.rows for u in ordered]),
    }
    assert np.max(np.abs(vectors["upper"] - vectors["lower"] - vectors["width"])) < 1e-15
    generator = np.random.Generator(np.random.PCG64(771904))
    sampled = {metric: np.empty(5000) for metric in METRICS}
    for start in range(0, 5000, 20):
        indices = generator.integers(0, len(users), size=(20, len(users)), dtype=np.int64)
        for metric in METRICS:
            sampled[metric][start:start + 20] = vectors[metric][indices].mean(axis=1)
    estimates = {
        metric: {"mean": math.fsum(float(value) for value in vectors[metric]) / len(users),
                 "user_resampling_ci95": [linear_quantile(sampled[metric], q) for q in (0.025, 0.975)]}
        for metric in METRICS
    }
    return estimates, {
        "draws": 5000, "seed": 771904, "generator": "NumPy PCG64",
        "integer_dtype": "int64", "chunk_draws": 20,
        "user_order": "lexicographic raw source user ID, internal only",
        "unit": "observed German user in scan scope, equal rows within user",
        "shared_draws_for_all_metrics": True,
        "quantiles": [0.025, 0.975], "quantile_method": "independent sort and linear interpolation",
        "interpretation": (
            "Conditional empirical-user resampling stability; neither the identification interval "
            "nor external-population coverage. Independence, exchangeability and representativeness "
            "are not established. A prefix contains only each user's rows in that prefix."
        ),
    }


def summarize(source: dict, german: dict, users: dict[str, Totals]) -> dict:
    """Build aggregate-only results from an actual scan, not a saved receipt."""
    if source["invalid_by_reason"] or german["invalid_by_reason"]:
        raise ValueError("Source contains invalid numeric/count rows")
    german["equal_user"], bootstrap = user_estimates(users)
    totals = german["totals"]
    german["equal_row"] = {name: totals[field] / totals["rows"] for name, field in (
        ("lower", "lower"), ("upper", "upper"), ("width", "mixed"),
        ("session_proportion", "sum_p"), ("exact_session_proportion", "sum_ratio"),
        ("multiple_attempt_fraction", "multiple"),
    )}
    german["attempt_weighted_session_success"] = totals["correct"] / totals["attempts"]
    german["additional_within_session_attempts"] = totals["attempts"] - totals["rows"]
    return {"source": source, "german": german, "bootstrap": bootstrap}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="Original compressed release, SHA-256 pinned in code")
    parser.add_argument("--metadata", type=Path, required=True, help="Official Dataverse API dataset JSON, release 1.0")
    parser.add_argument("--readme", type=Path, required=True, help="Pinned official upstream README")
    parser.add_argument("--out", type=Path, required=True, help="Fresh aggregate JSON output path")
    parser.add_argument("--max-rows", type=int, help="Smoke check only: scan this many original source rows")
    args = parser.parse_args(argv)
    if args.max_rows is not None and args.max_rows <= 0:
        parser.error("--max-rows must be positive")
    if args.out.exists():
        raise FileExistsError("Use a fresh output path")
    identity, authentication, supporting_inputs = authenticate(args.raw, args.metadata, args.readme)
    print("Compressed release and official count definitions authenticated", flush=True)
    result = summarize(*scan(args.raw, max_rows=args.max_rows))
    result.update({
        "schema_version": 1,
        "analysis": "supplementary_first_response_bounds",
        "status": "complete_raw_scan" if args.max_rows is None else "raw_prefix_smoke_check",
        "input": identity, "authentication": authentication, "supporting_inputs": supporting_inputs,
        "source_definition": {
            "doi": DATASET_DOI, "release": "1.0", "dataverse_file_id": 3091087,
            "upstream_readme": UPSTREAM_README, "german_inclusion": "learning_language == 'de'",
            "row": "released lesson/practice-by-lexeme trace, not an individual response",
            "session_seen": "number of exposures in the current lesson/practice",
            "session_correct": "number correct in the current lesson/practice",
            "p_recall": "serialized success proportion for the current lesson/practice",
        },
        "sharpness_controls": sharpness_controls(),
        "estimand": {
            "row": "first binary response within a compatible order for one released trace",
            "assumptions": ["binary count semantics", "unrestricted independent within-trace orders"],
            "not_identified": ["actual response order", "first lifetime exposure", "unaided recall", "causal learning effect"],
            "lower_formula": "max(0, s - n + 1) = 1[s == n]",
            "upper_formula": "min(1, s) = 1[s > 0]",
            "weighting": "mean over observed German users of that user's mean over German rows",
            "width_formula": "mean over users of their fraction of rows with 0 < s < n",
            "limitation": "Additional response-process sequence restrictions may narrow these count-compatible outer bounds.",
        },
        "descriptive_threshold": {
            "width": 0.02,
            "width_above_threshold": result["german"]["equal_user"]["width"]["mean"] > 0.02,
            "resampling_lower_above_threshold": result["german"]["equal_user"]["width"]["user_resampling_ci95"][0] > 0.02,
            "scope": "Descriptive convention only; no predictive, causal or primary experiment decision.",
        },
        "execution": {
            "python": platform.python_version(), "numpy": np.__version__,
            "code": file_identity(Path(__file__)), "raw_passes": 1,
            "source_rows_limit": args.max_rows,
            "raw_rows_or_user_identifiers_exported": False,
        },
        "validity": {"all_numeric_support_valid": True},
    })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as target:
        target.write(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "source_rows": result["source"]["rows"],
                      "german_rows": result["german"]["raw_rows"], "german_users": result["german"]["users"],
                      "equal_user": result["german"]["equal_user"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
