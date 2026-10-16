"""Full-byte-preserving acquisition audit, with explicit German exclusion evidence."""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import re
from itertools import islice
from pathlib import Path

import numpy as np
import polars as pl

from delearn.data.duolingo import COLUMNS, INTEGER_COLUMNS, SCHEMA, numeric_reasons, numeric_valid, parse_lexeme, source_tag_map
from delearn.data.fetch import validate_file
from delearn.repro import ROOT, ResourceManifest, Run, config, load_json, save_json, sha256


def materialize(raw: Path, destination: Path) -> pl.LazyFrame:
    """A lossless row selector and raw-record digest accompany typed columnar data."""
    destination.mkdir(parents=True, exist_ok=False)
    row_id = 0
    with gzip.open(raw, "rt", encoding="utf-8", newline="") as source:
        header = source.readline()
        if tuple(next(csv.reader([header]))) != COLUMNS:
            raise ValueError("Expected the exact documented 12-column CSV header")
        while lines := list(islice(source, 250_000)):
            # Dataset records are one physical line. A multiline/malformed record fails
            # rather than silently shifting source IDs or inventing row boundaries.
            batch = pl.read_csv(io.BytesIO((header + "".join(lines)).encode("utf-8")), schema_overrides={k: pl.String for k in COLUMNS}, infer_schema=False)
            if batch.height != len(lines) or batch.columns != list(COLUMNS):
                raise ValueError("Unexpected CSV record boundaries")
            batch = batch.with_columns(
                pl.Series("source_row_id", range(row_id, row_id + len(lines)), dtype=pl.UInt64),
                pl.Series("raw_record_sha256", [hashlib.sha256(line.rstrip("\r\n").encode("utf-8")).hexdigest() for line in lines]),
                *[pl.col(k).cast(v, strict=False) for k, v in SCHEMA.items() if v != pl.String],
                *[pl.col(k).is_null().alias("missing_" + k) for k in COLUMNS],
                *[(pl.col(k).is_not_null() & pl.col(k).cast(v, strict=False).is_null()).alias("type_error_" + k) for k, v in SCHEMA.items() if v != pl.String],
            )
            batch.write_parquet(destination / f"part-{row_id:09d}.parquet")
            row_id += len(lines)
    return pl.scan_parquet(destination / "*.parquet")


def collect(frame: pl.LazyFrame) -> pl.DataFrame:
    return frame.collect(engine="streaming")


def distribution(values: np.ndarray) -> dict:
    finite = values[np.isfinite(values)]
    return {"n": len(values), "nonfinite": int(len(values) - len(finite)), "min": float(finite.min()) if len(finite) else None, "max": float(finite.max()) if len(finite) else None, "quantiles": dict(zip(["0", "0.25", "0.5", "0.75", "0.9", "0.99", "1"], map(float, np.quantile(finite, [0, .25, .5, .75, .9, .99, 1])))) if len(finite) else {}, "zero_count": int(np.count_nonzero(finite == 0))}


def full_history_audit(frame: pl.LazyFrame, languages: list[str], destination: Path) -> dict:
    """Bound memory by language; every source unit is still audited."""
    summaries = {}
    for language in sorted(languages):
        if not isinstance(language, str) or not re.fullmatch(r"[a-z]{2,3}", language):
            raise ValueError("Invalid source language identifier")
        keys = ["user_id", "lexeme_id"]
        ordered = collect(frame.filter(pl.col("learning_language") == language).select("user_id", "lexeme_id", "timestamp", "source_row_id", "history_seen", "history_correct", "session_seen", "session_correct").sort("user_id", "lexeme_id", "timestamp", "source_row_id"))
        ordered = ordered.with_columns(*[pl.col(k).shift(1).over(keys).alias("prior_" + k) for k in ("timestamp", "history_seen", "history_correct", "session_seen", "session_correct")]).with_columns(
            (pl.col("timestamp") > pl.col("prior_timestamp")).alias("strict"),
            (pl.col("timestamp") == pl.col("prior_timestamp")).alias("tied"),
            (pl.col("history_seen") - pl.col("prior_history_seen") - pl.col("prior_session_seen")).alias("seen_gap"),
            (pl.col("history_correct") - pl.col("prior_history_correct") - pl.col("prior_session_correct")).alias("correct_gap"),
        )
        bad = ordered.filter(pl.col("strict") & ((pl.col("seen_gap") < 0) | (pl.col("correct_gap") < 0)))
        bad.write_parquet(destination / f"history-{language}-inconsistencies.parquet")
        summaries[language] = {
            "rows": ordered.height, "strict_transitions": ordered["strict"].sum(), "tied_transitions": ordered["tied"].sum(),
            "insufficient_increment_rows": bad.height,
            "decreasing_seen_rows": ordered.filter(pl.col("strict") & (pl.col("history_seen") < pl.col("prior_history_seen"))).height,
            "decreasing_correct_rows": ordered.filter(pl.col("strict") & (pl.col("history_correct") < pl.col("prior_history_correct"))).height,
            "unobserved_activity_rows": ordered.filter(pl.col("strict") & ((pl.col("seen_gap") > 0) | (pl.col("correct_gap") > 0))).height,
            "seen_gap": distribution(ordered.filter(pl.col("strict"))["seen_gap"].to_numpy().astype(float)),
            "correct_gap": distribution(ordered.filter(pl.col("strict"))["correct_gap"].to_numpy().astype(float)),
        }
    return summaries


def audit(run: Run) -> dict:
    cfg = config()
    recipe = load_json(ROOT / cfg["data"]["manifest"])
    raw = ROOT / recipe["path"]
    metadata_path = ROOT / "data/raw/duolingo/dataverse.json"
    meta = load_json(metadata_path)
    files = meta["data"]["latestVersion"]["files"]
    metadata = next(f["dataFile"] for f in files if f["dataFile"]["id"] == recipe["file_id"])
    validate_file(raw, metadata, recipe["sha256"])
    run.log("Verified compressed bytes and upstream MD5; reading every original row without filtering.")
    frame = materialize(raw, ROOT / "data/interim" / run.run_id)
    totals = collect(frame.select(pl.len().alias("rows"), pl.col("user_id").n_unique().alias("users"), pl.col("lexeme_id").n_unique().alias("lexeme_ids"), pl.col("lexeme_string").n_unique().alias("lexeme_strings"), pl.col("timestamp").min().alias("timestamp_min"), pl.col("timestamp").max().alias("timestamp_max"))).row(0, named=True)
    run.log(f"Full input counts: {totals}")
    missing = collect(frame.select(pl.col("missing_" + k).sum().alias(k) for k in COLUMNS)).row(0, named=True)
    type_errors = collect(frame.select(pl.col("type_error_" + k).sum().alias(k) for k in SCHEMA if SCHEMA[k] != pl.String)).row(0, named=True)
    invalid = collect(frame.filter(~numeric_valid()))
    invalid.write_parquet(run.path / "impossible_rows.parquet")
    duplicate_groups = collect(frame.group_by("raw_record_sha256").agg(pl.len().alias("multiplicity")).filter(pl.col("multiplicity") > 1))
    duplicate_count = int((duplicate_groups["multiplicity"] - 1).sum())
    duplicate_groups.write_parquet(run.path / "duplicate_groups.parquet")
    cross_tab = collect(frame.group_by("learning_language", "ui_language").agg(pl.len().alias("rows")).sort("learning_language", "ui_language"))
    cross_tab.write_parquet(run.path / "language_counts.parquet")
    differences = collect(frame.select((pl.col("p_recall") - pl.col("session_correct") / pl.col("session_seen")).abs().alias("difference")))["difference"].to_numpy()
    target = distribution(differences)
    target["above_serialization_tolerance"] = int(np.count_nonzero(differences > 5e-7))
    collect(frame.filter((pl.col("p_recall") - pl.col("session_correct") / pl.col("session_seen")).abs() > 5e-7)).write_parquet(run.path / "target_disagreements.parquet")
    lag = collect(frame.select("delta"))["delta"].to_numpy()
    time_groups = collect(frame.group_by("user_id", "timestamp").agg(pl.len().alias("n")).select((pl.col("n") > 1).sum().alias("tied_groups"), (pl.col("n") - 1).sum().alias("rows_after_first_in_timestamp_group"))).row(0, named=True)
    backwards = collect(frame.select((pl.col("timestamp").diff().over("user_id") < 0).sum().alias("backwards_rows_in_original_order"))).row(0, named=True)
    multiplicity = collect(frame.group_by("user_id", "timestamp", "lexeme_id").agg(pl.len().alias("n")).filter(pl.col("n") > 1))
    multiplicity.write_parquet(run.path / "event_multiplicities.parquet")
    all_history = full_history_audit(frame, cross_tab["learning_language"].unique().to_list(), run.path)
    german = collect(frame.filter(pl.col("learning_language") == "de"))
    german = german.with_columns(pl.col("raw_record_sha256").is_duplicated().alias("in_duplicate_group"))
    repeated = german.sort("source_row_id").with_columns(pl.col("raw_record_sha256").is_first_distinct().not_().alias("later_exact_duplicate"))
    exclusions = []
    for row in repeated.filter((~numeric_valid()) | pl.col("later_exact_duplicate")).iter_rows(named=True):
        reasons = numeric_reasons(row)
        if row["later_exact_duplicate"]:
            reasons.append("later_exact_duplicate")
        exclusions.append({"source_row_id": row["source_row_id"], "raw_record_sha256": row["raw_record_sha256"], "reasons": reasons})
    exclusion_schema = {"source_row_id": pl.UInt64, "raw_record_sha256": pl.String, "reasons": pl.List(pl.String)}
    ledger = pl.DataFrame(exclusions, schema=exclusion_schema)
    ledger.write_parquet(run.path / "exclusions.parquet")
    retained = repeated.filter(numeric_valid() & ~pl.col("later_exact_duplicate"))
    identities = {"rows": german.height, "retained_rows": retained.height, "excluded_rows": ledger.height, "users": german["user_id"].n_unique(), "lexeme_ids": german["lexeme_id"].n_unique(), "lexeme_strings": german["lexeme_string"].n_unique(), "language_lexeme_strings": german.select(pl.struct("learning_language", "lexeme_string").n_unique()).item()}
    tag_map = source_tag_map(ROOT / "vendor/hlr_reference/lexeme_reference.txt")
    # Parse each distinct string once; then weight every observation, not just vocabulary.
    lexemes = collect(frame.group_by("lexeme_string").agg(pl.len().alias("rows"))).sort("lexeme_string")
    parsed = {row["lexeme_string"]: parse_lexeme(row["lexeme_string"], tag_map) for row in lexemes.iter_rows(named=True)}
    tag_rows: dict[str, int] = {}
    parser_stats = {"malformed_rows": 0, "no_surface_rows": 0, "wildcard_rows": 0, "unmapped_rows": 0}
    for row in lexemes.iter_rows(named=True):
        p = parsed[row["lexeme_string"]]
        n = row["rows"]
        parser_stats["malformed_rows"] += n * (p.status != "parsed")
        parser_stats["no_surface_rows"] += n * (p.surface is None and p.status == "parsed")
        parser_stats["wildcard_rows"] += n * bool(p.wildcard_tags)
        parser_stats["unmapped_rows"] += n * bool(p.unmapped_tags)
        for tag in p.unmapped_tags:
            tag_rows[tag] = tag_rows.get(tag, 0) + n
    german_lexemes = german["lexeme_string"].unique().to_list()
    german_parser = {"malformed_rows": 0, "no_surface_rows": 0, "wildcard_rows": 0, "unmapped_rows": 0}
    for row in german.group_by("lexeme_string").len().iter_rows(named=True):
        p, n = parsed[row["lexeme_string"]], row["len"]
        german_parser["malformed_rows"] += n * (p.status != "parsed")
        german_parser["no_surface_rows"] += n * (p.surface is None and p.status == "parsed")
        german_parser["wildcard_rows"] += n * bool(p.wildcard_tags)
        german_parser["unmapped_rows"] += n * bool(p.unmapped_tags)
    identities["lemmas"] = len({(parsed[s].pos, parsed[s].lemma) for s in german_lexemes if parsed[s].lemma is not None})
    mapping = german.select("lexeme_id", "lexeme_string").unique()
    mapping.write_parquet(run.path / "german_lexeme_mapping.parquet")
    id_conflicts = mapping.group_by("lexeme_id").len().filter(pl.col("len") > 1).height
    string_aliases = mapping.group_by("lexeme_string").len().filter(pl.col("len") > 1).height
    full_mapping = collect(frame.select("learning_language", "lexeme_id", "lexeme_string").unique())
    full_mapping.sort("learning_language", "lexeme_id", "lexeme_string").write_parquet(run.path / "full_lexeme_mapping.parquet")
    full_language_strings = full_mapping.select("learning_language", "lexeme_string").unique().height
    full_string_aliases = full_mapping.group_by("lexeme_string").agg(pl.col("lexeme_id").n_unique().alias("ids"), pl.col("learning_language").n_unique().alias("languages")).filter(pl.col("ids") > 1).sort("lexeme_string")
    full_string_aliases.write_parquet(run.path / "full_string_aliases.parquet")
    # Histories are diagnostics, never a repair or exclusion rule. Adjacent rows in
    # identical timestamp groups are marked separately because ordering is unknown.
    ordered = german.sort("user_id", "lexeme_id", "timestamp", "source_row_id")
    keys = ["user_id", "lexeme_id"]
    ordered = ordered.with_columns(
        pl.col("timestamp").shift(1).over(keys).alias("previous_timestamp"),
        *[pl.col(k).shift(1).over(keys).alias("previous_" + k) for k in ("history_seen", "history_correct", "session_seen", "session_correct")],
    ).with_columns(
        (pl.col("timestamp") > pl.col("previous_timestamp")).alias("strict_transition"),
        (pl.col("timestamp") == pl.col("previous_timestamp")).alias("tied_transition"),
        (pl.col("history_seen") - pl.col("previous_history_seen") - pl.col("previous_session_seen")).alias("seen_gap"),
        (pl.col("history_correct") - pl.col("previous_history_correct") - pl.col("previous_session_correct")).alias("correct_gap"),
    )
    history = {"scope": "German raw rows, user and raw lexeme_id, adjacent chronological rows; ties reported separately", "strict_transitions": ordered["strict_transition"].sum(), "tied_transitions": ordered["tied_transition"].sum()}
    for k in ("seen", "correct"):
        history[k + "_gap"] = distribution(ordered.filter(pl.col("strict_transition"))[k + "_gap"].to_numpy().astype(float))
    inconsistent = ordered.filter(pl.col("strict_transition") & ((pl.col("seen_gap") < 0) | (pl.col("correct_gap") < 0)))
    inconsistent.write_parquet(run.path / "history_inconsistencies.parquet")
    history["insufficient_increment_rows"] = inconsistent.height
    history["decreasing_seen_rows"] = ordered.filter(pl.col("strict_transition") & (pl.col("history_seen") < pl.col("previous_history_seen"))).height
    history["decreasing_correct_rows"] = ordered.filter(pl.col("strict_transition") & (pl.col("history_correct") < pl.col("previous_history_correct"))).height
    history["unobserved_activity_rows"] = ordered.filter(pl.col("strict_transition") & ((pl.col("seen_gap") > 0) | (pl.col("correct_gap") > 0))).height
    for key in ("strict_transitions", "tied_transitions", "insufficient_increment_rows", "decreasing_seen_rows", "decreasing_correct_rows", "unobserved_activity_rows"):
        if history[key] != all_history["de"][key]:
            raise ValueError("Full-language and German history diagnostics disagree")
    save_json(run.path / "history_examples.json", inconsistent.sort("seen_gap", "source_row_id").select("source_row_id", "user_id", "lexeme_id", "timestamp", "previous_timestamp", "history_seen", "previous_history_seen", "previous_session_seen", "history_correct", "previous_history_correct", "previous_session_correct", "seen_gap", "correct_gap").head(20).to_dicts())
    findings = {
        "schema_version": "1.0", "model_claims_status": "blocked_pending_owner_review" if inconsistent.height else "not_evaluated",
        "findings": [
            {"check": "cumulative_history_transitions", "severity": "blocking_for_model_claims", "count": inconsistent.height, "resolution": "Source counters do not always equal previous counters plus previous session. Cause is unverified; possible resets or source logging semantics are hypotheses, not established facts. Preserve every numeric-valid German row, do not synthesize activity or reset personal histories. Independent raw-CSV verification recounts the diagnostics. Owner must resolve before model claims.", "approved_by": None, "approved_at": None},
            {"check": "left_truncation", "severity": "limitation", "resolution": "Observed-window personal aggregates start at zero. Source unit histories can predate the observation window."},
            {"check": "unmapped_tags", "severity": "limitation", "resolution": "Source reference omits several German case and inflection tags. Omit them under the frozen documented-map policy; do not infer them from word forms. A documented map revision must precede feature freeze."},
            {"check": "compound_or_malformed_lexemes", "severity": "limitation", "resolution": "Simple anchored grammar deliberately abstains on compounds and other unsupported structures. Retain rows as explicit unknown_lemma stratum; no linguistic coordinates fabricated."},
            {"check": "exact_duplicates", "severity": "information", "count": duplicate_count, "resolution": "Full reference input unchanged. German exclusions use only the frozen numeric-invalid and later-exact-record rules."},
        ],
    }
    save_json(run.path / "findings.json", findings)
    expected = cfg["data"]["expected"]
    checks = {"rows": totals["rows"] == expected["rows"], "german_rows": identities["rows"] == expected["german_rows"], "german_users": identities["users"] == expected["german_users"], "german_lexemes": identities["lexeme_ids"] == expected["german_lexemes"]}
    # Stratified deterministic sample: ordinary German observations plus first
    # wildcard and first no-surface observation; all selectors are source IDs.
    rng = np.random.Generator(np.random.PCG64(31415))
    ids = set()
    sorted_german = german.sort("source_row_id")
    wildcard_ids = [row["source_row_id"] for row in sorted_german.select("source_row_id", "lexeme_string").iter_rows(named=True) if parsed[row["lexeme_string"]].wildcard_tags]
    no_surface_ids = [row["source_row_id"] for row in sorted_german.select("source_row_id", "lexeme_string").iter_rows(named=True) if parsed[row["lexeme_string"]].surface is None and parsed[row["lexeme_string"]].status == "parsed"]
    if wildcard_ids:
        ids.add(wildcard_ids[0])
    if no_surface_ids:
        ids.add(no_surface_ids[0])
    while len(ids) < 20:
        ids.add(int(sorted_german["source_row_id"][int(rng.integers(0, german.height))]))
    sample = []
    with gzip.open(raw, "rt", encoding="utf-8", newline="") as source:
        next(source)
        for row_id, line in enumerate(source):
            if row_id in ids:
                fields = dict(zip(COLUMNS, next(csv.reader([line])), strict=True))
                typed = sorted_german.filter(pl.col("source_row_id") == row_id).select(COLUMNS).row(0, named=True)
                sample.append({"source_row_id": row_id, "raw_csv": line.rstrip("\r\n"), "raw_fields": fields, "parsed_numeric": typed, "parsed_lexeme": parsed[fields["lexeme_string"]].record()})
            if len(sample) == 20:
                break
    save_json(run.path / "sample_rows.json", sample)
    for row in sample:
        run.log(f"ROW {row['source_row_id']} RAW {row['raw_csv']}\nPARSED {row['parsed_numeric']} LEXEME {row['parsed_lexeme']}")
    result = {"schema_version": "1.0", "run_id": run.run_id, "source_manifest_sha256": sha256(ROOT / cfg["data"]["manifest"]), "dataset_sha256": sha256(raw), "compressed_bytes": raw.stat().st_size, "schema": {"columns": list(COLUMNS), "types": {k: str(v) for k, v in SCHEMA.items()}, "missing": missing, "type_errors": type_errors}, "full": totals, "german": identities, "expected": expected, "expected_checks": checks, "bounds": {"impossible_rows": invalid.height}, "targets": target, "time": {**time_groups, **backwards, "lag_seconds": distribution(lag), "zero_lag_share": float(np.mean(lag == 0)), "german_timestamp_min": german["timestamp"].min(), "german_timestamp_max": german["timestamp"].max(), "german_lag_seconds": distribution(german["delta"].to_numpy())}, "identity": {"exact_duplicate_rows": duplicate_count, "duplicate_groups": duplicate_groups.height, "same_user_time_lexeme_groups": multiplicity.height, "same_user_time_lexeme_extra_rows": int((multiplicity["n"] - 1).sum()), "german_lexeme_id_to_multiple_strings": id_conflicts, "german_string_to_multiple_ids": string_aliases, "full_language_lexeme_strings": full_language_strings, "full_string_to_multiple_ids": full_string_aliases.height, "full_cross_language_string_aliases": full_string_aliases.filter(pl.col("languages") > 1).height}, "parser": {"full": parser_stats, "german": german_parser, "unmapped_tag_row_counts": dict(sorted(tag_rows.items())), "tag_map_source": "vendor/hlr_reference/lexeme_reference.txt", "tag_map_source_sha256": sha256(ROOT / "vendor/hlr_reference/lexeme_reference.txt"), "unmapped_policy": "Omitted until documented in a versioned map; never guessed from surface."}, "history": history, "history_all_languages": all_history, "language_cross_tab": cross_tab.to_dicts(), "exclusions": {"rows": ledger.height, "by_reason": {reason: sum(reason in row["reasons"] for row in exclusions) for reason in sorted({r for row in exclusions for r in row["reasons"]})}}, "reference_input": "All original rows, original order, no filtering or transformation of compressed input.", "modern_input": "German numeric-valid rows minus later exact raw-record duplicates; no hidden history or identity filtering.", "count_resolution": "Expected counts all matched independently; German raw ID/string identities are one-to-one. Full raw string counts collapse some distinct source IDs, as shown by the German/full denominators; reference keeps raw IDs unchanged.", "model_claims_status": findings["model_claims_status"], "model_execution": "not_run"}
    save_json(run.path / "audit.json", result)
    parent_path = ROOT / "data/raw/duolingo/resource.json"
    parent = ResourceManifest.model_validate(load_json(parent_path))
    (run.path / "duolingo.parent.resource.json").write_bytes(parent_path.read_bytes())
    audited_resource = parent.model_copy(update={"row_counts": {"full": totals["rows"], "german_raw": german.height, "german_retained": retained.height, "german_users": identities["users"], "german_lexemes": identities["lexeme_ids"]}, "filtering_counts_by_reason": result["exclusions"]["by_reason"], "parent_manifest_hash": sha256(parent_path), "provenance": {**parent.provenance, "audit_run": run.run_id, "audit_sha256": sha256(run.path / "audit.json")}})
    save_json(run.path / "duolingo.audited.resource.json", audited_resource.model_dump())
    processed = ROOT / "data/processed/e1"
    processed.mkdir(parents=True, exist_ok=True)
    retained.select("source_row_id", *COLUMNS).write_parquet(processed / "german.parquet")
    (run.path / "german.parquet").write_bytes((processed / "german.parquet").read_bytes())
    ledger.write_parquet(processed / "exclusions.parquet")
    save_json(processed / "audit.json", result)
    processed_manifest = {"run_id": run.run_id, "source_manifest_sha256": result["source_manifest_sha256"], "raw_sha256": recipe["sha256"], "rows": retained.height, "files": {name: sha256(processed / name) for name in ("german.parquet", "exclusions.parquet", "audit.json")}}
    save_json(processed / "manifest.json", processed_manifest)
    save_json(run.path / "processed_manifest.json", processed_manifest)
    run.log(f"German counts: {identities}; expected checks: {checks}")
    run.log(f"Bounds: {invalid.height} impossible rows; exact duplicates: {duplicate_count}; target differences above tolerance: {target['above_serialization_tolerance']}")
    run.log(f"History diagnostics: {history}")
    run.exclusions = result["exclusions"]
    if not all(checks.values()):
        raise ValueError("Expected count mismatch: investigate before proceeding")
    return result
