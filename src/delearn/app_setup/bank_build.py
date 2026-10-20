"""Production orchestration for the local ``dlab app build-bank`` command."""

from __future__ import annotations

import bz2
import csv
import json
import os
import sqlite3
import sys
import unicodedata
from collections import Counter
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import Field

from delearn.api.content import CertifiedBank
from delearn.api.models import BankBundle, BankEntry, Material
from delearn.app_setup.bank_config import BankBuildConfig, load_build_config
from delearn.app_setup.bank_corpus import TargetAwareCorpus
from delearn.domain.contracts import ID, Exercise, Strict, TaskBankItem, require
from delearn.generation.checks import LanguageToolCheck, RulePolicy, SpacyAnalyzer
from delearn.generation.lexicon import LocalParadigms
from delearn.generation.corpus import TatoebaIndex
from delearn.generation.ledger import Ledger
from delearn.generation.llm import PortableClient, ReplayCache, Route
from delearn.generation.models import Target
from delearn.generation.service import GenerationService
from delearn.repro import digest, sha256
from delearn.storage.database import migrate
from delearn.storage.repository import Store


class ReservationRecord(Strict):
    cluster_id: ID
    normalized_sentence_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    source_record_id: ID


def _read_reservation(path: Path) -> tuple[dict[str, str], set[str]]:
    by_id: dict[str, str] = {}
    hashes: set[str] = set()
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        record = ReservationRecord.model_validate_json(line)
        prior = by_id.get(record.source_record_id)
        require(
            prior is None or prior == record.normalized_sentence_sha256,
            f"Reservation repeats an ID with conflicting sentence hashes (line {line_number})",
        )
        by_id[record.source_record_id] = record.normalized_sentence_sha256
        hashes.add(record.normalized_sentence_sha256)
    require(bool(by_id), "Corpus reservation must not be empty")
    return by_id, hashes


def _normalized_sentence_sha256(sentence: str) -> str:
    normalized = unicodedata.normalize("NFC", " ".join(sentence.split()))
    return digest(normalized)


def expand_reservation(
    reservation_path: Path, detailed_path: Path
) -> tuple[set[str], dict]:
    """Expand selected sentence IDs to every exact normalized-sentence duplicate."""
    reserved_by_id, reserved_hashes = _read_reservation(reservation_path)
    expanded = set(reserved_by_id)
    found_ids: set[str] = set()
    found_hashes: set[str] = set()
    with bz2.open(detailed_path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.reader(stream, delimiter="\t"):
            require(
                len(row) == 6 and row[0].isdigit(),
                "Unexpected detailed Tatoeba export schema",
            )
            sid, language, sentence, _, _, _ = row
            sentence_hash = None
            if sid in reserved_by_id or language == "deu":
                sentence_hash = _normalized_sentence_sha256(sentence)
            if sid in reserved_by_id:
                require(
                    sentence_hash == reserved_by_id[sid],
                    "Reserved record text differs from its frozen normalized-sentence hash",
                )
                found_ids.add(sid)
            if language != "deu":
                continue
            if sentence_hash in reserved_hashes:
                expanded.add(sid)
                found_hashes.add(sentence_hash)
    missing_ids = set(reserved_by_id) - found_ids
    missing_hashes = reserved_hashes - found_hashes
    report = {
        "reservation_records": len(reserved_by_id),
        "present_reserved_ids": len(found_ids),
        "absent_reserved_ids": len(missing_ids),
        "missing_reserved_ids_sha256": digest(sorted(missing_ids)),
        "matched_normalized_hashes": len(found_hashes),
        "unmatched_normalized_hashes": len(missing_hashes),
        "unmatched_normalized_hashes_sha256": digest(sorted(missing_hashes)),
        "source_reservation_sha256": sha256(reservation_path),
        "reservation_clusters": len(
            {
                record.cluster_id
                for line in reservation_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
                for record in [ReservationRecord.model_validate_json(line)]
            }
        ),
        "normalized_sentence_hashes": len(reserved_hashes),
        "expanded_reserved_ids": len(expanded),
        "duplicate_ids_matched": len(expanded - set(reserved_by_id)),
        "expanded_reserved_ids_sha256": digest(sorted(expanded)),
    }
    return expanded, report


def _artifact_inventory(manifest: dict) -> tuple[dict[str, str], set[str]]:
    """Read the frozen resource manifest's nested artifact inventory."""
    raw = manifest.get("provenance", {}).get("artifacts")
    require(
        isinstance(raw, (list, dict)) and bool(raw),
        "Resource manifest provenance.artifacts inventory is required",
    )
    by_name: dict[str, str] = {}
    hashes: set[str] = set()
    entries = raw.items() if isinstance(raw, dict) else enumerate(raw)
    for key, value in entries:
        if isinstance(value, str):
            name, artifact_hash = str(key), value
        elif isinstance(value, dict):
            name = str(
                value.get("filename")
                or value.get("name")
                or value.get("path")
                or value.get("url")
                or key
            )
            artifact_hash = value.get("sha256") or value.get("hash")
        else:
            continue
        if isinstance(artifact_hash, str) and len(artifact_hash) == 64:
            by_name[Path(name.split("?")[0]).name] = artifact_hash
            hashes.add(artifact_hash)
    require(bool(hashes), "Resource manifest artifact hashes are missing")
    return by_name, hashes


def _verify_inputs(config: BankBuildConfig, paths: dict[str, Path]) -> dict:
    outputs = [paths[name].resolve() for name in ("database", "bundle", "corpus_index")]
    inputs = {
        path.resolve()
        for name, path in paths.items()
        if name not in {"database", "bundle", "corpus_index"}
    }
    require(
        len(set(outputs)) == len(outputs),
        "Database, bundle and corpus index paths must be distinct",
    )
    require(
        not inputs.intersection(outputs),
        "Output paths must not overwrite input resources",
    )
    for label in (
        "dictionary_database",
        "dictionary_manifest",
        "corpus_index",
        "corpus_detailed",
        "corpus_cc0",
        "corpus_manifest",
        "reservation",
        "runtime_config",
    ):
        if label == "corpus_index":
            continue
        require(paths[label].is_file(), f"Configured {label} file is missing")
    require(
        sha256(paths["dictionary_database"]) == config.dictionary.database_sha256,
        "Dictionary database hash mismatch",
    )
    require(
        sha256(paths["dictionary_manifest"]) == config.dictionary.manifest_sha256,
        "Dictionary manifest hash mismatch",
    )
    require(
        sha256(paths["corpus_detailed"]) == config.corpus.detailed_sha256,
        "Detailed corpus hash mismatch",
    )
    require(
        sha256(paths["corpus_cc0"]) == config.corpus.cc0_sha256,
        "CC0 corpus hash mismatch",
    )
    require(
        sha256(paths["corpus_manifest"]) == config.corpus.manifest_sha256,
        "Corpus manifest hash mismatch",
    )

    manifest = json.loads(paths["corpus_manifest"].read_text(encoding="utf-8"))
    require(
        "tatoeba" in str(manifest.get("dataset", "")).casefold(),
        "Corpus manifest is not the pinned Tatoeba resource manifest",
    )
    manifest_release = manifest.get("upstream_release") or manifest.get(
        "provenance", {}
    ).get("upstream_release")
    require(
        manifest_release == config.corpus.release,
        "Corpus release differs from its manifest",
    )
    artifacts, artifact_hashes = _artifact_inventory(manifest)
    for path_key, expected_hash in (
        ("corpus_detailed", config.corpus.detailed_sha256),
        ("corpus_cc0", config.corpus.cc0_sha256),
    ):
        source_name = paths[path_key].name
        listed_hash = artifacts.get(source_name)
        require(
            expected_hash in artifact_hashes
            and (listed_hash is None or listed_hash == expected_hash),
            f"{source_name} is not identified by the corpus manifest provenance inventory",
        )
    require(
        paths["database"] != paths["bundle"], "Database and bundle paths must differ"
    )
    require(
        paths["database"]
        not in {
            paths["dictionary_database"],
            paths["corpus_detailed"],
            paths["corpus_cc0"],
        },
        "Application database must not overwrite an input resource",
    )
    return {
        "dictionary_database_sha256": config.dictionary.database_sha256,
        "dictionary_manifest_sha256": config.dictionary.manifest_sha256,
        "corpus_detailed_sha256": config.corpus.detailed_sha256,
        "corpus_cc0_sha256": config.corpus.cc0_sha256,
        "corpus_manifest_sha256": config.corpus.manifest_sha256,
        "corpus_release": config.corpus.release,
    }


def _index_metadata(path: Path) -> dict:
    db_uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(db_uri, uri=True)) as db:
        rows = [row[0] for row in db.execute("SELECT body FROM metadata")]
    require(len(rows) == 1, "Corpus index metadata is missing or ambiguous")
    return json.loads(rows[0])


def _build_or_check_index(
    config: BankBuildConfig, paths: dict[str, Path], reserved_ids: set[str]
) -> dict:
    path = paths["corpus_index"]
    if not path.exists():
        metadata = TatoebaIndex.build(
            path,
            paths["corpus_detailed"],
            paths["corpus_cc0"],
            detailed_sha256=config.corpus.detailed_sha256,
            cc0_sha256=config.corpus.cc0_sha256,
            release=config.corpus.release,
            reserved_ids=reserved_ids,
        )
    else:
        metadata = _index_metadata(path)
        require(
            metadata.get("detailed_sha256") == config.corpus.detailed_sha256
            and metadata.get("cc0_sha256") == config.corpus.cc0_sha256
            and metadata.get("release") == config.corpus.release,
            "Existing corpus index uses different pinned inputs",
        )
        require(
            metadata.get("reserved_ids_sha256") == digest(sorted(reserved_ids)),
            "Existing corpus index has a different reservation; inspect it before rebuilding",
        )
    return metadata


def _runtime(path: Path) -> tuple[Decimal, Route, Route, str, RulePolicy]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    require(
        set(raw)
        == {"cap_usd", "generator", "judge", "languagetool_url", "languagetool_policy"},
        "Runtime config has missing or unexpected top-level fields",
    )
    cap = Decimal(raw["cap_usd"])
    require(
        cap.is_finite() and cap > 0, "Runtime cap must be a positive finite decimal"
    )
    generator = Route.model_validate(raw["generator"])
    judge = Route.model_validate(raw["judge"])
    policy_raw = raw["languagetool_policy"]
    require(
        set(policy_raw)
        == {
            "blocking_rules",
            "blocking_categories",
            "nonblocking_rules",
            "nonblocking_categories",
            "server_version",
        },
        "LanguageTool policy has missing or unexpected fields",
    )
    policy = RulePolicy(
        **{
            key: frozenset(value) if key != "server_version" else value
            for key, value in policy_raw.items()
        }
    )
    require(
        generator.actual_model != "configure-actual-generator-model"
        and judge.actual_model != "configure-actual-judge-model",
        "Replace example model identities before dispatch",
    )
    require(
        generator.tariff.snapshot_id != "illustrative-not-a-provider-quote"
        and judge.tariff.snapshot_id != "illustrative-not-a-provider-quote",
        "Replace example tariffs before dispatch",
    )
    return cap, generator, judge, raw["languagetool_url"], policy


def _validate_compilation(
    targets: list[Target], materials: dict[str, Material], report: dict
) -> dict[str, dict]:
    require(bool(targets), "Curriculum compiler returned no targets")
    target_ids = [target.target_id for target in targets]
    require(
        len(target_ids) == len(set(target_ids)),
        "Curriculum compiler returned duplicate target IDs",
    )
    require(
        set(materials) == set(target_ids),
        "Every target requires exactly one compiled material",
    )
    hints = report.get("retrieval_hints")
    require(
        isinstance(hints, dict) and set(hints) == set(target_ids),
        "Compiler retrieval_hints must cover every target exactly",
    )
    for target in targets:
        material = materials[target.target_id]
        require(
            material.manifest_sha256 == target.dictionary_manifest_sha256,
            "Target and compiled material dictionary manifests differ",
        )
        require(
            all(
                cell.cell_id in {c.cell_id for c in material.cells}
                for cell in target.cells
            ),
            "Target key cells are absent from its material",
        )
    return hints


def _export_bundle(store: Store, path: Path) -> tuple[BankBundle, dict]:
    entries = []
    with store.connection() as db:
        require(
            db.execute("PRAGMA integrity_check").fetchone()[0] == "ok",
            "Database integrity check failed",
        )
        require(
            db.execute("PRAGMA foreign_key_check").fetchone() is None,
            "Database foreign-key check failed",
        )
        rows = db.execute(
            "SELECT i.body,i.exercise,m.body AS material,a.status "
            "FROM active_items a "
            "JOIN items i USING(item_id,revision) "
            "JOIN app_materials m USING(item_id,revision) "
            "WHERE a.status='ready' ORDER BY i.item_id,i.revision"
        ).fetchall()
    for row in rows:
        item = TaskBankItem.model_validate_json(row[0])
        exercise = Exercise.model_validate_json(row[1])
        material = Material.model_validate_json(row[2])
        require(
            item.status == "ready" and row[3] == "ready",
            "Only active ready app-material entries may be exported",
        )
        material.validate_for(item, exercise)
        entries.append(BankEntry(item=item, exercise=exercise, material=material))
    bundle = BankBundle(entries=entries)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + uuid4().hex)
    try:
        temporary.write_text(
            json.dumps(
                bundle.model_dump(mode="json"),
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return bundle, {"entries": len(entries), "sha256": sha256(path)}


def _format_and_coverage(bundle: BankBundle, ledger_report: dict, minimum: int) -> dict:
    stored_formats = {
        skill: {"type_form": 0, "multiple_choice": 0}
        for skill in ledger_report["coverage"]
    }
    available_formats = {
        skill: {"type_form": 0, "multiple_choice": 0}
        for skill in ledger_report["coverage"]
    }
    for entry in bundle.entries:
        skill = entry.item.target_skill
        stored_formats[skill][entry.exercise.format] += 1
        available_formats[skill]["type_form"] += 1
        if entry.exercise.format == "multiple_choice":
            available_formats[skill]["multiple_choice"] += 1
    coverage = ledger_report["coverage"]
    shortfalls = {
        skill: {
            "actual": coverage.get(skill, 0),
            "required": minimum,
            "missing": max(0, minimum - coverage.get(skill, 0)),
        }
        for skill in coverage
        if coverage.get(skill, 0) < minimum
    }
    pending_reasons = Counter(
        job["reason"] or job["status"]
        for job in ledger_report["jobs"]
        if job["status"] != "ready"
    )
    return {
        "coverage_distinct_contexts_by_skill": coverage,
        "minimum_contexts_per_skill": minimum,
        "coverage_shortfalls": shortfalls,
        "stored_template_counts_by_skill": stored_formats,
        "available_format_counts_by_skill": available_formats,
        "skills_without_available_multiple_choice": sorted(
            skill
            for skill, counts in available_formats.items()
            if counts["multiple_choice"] == 0
        ),
        "pending_reasons": dict(sorted(pending_reasons.items())),
        "build_status": "complete" if not shortfalls else "partial_coverage",
    }


def execute_build(
    config_path: Path,
    *,
    mode: Literal["off", "live", "record", "replay_only"] = "off",
    cache: Path | None = None,
) -> dict:
    """Compile, retrieve, run the ordinary cascade, and export validated active entries."""
    require(mode in {"off", "live", "record", "replay_only"}, "Unsupported build mode")
    if mode in {"record", "replay_only"}:
        require(
            cache is not None, "Record/replay mode requires a private cache directory"
        )
    config, paths = load_build_config(config_path)
    pinned_inputs = _verify_inputs(config, paths)
    cap, generator, judge, languagetool_url, policy = _runtime(paths["runtime_config"])

    # Import lazily so app-bank construction stays independent of model setup.
    from delearn.app_setup.bank_curriculum import compile_curriculum

    targets, materials, compiler_report = compile_curriculum(config, paths)
    hints = _validate_compilation(targets, materials, compiler_report)
    worst_target_micro = 4 * (generator.maximum + judge.maximum)
    worst_case_micro = worst_target_micro * len(targets)
    preflight = {
        "commitment_kind": "conservative_operational_reservation_not_invoice_guarantee",
        "target_count": len(targets),
        "worst_case_usd_if_every_target_misses_corpus": str(
            Decimal(worst_case_micro) / Decimal(1_000_000)
        ),
        "maximum_usd_per_target_with_generation": str(
            Decimal(worst_target_micro) / Decimal(1_000_000)
        ),
        "maximum_usd_per_target_with_corpus_candidates": str(
            Decimal(4 * judge.maximum) / Decimal(1_000_000)
        ),
        "cap_usd": str(cap),
        "mode": mode,
    }
    print(
        json.dumps({"app_bank_cost_preflight": preflight}, sort_keys=True),
        file=sys.stderr,
        flush=True,
    )

    reserved_ids, reservation_report = expand_reservation(
        paths["reservation"], paths["corpus_detailed"]
    )
    index_report = _build_or_check_index(config, paths, reserved_ids)

    migrate(paths["database"])
    store = Store(paths["database"])
    ledger = Ledger(store)
    ledger.configure(cap)
    corpus = TargetAwareCorpus(
        TatoebaIndex(paths["corpus_index"]), hints, reserved_ids=reserved_ids
    )
    adapter = CertifiedBank(materials)
    service = GenerationService(
        store,
        corpus,
        SpacyAnalyzer(paradigms=LocalParadigms(
            paths["dictionary_database"], database_sha256=config.dictionary.database_sha256,
            manifest_sha256=config.dictionary.manifest_sha256)),
        LanguageToolCheck(policy, languagetool_url),
        PortableClient(
            ledger, mode=mode, cache=ReplayCache(cache) if cache is not None else None
        ),
        generator,
        judge,
        reserved_ids=reserved_ids,
        prepare=adapter.prepare,
        on_publish=adapter.publish,
    )
    for target in targets:
        job_id = digest({"cohort": config.cohort, "target": target.identity})
        ledger.enqueue(job_id, config.cohort, target)
        service.run(job_id)

    ledger_report = ledger.report(config.cohort)
    bundle, bundle_report = _export_bundle(store, paths["bundle"])
    summary = _format_and_coverage(
        bundle, ledger_report, config.minimum_contexts_per_skill
    )
    retrieval = corpus.report()
    target_skill = {target.target_id: target.constraint.skill for target in targets}
    retrieval_by_skill = {skill: Counter() for skill in ledger_report["coverage"]}
    for target_id, counts in retrieval.items():
        skill = target_skill[target_id]
        for name, count in counts.items():
            retrieval_by_skill[skill][name] += count
    compiler_summary = {
        key: value for key, value in compiler_report.items() if key != "retrieval_hints"
    }
    return {
        "schema_version": "1.0",
        "cohort": config.cohort,
        "mode": mode,
        "target_count": len(targets),
        "pinned_inputs": pinned_inputs,
        "reservation": reservation_report,
        "corpus_index": {
            "release": index_report.get("release"),
            "indexed": index_report.get("counts", {}).get("indexed"),
            "reserved_ids_sha256": index_report.get("reserved_ids_sha256"),
        },
        "compiler": compiler_summary,
        "retrieval_filter_counts_by_target": retrieval,
        "retrieval_filter_counts_by_skill": {
            skill: dict(sorted(counts.items()))
            for skill, counts in sorted(retrieval_by_skill.items())
        },
        "generation": ledger_report,
        "cost_estimate": {
            "commitment_kind": "conservative_operational_reservation_not_invoice_guarantee",
            "worst_case_usd_if_every_target_misses_corpus": str(
                Decimal(worst_case_micro) / Decimal(1_000_000)
            ),
            "corpus_candidate_only_usd_per_target": str(
                Decimal(4 * judge.maximum) / Decimal(1_000_000)
            ),
            "generator_plus_judge_usd_per_target": str(
                Decimal(worst_target_micro) / Decimal(1_000_000)
            ),
            "cap_usd": str(cap),
        },
        "bundle": bundle_report,
        **summary,
    }
