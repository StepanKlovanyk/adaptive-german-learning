"""Conservative, source-linked extraction of Kaikki German paradigm candidates."""
from __future__ import annotations

import gzip
import hashlib
import json
import random
import re
import sqlite3
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote

from delearn.linguistics.resources import verify_frozen_resource
from delearn.repro import ROOT, Run, load_json, save_json, sha256

SUPPORTED_POS = {"noun", "name", "verb", "adj"}
COVERAGE = {"enumerated", "partial", "unknown"}
TAG_FEATURES = {
    "nominative": ("case", "Nom"),
    "accusative": ("case", "Acc"),
    "dative": ("case", "Dat"),
    "genitive": ("case", "Gen"),
    "singular": ("number", "Sing"),
    "plural": ("number", "Plur"),
    "masculine": ("gender", "Masc"),
    "feminine": ("gender", "Fem"),
    "neuter": ("gender", "Neut"),
    "present": ("tense", "Pres"),
    "past": ("tense", "Past"),
    "imperative": ("mood", "Imp"),
    "indicative": ("mood", "Ind"),
    "subjunctive": ("mood", "Subj"),
    "participle-2": ("verb_form", "ParticipleII"),
    "infinitive": ("verb_form", "Infinitive"),
    "strong": ("inflection_class", "strong"),
    "weak": ("inflection_class", "weak"),
    "mixed": ("inflection_class", "mixed"),
    "comparative": ("degree", "Comp"),
    "superlative": ("degree", "Sup"),
    "positive": ("degree", "Pos"),
    "first-person": ("person", "1"),
    "second-person": ("person", "2"),
    "third-person": ("person", "3"),
}
AUXILIARY_TAGS = {"auxiliary", "auxiliary-verb"}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _nfc(value: str) -> str:
    return unicodedata.normalize("NFC", value)


def coverage_status(forms: Iterable[dict[str, Any]], *, explicit_complete: bool = False) -> str:
    """Only explicit completeness evidence may label a paradigm enumerated."""
    if explicit_complete:
        return "enumerated"
    return "partial" if any(True for _ in forms) else "unknown"


def canonical_features(tags: list[str]) -> dict[str, Any]:
    values: dict[str, set[str]] = {}
    unmapped: set[str] = set()
    for tag in tags:
        feature = TAG_FEATURES.get(tag.casefold())
        if feature is None:
            unmapped.add(tag)
        else:
            key, value = feature
            values.setdefault(key, set()).add(value)
    result: dict[str, Any] = {
        key: sorted(items) if len(items) > 1 else next(iter(items))
        for key, items in sorted(values.items())
    }
    if unmapped:
        result["unmapped_tags"] = sorted(unmapped)
    return result


def _as_candidates(value: Any, field: str) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        candidate = _nfc(value.strip())
        return {candidate} if candidate else set()
    if isinstance(value, list):
        out: set[str] = set()
        for item in value:
            if not isinstance(item, str):
                raise ValueError(f"{field} candidates must be strings")
            candidate = _nfc(item.strip())
            if candidate:
                out.add(candidate)
        return out
    raise ValueError(f"{field} must be a string, list of strings, or null")


def _is_auxiliary(tags: list[str]) -> bool:
    return any(tag.casefold() in AUXILIARY_TAGS for tag in tags)


def _schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA foreign_keys = ON;
        CREATE TABLE lexicon_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE lemma (
            lemma_id INTEGER PRIMARY KEY,
            language_code TEXT NOT NULL,
            pos TEXT NOT NULL,
            lemma TEXT NOT NULL,
            coverage TEXT NOT NULL CHECK (coverage IN ('enumerated', 'partial', 'unknown')),
            auxiliary_candidates_json TEXT NOT NULL,
            UNIQUE(language_code, pos, lemma)
        );
        CREATE TABLE source_record (
            dataset TEXT NOT NULL,
            release TEXT NOT NULL,
            record_id INTEGER NOT NULL,
            artifact_sha256 TEXT NOT NULL,
            license_id TEXT NOT NULL,
            attribution TEXT NOT NULL,
            source_uri TEXT NOT NULL,
            source_word TEXT NOT NULL,
            source_pos TEXT NOT NULL,
            source_line_sha256 TEXT NOT NULL,
            coverage TEXT NOT NULL CHECK (coverage IN ('enumerated', 'partial', 'unknown')),
            PRIMARY KEY(dataset, release, record_id)
        );
        CREATE TABLE form_cell (
            cell_id INTEGER PRIMARY KEY,
            lemma_id INTEGER NOT NULL REFERENCES lemma(lemma_id),
            surface TEXT NOT NULL,
            normalized_surface TEXT NOT NULL,
            features_json TEXT NOT NULL,
            article_candidates_json TEXT NOT NULL,
            auxiliary_candidates_json TEXT NOT NULL,
            UNIQUE(lemma_id, normalized_surface, features_json)
        );
        CREATE TABLE source_form (
            cell_id INTEGER NOT NULL REFERENCES form_cell(cell_id),
            dataset TEXT NOT NULL,
            release TEXT NOT NULL,
            record_id INTEGER NOT NULL,
            form_index INTEGER NOT NULL,
            raw_tags_json TEXT NOT NULL,
            unmapped_tags_json TEXT NOT NULL,
            article_candidates_json TEXT NOT NULL,
            auxiliary_candidates_json TEXT NOT NULL,
            raw_form_json TEXT NOT NULL,
            PRIMARY KEY(cell_id, dataset, release, record_id, form_index),
            FOREIGN KEY(dataset, release, record_id)
                REFERENCES source_record(dataset, release, record_id)
        );
        CREATE INDEX form_cell_surface_idx ON form_cell(normalized_surface);
        CREATE INDEX form_cell_lemma_idx ON form_cell(lemma_id);
        CREATE INDEX source_form_record_idx ON source_form(record_id, form_index);
        """
    )


def _merge_candidates(existing_json: str, candidates: set[str]) -> str:
    existing = set(json.loads(existing_json))
    return _json(sorted(existing | candidates))


def _best_coverage(old: str, new: str) -> str:
    rank = {"unknown": 0, "partial": 1, "enumerated": 2}
    if old not in COVERAGE or new not in COVERAGE:
        raise ValueError("Invalid coverage value")
    return old if rank[old] >= rank[new] else new


def _extract(raw_path: Path, db_path: Path, resource: dict[str, Any]) -> dict[str, Any]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = db_path.with_suffix(db_path.suffix + ".building")
    if temp_path.exists():
        temp_path.unlink()
    connection = sqlite3.connect(temp_path)
    connection.execute("PRAGMA journal_mode = OFF")
    connection.execute("PRAGMA synchronous = OFF")
    _schema(connection)
    release = resource["upstream_release"]
    artifact_hash = resource["sha256s"][0]
    license_id = resource["license_id"]
    entry_template = resource["provenance"]["metadata"]["entry_url_template"]
    counts: Counter[str] = Counter()
    try:
        with gzip.open(raw_path, "rb") as stream:
            for record_id, raw_line in enumerate(stream, start=1):
                counts["lines_scanned"] += 1
                line = raw_line.rstrip(b"\r\n")
                if not line:
                    raise ValueError(f"Blank JSONL record at line {record_id}")
                try:
                    record = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(f"Invalid Kaikki JSONL record at line {record_id}") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"Kaikki record at line {record_id} is not an object")
                if record.get("lang_code") != "de" or record.get("pos") not in SUPPORTED_POS:
                    continue
                counts["german_records"] += 1
                word, pos = record.get("word"), record.get("pos")
                if not isinstance(word, str) or not word.strip():
                    raise ValueError(f"German record at line {record_id} has no valid word")
                lemma = _nfc(word)
                forms_value = record.get("forms")
                if forms_value is None:
                    forms: list[dict[str, Any]] = []
                elif isinstance(forms_value, list):
                    forms = forms_value
                else:
                    raise ValueError(f"German record at line {record_id} has invalid forms")
                status = coverage_status(forms)
                source_uri = entry_template.replace("{word}", quote(lemma, safe=""))
                attribution = f"Wiktionary contributors; German entry: {source_uri}; normalized from Kaikki/Wiktextract."
                connection.execute(
                    "INSERT INTO lemma(language_code, pos, lemma, coverage, auxiliary_candidates_json) "
                    "VALUES('de', ?, ?, ?, '[]') ON CONFLICT(language_code, pos, lemma) DO NOTHING",
                    (pos, lemma, status),
                )
                lemma_id = connection.execute(
                    "SELECT lemma_id FROM lemma WHERE language_code='de' AND pos=? AND lemma=?", (pos, lemma)
                ).fetchone()[0]
                old_status = connection.execute("SELECT coverage FROM lemma WHERE lemma_id=?", (lemma_id,)).fetchone()[0]
                connection.execute("UPDATE lemma SET coverage=? WHERE lemma_id=?", (_best_coverage(old_status, status), lemma_id))
                connection.execute(
                    "INSERT INTO source_record VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        "kaikki", release, record_id, artifact_hash, license_id, attribution, source_uri,
                        word, pos, hashlib.sha256(line).hexdigest(), status,
                    ),
                )
                counts[f"records_pos_{pos}"] += 1
                if not forms:
                    counts["records_without_forms"] += 1
                for form_index, form in enumerate(forms):
                    if not isinstance(form, dict):
                        raise ValueError(f"Form {form_index} in Kaikki line {record_id} is not an object")
                    surface = form.get("form")
                    if not isinstance(surface, str) or not surface:
                        raise ValueError(f"Form {form_index} in Kaikki line {record_id} has no surface string")
                    tags_value = form.get("tags", [])
                    if tags_value is None:
                        tags_value = []
                    if not isinstance(tags_value, list) or any(not isinstance(tag, str) for tag in tags_value):
                        raise ValueError(f"Form {form_index} in Kaikki line {record_id} has invalid tags")
                    tags = list(tags_value)
                    features = canonical_features(tags)
                    unmapped = features.get("unmapped_tags", [])
                    article_candidates = _as_candidates(form.get("article"), "article")
                    auxiliary_candidates = {_nfc(surface).casefold()} if _is_auxiliary(tags) else set()
                    normalized_surface = _nfc(surface)
                    features_json = _json(features)
                    connection.execute(
                        "INSERT INTO form_cell(lemma_id, surface, normalized_surface, features_json, "
                        "article_candidates_json, auxiliary_candidates_json) VALUES(?, ?, ?, ?, '[]', '[]') "
                        "ON CONFLICT(lemma_id, normalized_surface, features_json) DO NOTHING",
                        (lemma_id, surface, normalized_surface, features_json),
                    )
                    cell_id = connection.execute(
                        "SELECT cell_id FROM form_cell WHERE lemma_id=? AND normalized_surface=? AND features_json=?",
                        (lemma_id, normalized_surface, features_json),
                    ).fetchone()[0]
                    existing = connection.execute(
                        "SELECT article_candidates_json, auxiliary_candidates_json FROM form_cell WHERE cell_id=?",
                        (cell_id,),
                    ).fetchone()
                    connection.execute(
                        "UPDATE form_cell SET article_candidates_json=?, auxiliary_candidates_json=? WHERE cell_id=?",
                        (
                            _merge_candidates(existing[0], article_candidates),
                            _merge_candidates(existing[1], auxiliary_candidates),
                            cell_id,
                        ),
                    )
                    if auxiliary_candidates:
                        old_aux = connection.execute(
                            "SELECT auxiliary_candidates_json FROM lemma WHERE lemma_id=?", (lemma_id,)
                        ).fetchone()[0]
                        connection.execute(
                            "UPDATE lemma SET auxiliary_candidates_json=? WHERE lemma_id=?",
                            (_merge_candidates(old_aux, auxiliary_candidates), lemma_id),
                        )
                    connection.execute(
                        "INSERT INTO source_form VALUES(?, 'kaikki', ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            cell_id, release, record_id, form_index, _json(tags), _json(unmapped),
                            _json(sorted(article_candidates)), _json(sorted(auxiliary_candidates)), _json(form),
                        ),
                    )
                    if article_candidates:
                        counts["article_bearing_source_forms"] += 1
                    if auxiliary_candidates:
                        counts["auxiliary_candidate_source_forms"] += 1
                    counts[f"source_forms_pos_{pos}"] += 1
                if record_id % 5000 == 0:
                    connection.commit()
                    counts["progress_records"] = record_id
        connection.commit()
        connection.execute("INSERT INTO lexicon_meta VALUES('schema_version', '1.0')")
        connection.execute("INSERT INTO lexicon_meta VALUES('dataset', 'kaikki')")
        connection.execute("INSERT INTO lexicon_meta VALUES('release', ?)", (release,))
        connection.execute("INSERT INTO lexicon_meta VALUES('artifact_sha256', ?)", (artifact_hash,))
        connection.execute("INSERT INTO lexicon_meta VALUES('license_id', ?)", (license_id,))
        connection.execute("INSERT INTO lexicon_meta VALUES('coverage_policy', 'Kaikki does not assert complete paradigms; observed forms are partial and absent form evidence is unknown.')")
        connection.commit()
        counts_by_pos = {
            pos: count for pos, count in connection.execute("SELECT pos, COUNT(*) FROM lemma GROUP BY pos ORDER BY pos")
        }
        cells_by_pos = {
            pos: count
            for pos, count in connection.execute(
                "SELECT l.pos, COUNT(f.cell_id) FROM lemma l LEFT JOIN form_cell f ON f.lemma_id=l.lemma_id "
                "GROUP BY l.pos ORDER BY l.pos"
            )
        }
        ambiguous_article_cells = sum(
            len(json.loads(article_json)) > 1
            for (article_json,) in connection.execute("SELECT article_candidates_json FROM form_cell")
        )
        verbs_with_two_auxiliaries = sum(
            len(json.loads(aux_json)) >= 2
            for (aux_json,) in connection.execute(
                "SELECT auxiliary_candidates_json FROM lemma WHERE pos='verb'"
            )
        )
        orphan_cells = connection.execute(
            "SELECT COUNT(*) FROM form_cell f LEFT JOIN source_form s ON s.cell_id=f.cell_id WHERE s.cell_id IS NULL"
        ).fetchone()[0]
        if orphan_cells:
            raise ValueError("A normalized cell has no source-form link")
        connection.execute("PRAGMA optimize")
        connection.close()
        if db_path.exists():
            db_path.unlink()
        temp_path.replace(db_path)
        return {
            "records_scanned": counts["lines_scanned"],
            "german_records": counts["german_records"],
            "records_without_forms": counts["records_without_forms"],
            "lemmas_by_pos": counts_by_pos,
            "total_lemmas": sum(counts_by_pos.values()),
            "cells_by_pos": cells_by_pos,
            "total_cells": sum(cells_by_pos.values()),
            "ambiguous_article_cells": ambiguous_article_cells,
            "verbs_with_two_auxiliary_candidates": verbs_with_two_auxiliaries,
            "source_form_rows": connectionless_count(db_path),
            "artifact_sha256": artifact_hash,
            "database_sha256": sha256(db_path),
            "database_bytes": db_path.stat().st_size,
            "coverage_counts": coverage_counts(db_path),
        }
    except BaseException:
        connection.close()
        if temp_path.exists():
            temp_path.unlink()
        raise


def connectionless_count(db_path: Path) -> int:
    with sqlite3.connect(db_path) as connection:
        return connection.execute("SELECT COUNT(*) FROM source_form").fetchone()[0]


def coverage_counts(db_path: Path) -> dict[str, int]:
    with sqlite3.connect(db_path) as connection:
        return {status: count for status, count in connection.execute("SELECT coverage, COUNT(*) FROM lemma GROUP BY coverage ORDER BY coverage")}


def round_trip_forms(db_path: Path, raw_path: Path, sample_size: int = 100, seed: int = 31415) -> dict[str, Any]:
    if sample_size <= 0:
        raise ValueError("Round-trip sample size must be positive")
    query = (
        "SELECT sf.record_id, sf.form_index, sf.raw_form_json, sf.raw_tags_json, "
        "sf.article_candidates_json, sf.auxiliary_candidates_json, sr.source_word, sr.source_pos, "
        "sr.source_line_sha256, sr.dataset, sr.release, sr.artifact_sha256, sr.license_id, sr.attribution, sr.source_uri "
        "FROM source_form sf JOIN source_record sr USING(dataset, release, record_id) "
        "ORDER BY sf.record_id, sf.form_index"
    )
    with sqlite3.connect(db_path) as connection:
        total = connection.execute("SELECT COUNT(*) FROM source_form").fetchone()[0]
        if total < sample_size:
            raise ValueError(f"Only {total} extracted forms available; need {sample_size}")
        offsets = sorted(random.Random(seed).sample(range(total), sample_size))
        selected = [connection.execute(query + " LIMIT 1 OFFSET ?", (offset,)).fetchone() for offset in offsets]
    if any(row is None for row in selected):
        raise ValueError("Unable to select deterministic source-form samples")
    wanted: dict[int, list[tuple[Any, ...]]] = {}
    for row in selected:
        wanted.setdefault(row[0], []).append(row)
    checked = 0
    with gzip.open(raw_path, "rb") as stream:
        for record_id, raw_line in enumerate(stream, start=1):
            if record_id in wanted:
                line = raw_line.rstrip(b"\r\n")
                record = json.loads(line.decode("utf-8"))
                for row in wanted[record_id]:
                    (_, form_index, raw_form, raw_tags, article_json, auxiliary_json, word, pos,
                     line_hash, dataset, release, artifact_hash, license_id, attribution, source_uri) = row
                    forms = record.get("forms") or []
                    if (
                        hashlib.sha256(line).hexdigest() != line_hash
                        or record.get("word") != word
                        or record.get("pos") != pos
                        or form_index >= len(forms)
                        or _json(forms[form_index]) != raw_form
                        or _json(forms[form_index].get("tags") or []) != raw_tags
                        or dataset != "kaikki"
                        or not release
                        or not _SHA256.fullmatch(artifact_hash)
                        or not license_id
                        or not attribution
                        or not source_uri.startswith("https://")
                    ):
                        raise ValueError(f"Extracted form does not round-trip to source record {record_id}")
                    form = forms[form_index]
                    if _json(sorted(_as_candidates(form.get("article"), "article"))) != article_json:
                        raise ValueError(f"Article provenance differs at source record {record_id}")
                    expected_aux = [_nfc(form["form"]).casefold()] if _is_auxiliary(form.get("tags") or []) else []
                    if _json(sorted(expected_aux)) != auxiliary_json:
                        raise ValueError(f"Auxiliary provenance differs at source record {record_id}")
                    checked += 1
            if record_id >= max(wanted):
                break
    if checked != sample_size:
        raise ValueError(f"Round-trip checked {checked} forms, expected {sample_size}")
    return {"sample_size": checked, "seed": seed, "max_source_record_id": max(wanted), "result": "passed"}


_SHA256 = re.compile(r"^[a-f0-9]{64}$")


def build(run: Run) -> None:
    recipe, resource = verify_frozen_resource("kaikki")
    raw_path = ROOT / recipe["path"] / recipe["artifacts"][0]["filename"]
    if sha256(raw_path) != resource.sha256s[0]:
        raise ValueError("Kaikki source artifact changed after freezing")
    database = ROOT / "data/processed/linguistics/lexicon.sqlite"
    report = _extract(raw_path, database, resource.model_dump())
    report["resource_manifest_sha256"] = sha256(ROOT / recipe["path"] / "resource.json")
    report["build_code_sha256"] = sha256(Path(__file__))
    save_json(run.path / "lexicon.json", report)
    run.log(f"Raw paradigms built: {json.dumps(report, ensure_ascii=False, sort_keys=True)}")


def verify_build_run(path: Path) -> dict[str, Any]:
    from delearn.repro import verify_run

    manifest = verify_run(path)
    if manifest.experiment != "linguistics":
        raise ValueError("Run is not a linguistic resource build")
    report = load_json(path / "lexicon.json")
    database = ROOT / "data/processed/linguistics/lexicon.sqlite"
    raw_path = ROOT / "data/raw/linguistics/kaikki/de-extract.jsonl.gz"
    if sha256(database) != report["database_sha256"] or database.stat().st_size != report["database_bytes"]:
        raise ValueError("Local lexicon database differs from the build record")
    if sha256(raw_path) != report["artifact_sha256"]:
        raise ValueError("Kaikki source artifact differs from the build record")
    with sqlite3.connect(database) as connection:
        if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Local lexicon database failed SQLite integrity_check")
        if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise ValueError("Local lexicon database has broken source links")
        if connection.execute("SELECT COUNT(*) FROM form_cell").fetchone()[0] != report["total_cells"]:
            raise ValueError("Local lexicon cell count differs from the build record")
        if connection.execute("SELECT COUNT(*) FROM lemma").fetchone()[0] != report["total_lemmas"]:
            raise ValueError("Local lexicon lemma count differs from the build record")
    from delearn.linguistics.resources import verify_all_frozen_resources

    frozen_resources = verify_all_frozen_resources()
    round_trip = round_trip_forms(database, raw_path, 100)
    if report["coverage_counts"].get("enumerated", 0):
        raise ValueError("Kaikki coverage cannot be enumerated without explicit completeness evidence")
    return {
        "artifact_kind": "resources",
        "verified_run": manifest.run_id,
        "database_sha256": report["database_sha256"],
        "lemmas": report["total_lemmas"],
        "cells": report["total_cells"],
        "round_trip": round_trip,
        "frozen_resources": frozen_resources,
        "integrity": "passed",
    }
