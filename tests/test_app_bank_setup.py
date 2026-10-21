"""Network-free checks for app-bank inputs, retrieval and orchestration."""

from __future__ import annotations

import bz2
import csv
import io
import json
import sqlite3
import sys
from decimal import Decimal
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from delearn.api.models import BankBundle
from delearn.app_setup.bank_build import (
    _artifact_inventory,
    _format_and_coverage,
    _verify_inputs,
    execute_build,
    expand_reservation,
)
from delearn.app_setup.bank_config import BankBuildConfig, load_build_config
from delearn.app_setup.bank_corpus import TargetAwareCorpus
from delearn.domain.contracts import (
    Constraint,
    FormCell,
    Morph,
    SourceRef,
    UnitRef,
)
from delearn.generation.corpus import TatoebaIndex
from delearn.generation.models import Target
from delearn.repro import canonical, digest, sha256

HASH = "a" * 64


def _source(record_id: str, *, dataset="kaikki"):
    return SourceRef(
        dataset=dataset,
        release="test-release",
        record_id=record_id,
        artifact_sha256=HASH,
        license_id="CC0-1.0" if dataset == "tatoeba" else "CC-BY-4.0",
        attribution=f"Source record {record_id}",
        uri=f"https://example.invalid/{record_id}",
    )


def _target() -> Target:
    cell = FormCell(
        cell_id="article:dem:dat:neut:sing",
        lemma_id="de:DET:definite",
        surface="dem",
        morph=Morph(pos="DET", case="Dat", gender="Neut", number="Sing"),
        sources=[_source("article-table")],
        coverage="enumerated",
    )
    unit = UnitRef(
        unit_id="de:NOUN:Kind|noun.case.dat.v1",
        lemma_id="de:NOUN:Kind",
        lemma="Kind",
        form_id="noun.case.dat.v1",
        form=Morph(pos="NOUN", gender="Neut", number="Sing"),
    )
    constraint = Constraint(
        constraint_id="kind-mit-dative-v1",
        skill="prep_case",
        kind="governed_case",
        target_lemma_id=unit.lemma_id,
        lookup_lemma_ids=[cell.lemma_id],
        assessed_feature_names=["case"],
        expected_cells=[cell.cell_id],
        expected_morph=cell.morph,
        fixed_context_spans=[],
        construction="prepositional",
        government_rule_id="mit-dative-v1",
        evidence_sources=[_source("grammis-mit")],
    )
    return Target(
        target_id="target-kind-mit-dative",
        unit=unit,
        constraint=constraint,
        cells=[cell],
        required_surface="dem",
        dictionary_manifest_sha256=HASH,
        topics=["general"],
        fixed_argument_facts={"preposition": "mit", "government": "Dat"},
    )


def _index(path: Path, rows: list[tuple[str, str]]) -> TatoebaIndex:
    with sqlite3.connect(path) as db:
        db.executescript(
            "CREATE TABLE sentences(id TEXT PRIMARY KEY,sentence TEXT NOT NULL,source TEXT NOT NULL);"
            "CREATE TABLE tokens(token TEXT NOT NULL,id TEXT NOT NULL,PRIMARY KEY(token,id));"
            "CREATE TABLE metadata(body TEXT NOT NULL);"
        )
        for sid, sentence in rows:
            source = canonical(
                _source(sid, dataset="tatoeba").model_dump(mode="json")
            ).decode()
            db.execute("INSERT INTO sentences VALUES(?,?,?)", (sid, sentence, source))
            db.executemany(
                "INSERT INTO tokens VALUES(?,?)",
                [
                    (token, sid)
                    for token in sorted(set(__import__("re").findall(r"\w+", sentence)))
                ],
            )
    return TatoebaIndex(path)


def test_target_aware_retrieval_filters_before_two_candidate_bound(tmp_path):
    target = _target()
    index = _index(
        tmp_path / "index.sqlite",
        [
            ("1", "Er leiht dem Vater heute ein Buch und wartet draußen."),
            ("2", "Er besucht das Kind heute, aber wartet später bei dem Vater."),
            ("3", "Mit dem Kind verbringt Anna den freien Nachmittag im Park."),
            ("4", "Anna spricht mit dem Kind heute nach der Schule über ein Buch."),
        ],
    )
    # The unfiltered index's first two surface hits are both incompatible.
    assert [
        c.cluster_id for c in index.search(target, reserved_ids={"4"}, limit=2)
    ] == [
        "tatoeba:1",
        "tatoeba:2",
    ]
    corpus = TargetAwareCorpus(
        index,
        {target.target_id: {"host_surfaces": ["Kind"], "required_tokens": ["mit"]}},
        reserved_ids={"4"},
    )
    candidates = corpus.search(target, reserved_ids=set(), limit=2)
    assert [c.cluster_id for c in candidates] == ["tatoeba:3"]
    assert len(candidates) <= 2
    stats = corpus.report()[target.target_id]
    assert stats["host_surface_rejected"] == 1
    assert stats["required_token_rejected"] == 1
    assert stats["reserved_or_excluded"] == 1


def test_source_phrase_retrieval_does_not_bind_an_unrelated_noun(tmp_path):
    target = _target()
    index = _index(
        tmp_path / "phrases.sqlite",
        [
            ("1", "Das Kind kommt heute mit dem Vater in die Stadt."),
            ("2", "Das Kind spielt heute mit dem Hund draußen im Garten."),
            ("3", "Anna spricht mit dem Kind heute nach der Schule über ein Buch."),
        ],
    )
    corpus = TargetAwareCorpus(
        index,
        {
            target.target_id: {
                "host_surfaces": ["Kind"],
                "required_tokens": ["mit"],
                "required_phrases": ["mit dem Kind"],
            }
        },
        reserved_ids=set(),
    )
    assert [c.cluster_id for c in corpus.search(target, reserved_ids=set())] == [
        "tatoeba:3"
    ]
    assert corpus.report()[target.target_id]["required_phrase_rejected"] == 2


def test_topic_keywords_filter_before_candidate_bound(tmp_path):
    target = _target()
    index = _index(tmp_path / "topics.sqlite", [
        ("1", "Anna spricht mit dem Kind heute nach der Schule über ein Buch."),
        ("2", "Anna spricht mit dem Kind heute nach der Schule über Musik."),
        ("3", "Anna spricht mit dem Kind heute beim Arzt über die Behandlung."),
    ])
    corpus = TargetAwareCorpus(index, {target.target_id: {
        "host_surfaces": ["Kind"], "required_tokens": ["mit"],
        "topic_keywords": ["Arzt", "Krankenhaus"],
    }}, reserved_ids=set())
    assert [c.cluster_id for c in corpus.search(target, reserved_ids=set())] == ["tatoeba:3"]
    assert corpus.report()[target.target_id]["topic_keyword_rejected"] == 2


def test_reservation_expands_to_all_normalized_sentence_duplicates(tmp_path):
    detailed = tmp_path / "detailed.tsv.bz2"
    sentence = "Heute besucht Anna einen Termin am Morgen."
    duplicate = "Heute   besucht Anna einen Termin am Morgen."
    with bz2.open(detailed, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["7", "deu", sentence, "author", "", ""])
        writer.writerow(["8", "deu", duplicate, "author", "", ""])
        writer.writerow(
            ["9", "deu", "Heute besucht Anna einen Termin am Abend.", "author", "", ""]
        )
    reservation = tmp_path / "reservation.jsonl"
    records = [
        {
            "cluster_id": "selected-cluster",
            "normalized_sentence_sha256": digest(" ".join(sentence.split())),
            "source_record_id": "7",
        },
        {
            "cluster_id": "absent-cluster",
            "normalized_sentence_sha256": digest(
                "Reserved text absent from this export."
            ),
            "source_record_id": "10",
        },
    ]
    reservation.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    excluded, report = expand_reservation(reservation, detailed)
    assert excluded == {"7", "8", "10"}
    assert report["reservation_records"] == 2
    assert report["reservation_clusters"] == 2
    assert report["present_reserved_ids"] == 1
    assert report["absent_reserved_ids"] == 1
    assert report["missing_reserved_ids_sha256"] == digest(["10"])
    assert report["matched_normalized_hashes"] == 1
    assert report["unmatched_normalized_hashes"] == 1
    assert report["unmatched_normalized_hashes_sha256"] == digest(
        [digest("Reserved text absent from this export.")]
    )
    assert report["source_reservation_sha256"] == sha256(reservation)
    assert report["duplicate_ids_matched"] == 1


def test_resource_manifest_reads_actual_nested_artifact_inventory():
    detail_hash, cc0_hash = "b" * 64, "c" * 64
    manifest = {
        "dataset": "tatoeba",
        "upstream_release": "frozen-test-release",
        "provenance": {
            "artifacts": [
                {"path": "deu_sentences_detailed.tsv.bz2", "sha256": detail_hash},
                {"path": "deu_sentences_CC0.tsv.bz2", "sha256": cc0_hash},
            ]
        },
    }
    names, hashes = _artifact_inventory(manifest)
    assert names == {
        "deu_sentences_detailed.tsv.bz2": detail_hash,
        "deu_sentences_CC0.tsv.bz2": cc0_hash,
    }
    assert hashes == {detail_hash, cc0_hash}
    with pytest.raises(ValueError, match="provenance.artifacts"):
        _artifact_inventory(
            {"dataset": "tatoeba", "artifacts": manifest["provenance"]["artifacts"]}
        )


def test_input_verification_uses_nested_resource_manifest(tmp_path):
    dictionary_db = tmp_path / "lexicon.sqlite"
    dictionary_db.write_bytes(b"dictionary-fixture")
    dictionary_manifest = tmp_path / "dictionary-resource.json"
    dictionary_manifest.write_text("{}", encoding="utf-8")
    detailed = tmp_path / "deu_sentences_detailed.tsv.bz2"
    detailed.write_bytes(b"detailed-fixture")
    cc0 = tmp_path / "deu_sentences_CC0.tsv.bz2"
    cc0.write_bytes(b"cc0-fixture")
    corpus_manifest = tmp_path / "tatoeba-resource.json"
    corpus_manifest.write_text(
        json.dumps(
            {
                "dataset": "tatoeba",
                "upstream_release": "frozen-test-release",
                "provenance": {
                    "artifacts": [
                        {"path": detailed.name, "sha256": sha256(detailed)},
                        {"path": cc0.name, "sha256": sha256(cc0)},
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    reservation = tmp_path / "reservation.jsonl"
    reservation.write_text("{}\n", encoding="utf-8")
    runtime = tmp_path / "runtime.json"
    runtime.write_text("{}", encoding="utf-8")
    config = BankBuildConfig.model_validate(
        {
            "cohort": "test-cohort",
            "database": str(tmp_path / "app.sqlite"),
            "bundle": str(tmp_path / "bank.json"),
            "dictionary": {
                "database": str(dictionary_db),
                "database_sha256": sha256(dictionary_db),
                "manifest": str(dictionary_manifest),
                "manifest_sha256": sha256(dictionary_manifest),
            },
            "corpus": {
                "index": str(tmp_path / "index.sqlite"),
                "detailed": str(detailed),
                "detailed_sha256": sha256(detailed),
                "cc0": str(cc0),
                "cc0_sha256": sha256(cc0),
                "release": "frozen-test-release",
                "manifest": str(corpus_manifest),
                "manifest_sha256": sha256(corpus_manifest),
                "reservation": str(reservation),
            },
            "runtime_config": str(runtime),
        }
    )
    paths = {
        "database": tmp_path / "app.sqlite",
        "bundle": tmp_path / "bank.json",
        "dictionary_database": dictionary_db,
        "dictionary_manifest": dictionary_manifest,
        "corpus_index": tmp_path / "index.sqlite",
        "corpus_detailed": detailed,
        "corpus_cc0": cc0,
        "corpus_manifest": corpus_manifest,
        "reservation": reservation,
        "runtime_config": runtime,
    }
    result = _verify_inputs(config, paths)
    assert result["corpus_detailed_sha256"] == sha256(detailed)
    assert result["corpus_release"] == "frozen-test-release"
    for output in ("database", "bundle", "corpus_index"):
        aliases = {
            **paths,
            output: dictionary_db.parent / "unused" / ".." / dictionary_db.name,
        }
        with pytest.raises(ValueError, match="overwrite input resources"):
            _verify_inputs(config, aliases)
        assert dictionary_db.read_bytes() == b"dictionary-fixture"
    with pytest.raises(ValueError, match="must be distinct"):
        _verify_inputs(config, {**paths, "bundle": paths["corpus_index"]})


def test_offline_subprocesses_drop_unrelated_host_credentials():
    from tests.conftest import _drop_external_credentials

    environ = {
        "PATH": "/local/tools",
        "MODEL_API_KEY": "not-a-real-key",
        "ACCESS_TOKEN": "not-a-real-token",
        "APP_SECRET": "not-a-real-secret",
        "PASSWORD": "not-a-real-password",
        "OMP_NUM_THREADS": "1",
    }
    _drop_external_credentials(environ)
    assert environ == {"PATH": "/local/tools", "OMP_NUM_THREADS": "1"}


def test_load_config_returns_resolved_path_map(tmp_path):
    config_path = tmp_path / "config.json"
    raw = {
        "schema_version": "1.0",
        "cohort": "test-cohort",
        "database": str(tmp_path / "app.sqlite"),
        "bundle": str(tmp_path / "bank.json"),
        "dictionary": {
            "database": str(tmp_path / "lexicon.sqlite"),
            "database_sha256": HASH,
            "manifest": str(tmp_path / "dictionary-resource.json"),
            "manifest_sha256": HASH,
        },
        "corpus": {
            "index": str(tmp_path / "index.sqlite"),
            "detailed": str(tmp_path / "detailed.tsv.bz2"),
            "detailed_sha256": HASH,
            "cc0": str(tmp_path / "cc0.tsv.bz2"),
            "cc0_sha256": HASH,
            "release": "release",
            "manifest": str(tmp_path / "tatoeba-resource.json"),
            "manifest_sha256": HASH,
            "reservation": str(tmp_path / "reservation.jsonl"),
        },
        "runtime_config": str(tmp_path / "runtime.json"),
        "curriculum": None,
        "minimum_contexts_per_skill": 5,
    }
    config_path.write_text(json.dumps(raw), encoding="utf-8")
    config, paths = load_build_config(config_path)
    assert config.cohort == "test-cohort"
    assert paths["dictionary_database"] == tmp_path / "lexicon.sqlite"
    assert "curriculum" not in paths


def test_available_formats_include_typing_for_certified_multiple_choice():
    stored_type = SimpleNamespace(
        item=SimpleNamespace(target_skill="noun_gender"),
        exercise=SimpleNamespace(format="type_form"),
    )
    stored_mc = SimpleNamespace(
        item=SimpleNamespace(target_skill="prep_case"),
        exercise=SimpleNamespace(format="multiple_choice"),
    )
    bundle = SimpleNamespace(entries=[stored_type, stored_mc])
    coverage = {"noun_gender": 0, "prep_case": 0}
    report = _format_and_coverage(bundle, {"coverage": coverage, "jobs": []}, minimum=1)
    assert (
        report["stored_template_counts_by_skill"]["prep_case"]["multiple_choice"] == 1
    )
    assert report["available_format_counts_by_skill"]["prep_case"] == {
        "type_form": 1,
        "multiple_choice": 1,
    }
    assert report["available_format_counts_by_skill"]["noun_gender"] == {
        "type_form": 1,
        "multiple_choice": 0,
    }


def test_command_prints_cost_preflight_before_service_run(tmp_path, monkeypatch):
    from delearn.app_setup import bank_build
    from delearn.domain.contracts import SKILLS

    config_path = tmp_path / "config.json"
    raw = {
        "schema_version": "1.0",
        "cohort": "test-cohort",
        "database": str(tmp_path / "app.sqlite"),
        "bundle": str(tmp_path / "bank.json"),
        "dictionary": {
            "database": str(tmp_path / "lexicon.sqlite"),
            "database_sha256": HASH,
            "manifest": str(tmp_path / "dictionary-resource.json"),
            "manifest_sha256": HASH,
        },
        "corpus": {
            "index": str(tmp_path / "index.sqlite"),
            "detailed": str(tmp_path / "detailed.tsv.bz2"),
            "detailed_sha256": HASH,
            "cc0": str(tmp_path / "cc0.tsv.bz2"),
            "cc0_sha256": HASH,
            "release": "release",
            "manifest": str(tmp_path / "tatoeba-resource.json"),
            "manifest_sha256": HASH,
            "reservation": str(tmp_path / "reservation.jsonl"),
        },
        "runtime_config": str(tmp_path / "runtime.json"),
        "minimum_contexts_per_skill": 1,
    }
    config_path.write_text(json.dumps(raw), encoding="utf-8")
    stderr = io.StringIO()
    monkeypatch.setattr(bank_build.sys, "stderr", stderr)
    monkeypatch.setattr(bank_build, "_verify_inputs", lambda config, paths: {})
    monkeypatch.setattr(
        bank_build,
        "_runtime",
        lambda path: (
            Decimal("1.00"),
            SimpleNamespace(maximum=10),
            SimpleNamespace(maximum=5),
            "http://127.0.0.1:8081",
            object(),
        ),
    )
    target = SimpleNamespace(
        target_id="target-one",
        identity="target-hash",
        constraint=SimpleNamespace(skill="noun_gender"),
    )
    module = ModuleType("delearn.app_setup.bank_curriculum")
    module.compile_curriculum = lambda config, paths: (
        [target],
        {},
        {
            "retrieval_hints": {
                "target-one": {"host_surfaces": [], "required_tokens": []}
            }
        },
    )
    monkeypatch.setitem(sys.modules, "delearn.app_setup.bank_curriculum", module)
    monkeypatch.setattr(
        bank_build,
        "_validate_compilation",
        lambda targets, materials, report: report["retrieval_hints"],
    )
    monkeypatch.setattr(
        bank_build,
        "expand_reservation",
        lambda reservation, detailed: (set(), {"expanded_reserved_ids": 0}),
    )
    monkeypatch.setattr(
        bank_build,
        "_build_or_check_index",
        lambda config, paths, reserved: {
            "release": "release",
            "counts": {"indexed": 0},
        },
    )
    monkeypatch.setattr(bank_build, "migrate", lambda path: None)

    class FakeLedger:
        def __init__(self, store):
            self.jobs = []

        def configure(self, cap):
            pass

        def enqueue(self, job_id, cohort, target):
            self.jobs.append(job_id)

        def report(self, cohort):
            return {"coverage": {skill: 0 for skill in SKILLS}, "jobs": []}

    class FakeService:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, job_id):
            assert '"app_bank_cost_preflight"' in stderr.getvalue()
            assert "worst_case_usd_if_every_target_misses_corpus" in stderr.getvalue()

    class FakeCorpus:
        def __init__(self, *args, **kwargs):
            pass

        def report(self):
            return {}

    class FakeCertifiedBank:
        def __init__(self, materials):
            pass

        def prepare(self, *args, **kwargs):
            raise AssertionError(
                "The orchestration fake must not validate or publish candidates"
            )

        def publish(self, *args, **kwargs):
            raise AssertionError("The orchestration fake must not publish candidates")

    class FakeIndex:
        def __init__(self, path):
            self.path = path

    monkeypatch.setattr(bank_build, "Store", lambda path: object())
    monkeypatch.setattr(bank_build, "Ledger", FakeLedger)
    monkeypatch.setattr(bank_build, "TatoebaIndex", FakeIndex)
    monkeypatch.setattr(bank_build, "TargetAwareCorpus", FakeCorpus)
    monkeypatch.setattr(bank_build, "CertifiedBank", FakeCertifiedBank)
    monkeypatch.setattr(bank_build, "LocalParadigms", lambda *args, **kwargs: object())
    monkeypatch.setattr(bank_build, "SpacyAnalyzer", lambda **kwargs: object())
    monkeypatch.setattr(
        bank_build, "LanguageToolCheck", lambda *args, **kwargs: object()
    )
    monkeypatch.setattr(bank_build, "PortableClient", lambda *args, **kwargs: object())
    monkeypatch.setattr(bank_build, "GenerationService", FakeService)
    monkeypatch.setattr(
        bank_build,
        "_export_bundle",
        lambda store, path: (BankBundle(entries=[]), {"entries": 0, "sha256": HASH}),
    )

    report = execute_build(config_path, mode="off")
    assert report["target_count"] == 1
    assert (
        report["cost_estimate"]["worst_case_usd_if_every_target_misses_corpus"]
        == "0.00006"
    )
    assert report["build_status"] == "partial_coverage"


def test_bank_topics_default_and_validation():
    raw = json.loads((Path(__file__).parents[1] / "configs/app-bank.example.json").read_text())
    assert BankBuildConfig.model_validate(raw).topics == ["general"]
    assert BankBuildConfig.model_validate({**raw, "topics": ["work"]}).topics == ["work"]
    assert BankBuildConfig.model_validate({**raw, "topics": ["work", "work"]}).topics == ["work"]
    for topics in ([], ["Jobcenter"]):
        with pytest.raises(ValueError):
            BankBuildConfig.model_validate({**raw, "topics": topics})
