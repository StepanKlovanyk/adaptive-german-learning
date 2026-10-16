"""Split-gold export tests use only authored temporary records."""
from __future__ import annotations

import builtins
import hashlib
import json
from pathlib import Path

import pytest

from delearn.domain.contracts import Morph, Span
from delearn.evaluation.records import Prediction
from delearn.evaluation.runner import summarize_e2
from delearn.evaluation_data import common, gold_export, synthetic
from delearn.evaluation_data.records import Label, ModelInput
from test_evaluation_data import sources
from delearn.evaluation.io import read_gold

pytestmark = pytest.mark.research


def _label(example_id: str, split: str) -> dict:
    return Label(
        example_id=example_id,
        source_dataset="tatoeba",
        source_release="authored-fixture",
        source_manifest_hash="a" * 64,
        source_record_id=example_id,
        writer_id=None,
        source_cluster_id="cluster-" + example_id,
        split=split,
        pair_id="pair-" + example_id,
        variant="clean",
        clean_sentence="Sie liest.",
        candidate_sentence="Sie liest.",
        key_span=Span(start=4, end=9),
        candidate_span=Span(start=4, end=9),
        key_surface="liest",
        candidate_surface="liest",
        lemma_id="de:VERB:lesen",
        required_construction="present",
        fixed_context_facts=[],
        expected_form=Morph(pos="VERB", person=3, number="Sing", tense="Pres", mood="Ind", verb_form="Fin"),
        gold_outcome="correct",
        gold_skills=[],
        merlin_broad_group=None,
        task_validity="valid",
        grammaticality="valid",
        grammar_label_strength="construction_certified",
        label_origin="independent_rule",
        rule_or_annotation_id="authored_fixture",
        certificate_hash="b" * 64,
        background="original",
        exclusion_reason=None,
    ).model_dump(mode="json")


def _merlin_error_label(example_id: str, split: str) -> dict:
    row = _label(example_id, split)
    row.update({
        "source_dataset": "merlin",
        "variant": "corrupted",
        "candidate_sentence": "Sie leste.",
        "candidate_surface": "leste",
        "gold_outcome": "incorrect",
        "merlin_broad_group": "verb_form",
        "task_validity": "invalid",
        "grammaticality": "invalid",
        "grammar_label_strength": "source_annotated",
        "label_origin": "merlin_annotation",
        "rule_or_annotation_id": "merlin:EA_G_Agr",
        "background": "th1_with_original_edit_reinserted",
    })
    return Label.model_validate(row).model_dump(mode="json")


def _seal_source(data: Path) -> None:
    names = ("gold/labels.jsonl", "development_manifest.json", "test_manifest.json")
    artifacts = []
    for name in names:
        path = data / name
        contents = path.read_bytes()
        artifacts.append({"name": name, "sha256": common.file_hash(path), "bytes": len(contents)})
    common.save(data / "sealed_manifest.json", {"artifacts": artifacts})


def _write_source(data: Path, labels: list[dict], development_ids=None, test_ids=None) -> None:
    (data / "gold").mkdir(parents=True, exist_ok=True)
    common.jsonl(data / "gold" / "labels.jsonl", labels)
    for split, ids in (("development", development_ids), ("test", test_ids)):
        if ids is None:
            ids = [row["example_id"] for row in labels if row["split"] == split]
        common.save(data / f"{split}_manifest.json", {
            "split": split,
            "example_ids": ids,
            "clusters": ["cluster-" + value for value in ids],
        })
    _seal_source(data)


@pytest.fixture
def source_data(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    labels = [_label("test-row", "test"), _merlin_error_label("dev-row", "development"), _label("stress-row", "lemma_template_stress")]
    _write_source(data, labels)
    return data


def test_export_is_split_scoped_complete_and_byte_stable(source_data):
    source_paths = [
        source_data / "gold" / "labels.jsonl",
        source_data / "development_manifest.json",
        source_data / "test_manifest.json",
        source_data / "sealed_manifest.json",
    ]
    source_before = {path.name + str(index): path.read_bytes() for index, path in enumerate(source_paths)}

    first = gold_export.export(source_data)
    directory = source_data / first["directory"]
    exported_before = {path.name: path.read_bytes() for path in directory.iterdir()}
    second = gold_export.export(source_data)

    assert second == first
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == exported_before
    assert {path.name + str(index): path.read_bytes() for index, path in enumerate(source_paths)} == source_before
    assert first["exports"]["development"]["rows"] == 1
    assert first["exports"]["test"]["rows"] == 1
    assert first["exports"]["development"]["sha256"] == common.file_hash(directory / "development.jsonl")
    assert first["exports"]["test"]["sha256"] == common.file_hash(directory / "test.jsonl")

    exported_label = json.loads((directory / "development.jsonl").read_text(encoding="utf-8"))
    assert set(exported_label) == set(Label.model_fields)
    assert exported_label["split"] == "development"
    assert exported_label["pair_id"] == "pair-dev-row"
    assert exported_label["label_origin"] == "merlin_annotation"
    assert exported_label["rule_or_annotation_id"] == "merlin:EA_G_Agr"
    assert exported_label["source_dataset"] == "merlin"
    assert exported_label["merlin_broad_group"] == "verb_form"

    gold = read_gold(directory / "development.jsonl", ["dev-row"], split="development")
    assert len(gold) == 1
    assert gold[0].example_id == "dev-row"
    assert gold[0].dataset == "merlin"
    assert gold[0].outcome == "incorrect"
    assert gold[0].labels == ["verb_form"]
    assert gold[0].cluster == "cluster-dev-row"


def test_seal_verifier_accepts_only_authenticated_exports(sources, tmp_path):
    corpus, lexicon, _ = sources
    data = tmp_path / "sealed-data"
    synthetic.build(corpus, lexicon, data)
    seal = common.seal(data)
    original_seal_bytes = (data / "sealed_manifest.json").read_bytes()

    result = gold_export.export(data)
    export_directory = data / result["directory"]
    assert (data / "sealed_manifest.json").read_bytes() == original_seal_bytes
    assert common.verify_seal(data) == seal

    extra = export_directory / "unlisted.txt"
    extra.write_text("not a declared export", encoding="utf-8")
    with pytest.raises(ValueError, match="Supplemental export inventory differs"):
        common.verify_seal(data)
    extra.unlink()

    development_file = export_directory / "development.jsonl"
    original_gold = development_file.read_bytes()
    development_file.write_bytes(original_gold + b" ")
    with pytest.raises(ValueError, match="Supplemental export file changed"):
        common.verify_seal(data)
    development_file.write_bytes(original_gold)

    manifest_path = export_directory / "manifest.json"
    body = json.loads(manifest_path.read_bytes())
    body["source_sha256"]["gold/labels.jsonl"] = "0" * 64
    altered_manifest = (common.canonical(body) + "\n").encode("utf-8")
    manifest_path.write_bytes(altered_manifest)
    altered_name = hashlib.sha256(altered_manifest).hexdigest()
    altered_directory = export_directory.parent / altered_name
    export_directory.rename(altered_directory)
    with pytest.raises(ValueError, match="Supplemental export sources differ from seal"):
        common.verify_seal(data)


def test_duplicate_split_ids_and_missing_labels_fail_closed(source_data):
    labels_path = source_data / "gold" / "labels.jsonl"
    raw = list(common.rows(labels_path))
    _write_source(source_data, raw, development_ids=["dev-row", "dev-row"], test_ids=["test-row"])
    with pytest.raises(ValueError, match="Duplicate split IDs"):
        gold_export.export(source_data)

    _write_source(source_data, raw, development_ids=["dev-row", "missing-row"], test_ids=["test-row"])
    with pytest.raises(ValueError, match="missing from labels"):
        gold_export.export(source_data)


def test_duplicate_labels_and_membership_mismatch_fail_closed(source_data):
    labels_path = source_data / "gold" / "labels.jsonl"
    raw = list(common.rows(labels_path))
    _write_source(source_data, raw + [raw[1]], development_ids=["dev-row"], test_ids=["test-row"])
    with pytest.raises(ValueError, match="Duplicate label ID"):
        gold_export.export(source_data)

    mismatched = [dict(row) for row in raw]
    next(row for row in mismatched if row["example_id"] == "dev-row")["split"] = "test"
    _write_source(source_data, mismatched, development_ids=["dev-row"], test_ids=["test-row"])
    with pytest.raises(ValueError, match="split membership"):
        gold_export.export(source_data)


def test_invalid_existing_export_is_not_overwritten(source_data):
    result = gold_export.export(source_data)
    target = source_data / result["directory"] / "development.jsonl"
    target.write_bytes(b"local change\n")

    with pytest.raises(ValueError, match="differs from deterministic output"):
        gold_export.export(source_data)
    assert target.read_bytes() == b"local change\n"


def test_failed_publication_leaves_no_partial_export(source_data, monkeypatch):
    original = gold_export.export(source_data)
    changed_manifest = json.loads((source_data / "development_manifest.json").read_text(encoding="utf-8"))
    changed_manifest["clusters"] = ["different-source-metadata"]
    common.save(source_data / "development_manifest.json", changed_manifest)
    _seal_source(source_data)

    destinations = []
    real_replace = gold_export.os.replace

    def fail_publish(source, destination):
        destination = Path(destination)
        if destination.parent.name == gold_export.EXPORT_ROOT:
            destinations.append(destination)
            raise OSError("injected publication failure")
        return real_replace(source, destination)

    monkeypatch.setattr(gold_export.os, "replace", fail_publish)
    with pytest.raises(OSError, match="injected publication failure"):
        gold_export.export(source_data)

    assert destinations
    assert not destinations[-1].exists()
    assert (source_data / original["directory"] / "manifest.json").is_file()


def test_development_scoring_never_opens_test_gold(source_data, tmp_path, monkeypatch):
    result = gold_export.export(source_data)
    directory = source_data / result["directory"]
    blocked = (directory / "test.jsonl").resolve()
    opened = []
    path_open = Path.open
    builtin_open = builtins.open

    def guarded_path_open(path, *args, **kwargs):
        resolved = path.resolve()
        if resolved == blocked:
            raise AssertionError("Development scoring attempted to open test gold")
        opened.append(resolved)
        return path_open(path, *args, **kwargs)

    def guarded_builtin_open(file, *args, **kwargs):
        try:
            resolved = Path(file).resolve()
        except TypeError:
            return builtin_open(file, *args, **kwargs)
        if resolved == blocked:
            raise AssertionError("Development scoring attempted to open test gold")
        opened.append(resolved)
        return builtin_open(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_path_open)
    monkeypatch.setattr(builtins, "open", guarded_builtin_open)

    item = ModelInput(
        example_id="dev-row",
        canonical_sentence="Sie liest.",
        candidate_sentence="Sie leste.",
        key_span=Span(start=4, end=9),
        candidate_span=Span(start=4, end=9),
        key_surface="liest",
        candidate_surface="leste",
        lemma_id="de:VERB:lesen",
        required_construction="present",
        expected_form=Morph(pos="VERB", person=3, number="Sing", tense="Pres", mood="Ind", verb_form="Fin"),
        fixed_context_facts=[],
    )

    class Artifacts:
        def __init__(self):
            self.path = tmp_path / "scoring"
            self.path.mkdir()
            self.source = {"split": "development"}
            self.predictions_finalized = False

        def rows(self, name, rows):
            if name == "predictions.parquet":
                self.predictions_finalized = True

        def table(self, name, rows):
            return None

        def finish(self, metrics, audit, **kwargs):
            return None

    artifacts = Artifacts()
    metrics = summarize_e2(
        artifacts,
        [item],
        {"dictionary": [Prediction(example_id="dev-row", method="dictionary", outcome="incorrect", labels=["partizip_ii"])]},
        [],
        gold_path=directory / "development.jsonl",
        draws=3,
    )

    assert metrics["full"]["methods"]["dictionary"]["attempted"] == 1
    assert (directory / "development.jsonl").resolve() in opened
    assert blocked not in opened


def test_manifest_split_mismatch_is_rejected(source_data):
    manifest = json.loads((source_data / "test_manifest.json").read_text(encoding="utf-8"))
    manifest["split"] = "development"
    common.save(source_data / "test_manifest.json", manifest)
    _seal_source(source_data)
    with pytest.raises(ValueError, match="Split manifest mismatch"):
        gold_export.export(source_data)


def test_invalid_label_error_does_not_echo_row_contents(source_data):
    labels_path = source_data / "gold" / "labels.jsonl"
    labels = list(common.rows(labels_path))
    labels[0]["unexpected_value"] = "synthetic-private-payload"
    common.jsonl(labels_path, labels)
    _seal_source(source_data)

    with pytest.raises(ValueError, match="Invalid label row at line 1") as error:
        gold_export.export(source_data)
    assert "synthetic-private-payload" not in str(error.value)


def test_tampered_mixed_labels_are_rejected_by_source_seal(source_data):
    labels_path = source_data / "gold" / "labels.jsonl"
    original = labels_path.read_bytes()
    tampered = original.replace(b'"source_record_id":"test-row"', b'"source_record_id":"evil-row"', 1)
    assert tampered != original and len(tampered) == len(original)
    labels_path.write_bytes(tampered)

    with pytest.raises(ValueError, match="Source file differs from its seal"):
        gold_export.export(source_data)
    assert not (source_data / gold_export.EXPORT_ROOT).exists()
