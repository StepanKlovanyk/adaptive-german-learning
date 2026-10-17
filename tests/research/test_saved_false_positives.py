import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from delearn.evaluation import false_positives


def _gold(example_id, *, cluster=None, dataset="synthetic", outcome="correct", labels=None, focus_skill="noun_gender"):
    return {
        "example_id": example_id,
        "cluster": cluster or f"cluster-{example_id}",
        "dataset": dataset,
        "outcome": outcome,
        "labels": [] if labels is None else labels,
        "focus_skill": focus_skill,
    }


def _prediction(example_id, method, *, outcome="correct", labels=None, parse_status="valid"):
    return {
        "example_id": example_id,
        "method": method,
        "outcome": outcome,
        "labels": [] if labels is None else labels,
        "parse_status": parse_status,
    }


def _row(example_id, method, gold, prediction):
    return {
        "example_id": example_id,
        "method": method,
        "gold": json.dumps(gold),
        "prediction": json.dumps(prediction),
    }


def _saved_run(tmp_path, monkeypatch, rows):
    path = tmp_path / "saved-run"
    path.mkdir()
    pl.DataFrame(rows).write_parquet(path / "scored.parquet")
    (path / "artifact_index.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(false_positives, "verify_artifacts", lambda _: {"status": "completed"})
    return path


def test_outcome_false_positives_are_separate_from_wrong_labels_and_invalid_outputs(tmp_path, monkeypatch):
    rows = [
        _row("clean-fp", "baseline", _gold("clean-fp"),
             _prediction("clean-fp", "baseline", outcome="incorrect", labels=["noun_gender"])),
        _row("wrong-label", "baseline",
             _gold("wrong-label", outcome="incorrect", labels=["prep_case"]),
             _prediction("wrong-label", "baseline", outcome="incorrect", labels=["noun_gender"])),
        _row("invalid-clean", "baseline", _gold("invalid-clean"),
             _prediction("invalid-clean", "baseline", outcome="invalid_output", parse_status="invalid")),
        _row("unknown-gold", "baseline", _gold("unknown-gold", outcome="unknown"),
             _prediction("unknown-gold", "baseline", outcome="unknown")),
    ]
    result = false_positives.summarize(_saved_run(tmp_path, monkeypatch, rows), draws=30)
    method = result["methods"]["baseline"]

    assert result["metadata"]["classification"] == "posthoc_descriptive_not_registered_family"
    assert method["attempted"] == 4
    assert method["negative_count"] == 2  # unknown gold is not a negative
    assert method["false_positive_numerator"] == 1
    assert method["false_positive_rate"] == 0.5
    assert method["technical_invalid_output_count"] == 1
    assert method["label_false_positive_count"] == 2  # includes the wrong label on an already-incorrect item


def test_merlin_labels_are_compared_after_broad_class_mapping(tmp_path, monkeypatch):
    example_id = "merlin-item"
    gold = _gold(example_id, dataset="merlin", outcome="incorrect",
                 labels=["article_case", "verb_form", "auxiliary"], focus_skill=None)
    prediction = _prediction(example_id, "llm", outcome="incorrect",
                             labels=["noun_gender", "partizip_ii", "praesens_form", "passive_aux"])
    result = false_positives.summarize(
        _saved_run(tmp_path, monkeypatch, [_row(example_id, "llm", gold, prediction)]), draws=12
    )

    method = result["methods"]["llm"]
    assert method["label_false_positive_count"] == 0
    assert method["label_false_positives_by_class"] == {}
    assert method["negative_count"] == 0
    assert method["false_positive_rate"] is None


def test_scopes_use_saved_ids_without_padding_llm_rows(tmp_path, monkeypatch):
    rows = []
    items = [
        ("regular", _gold("regular", focus_skill="noun_gender")),
        ("passive", _gold("passive", focus_skill="passive_aux")),
        ("other-skill", _gold("other-skill", focus_skill="praesens_form")),
    ]
    for example_id, gold in items:
        rows.append(_row(example_id, "baseline", gold, _prediction(example_id, "baseline")))
        rows.append(_row(example_id, "llm", gold, _prediction(example_id, "llm")))
    extra_gold = _gold("baseline-only")
    rows.append(_row("baseline-only", "baseline", extra_gold, _prediction("baseline-only", "baseline")))
    path = _saved_run(tmp_path, monkeypatch, rows)

    full = false_positives.summarize(path, scope="full", draws=10)
    common = false_positives.summarize(path, scope="llm_common", draws=10)
    six = false_positives.summarize(path, scope="six_skill_llm_common", draws=10)

    assert full["methods"]["baseline"]["attempted"] == 4
    assert full["methods"]["llm"]["attempted"] == 3  # no padding to baseline's IDs
    assert common["methods"]["baseline"]["attempted"] == 3
    assert common["methods"]["llm"]["attempted"] == 3
    assert six["methods"]["baseline"]["attempted"] == 2  # passive synthetic item excluded
    assert six["methods"]["llm"]["attempted"] == 2


def test_identical_duplicate_method_example_rows_are_rejected(tmp_path, monkeypatch):
    row = _row("same", "baseline", _gold("same"), _prediction("same", "baseline"))
    with pytest.raises(ValueError, match="Duplicate method/example rows"):
        false_positives.summarize(_saved_run(tmp_path, monkeypatch, [row, row.copy()]), draws=10)


def test_full_scope_reuses_cluster_bootstrap_weights_for_paired_methods(tmp_path, monkeypatch):
    clusters = ["cluster-a", "cluster-b", "cluster-c"]
    rows = []
    baseline_false_positive = [1, 0, 0]
    llm_false_positive = [0, 1, 1]
    for index, cluster in enumerate(clusters):
        example_id = f"item-{index}"
        gold = _gold(example_id, cluster=cluster)
        for method, predictions in (("baseline", baseline_false_positive), ("llm", llm_false_positive)):
            outcome = "incorrect" if predictions[index] else "correct"
            labels = ["noun_gender"] if predictions[index] else []
            rows.append(_row(example_id, method, gold,
                             _prediction(example_id, method, outcome=outcome, labels=labels)))

    draws, seed = 29, 137
    weights = np.random.default_rng(seed).multinomial(3, np.full(3, 1 / 3), size=draws)
    multinomial_calls = []
    actual_default_rng = np.random.default_rng

    class RecordingGenerator:
        def __init__(self, generator):
            self.generator = generator

        def multinomial(self, *args, **kwargs):
            multinomial_calls.append(1)
            return self.generator.multinomial(*args, **kwargs)

    monkeypatch.setattr(
        false_positives.np.random, "default_rng",
        lambda requested_seed: RecordingGenerator(actual_default_rng(requested_seed)),
    )
    result = false_positives.summarize(
        _saved_run(tmp_path, monkeypatch, rows), scope="full", draws=draws, seed=seed
    )
    baseline_rates = weights[:, 0] / 3
    llm_rates = (weights[:, 1] + weights[:, 2]) / 3
    expected_baseline = np.quantile(baseline_rates, [0.025, 0.975])
    expected_llm = np.quantile(llm_rates, [0.025, 0.975])

    assert result["methods"]["baseline"]["bootstrap_95"]["low"] == float(expected_baseline[0])
    assert result["methods"]["baseline"]["bootstrap_95"]["high"] == float(expected_baseline[1])
    assert result["methods"]["llm"]["bootstrap_95"]["low"] == float(expected_llm[0])
    assert result["methods"]["llm"]["bootstrap_95"]["high"] == float(expected_llm[1])
    assert len(multinomial_calls) == 1  # identical full-scope clusters reuse the paired draw matrix


def test_mixed_synthetic_and_merlin_gold_rows_are_rejected(tmp_path, monkeypatch):
    synthetic_id, merlin_id = "synthetic-item", "merlin-item"
    rows = [
        _row(synthetic_id, "baseline", _gold(synthetic_id), _prediction(synthetic_id, "baseline")),
        _row(merlin_id, "baseline", _gold(merlin_id, dataset="merlin", focus_skill=None),
             _prediction(merlin_id, "baseline")),
    ]

    with pytest.raises(ValueError, match="mix synthetic and MERLIN"):
        false_positives.summarize(_saved_run(tmp_path, monkeypatch, rows), draws=10)


def test_common_scope_rejects_a_comparison_method_missing_llm_ids(tmp_path, monkeypatch):
    gold_a, gold_b = _gold("a"), _gold("b")
    rows = [
        _row("a", "llm", gold_a, _prediction("a", "llm")),
        _row("b", "llm", gold_b, _prediction("b", "llm")),
        _row("a", "baseline", gold_a, _prediction("a", "baseline")),
    ]

    with pytest.raises(ValueError, match="missing 1 requested common rows"):
        false_positives.summarize(_saved_run(tmp_path, monkeypatch, rows), scope="llm_common", draws=10)


def test_zero_negative_denominator_and_undefined_bootstrap_draws_are_explicit(tmp_path, monkeypatch):
    example_id = "error-only"
    gold = _gold(example_id, outcome="incorrect", labels=["noun_gender"])
    prediction = _prediction(example_id, "baseline", outcome="incorrect", labels=["noun_gender"])
    result = false_positives.summarize(
        _saved_run(tmp_path, monkeypatch, [_row(example_id, "baseline", gold, prediction)]), draws=13
    )

    method = result["methods"]["baseline"]
    interval = method["bootstrap_95"]
    assert method["negative_count"] == 0
    assert method["false_positive_rate"] is None
    assert interval["low"] is None and interval["high"] is None
    assert interval["undefined_draw_count"] == 13
    assert interval["undefined_draw_fraction"] == 1.0
    assert interval["undefined_draw_reason"]


def test_cli_authenticates_source_and_emits_provenance_without_mutating_run(tmp_path, capsys):
    import argparse
    from delearn.evaluation.cli import execute, register
    from delearn.repro import sha256

    path = tmp_path / "verified-run"
    path.mkdir()
    rows = [_row("clean", "baseline", _gold("clean"),
                 _prediction("clean", "baseline", outcome="incorrect", labels=["noun_gender"]))]
    pl.DataFrame(rows).write_parquet(path / "scored.parquet")
    manifest = {"status": "completed", "code_commit": "fixture-commit", "split": "development"}
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    files = {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in path.iterdir()}
    (path / "artifact_index.json").write_text(json.dumps({"files": files}), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in path.iterdir()}
    parser = argparse.ArgumentParser()
    register(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(["evaluation", "false-positives", "--out", str(path)])
    execute(args)
    result = json.loads(capsys.readouterr().out)
    assert result["methods"]["baseline"]["false_positive_numerator"] == 1
    assert result["methods"]["baseline"]["bootstrap_95"]["low"] == 1.0
    assert result["metadata"]["source"] == {
        "producing_commit": "fixture-commit", "split": "development",
        "artifact_index_sha256": sha256(path / "artifact_index.json"),
        "scored_parquet_sha256": sha256(path / "scored.parquet"),
    }
    assert result["metadata"]["analysis_source_sha256"] == sha256(Path(false_positives.__file__))
    assert {p.name: p.read_bytes() for p in path.iterdir()} == before
    (path / "scored.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Artifact changed"):
        execute(args)
