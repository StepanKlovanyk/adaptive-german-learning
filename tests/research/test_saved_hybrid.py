"""Secondary hybrid routing from authenticated, completed E2 artifacts."""
from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from delearn.evaluation import hybrid
from delearn.evaluation.io import Artifacts
from delearn.evaluation.metrics import diagnosis_bootstrap, diagnosis_metrics, interval
from delearn.evaluation.panels import CONFIRMATORY_SKILLS
from delearn.evaluation.records import BROAD, Gold, Prediction
from delearn.evaluation.runner import PROTOCOL
from delearn.repro import save_json, sha256


DRAWS = 37
SEED = 181


def _gold(
    example_id: str,
    *,
    outcome: str = "correct",
    labels: list[str] | None = None,
    cluster: str | None = None,
    dataset: str = "synthetic",
    variant: str | None = None,
    focus_skill: str | None = None,
) -> Gold:
    labels = [] if labels is None else labels
    return Gold(
        example_id=example_id,
        cluster=cluster or f"cluster-{example_id}",
        dataset=dataset,
        outcome=outcome,
        labels=labels,
        variant=variant or ("clean" if outcome == "correct" else "corrupted" if outcome == "incorrect" else "control"),
        task_validity="valid" if outcome in {"correct", "unknown"} else "invalid" if outcome == "incorrect" else "unknown",
        grammaticality="unknown",
        grammar_strength="unknown",
        focus_skill=focus_skill,
    )


def _prediction(
    example_id: str,
    method: str,
    *,
    outcome: str = "correct",
    labels: list[str] | None = None,
    parse_status: str = "valid",
    terminal_reason: str | None = None,
    features: list[str] | None = None,
    latency_ms: float = 1.25,
) -> Prediction:
    if outcome == "invalid_output" and terminal_reason is None:
        terminal_reason = "fixture-invalid-output"
    return Prediction(
        example_id=example_id,
        method=method,
        outcome=outcome,
        labels=[] if labels is None else labels,
        parse_status=parse_status,
        terminal_reason=terminal_reason,
        features=[] if features is None else features,
        latency_ms=latency_ms,
    )


def _panel_ids(gold: list[Gold], by_method: dict[str, list[Prediction]]) -> dict[str, list[str]]:
    cluster_labels: dict[str, set[str]] = {}
    for g in gold:
        if g.variant == "corrupted":
            cluster_labels.setdefault(g.cluster, set()).update(g.labels)
    cluster_focus = {c: next(iter(labels)) for c, labels in cluster_labels.items() if len(labels) == 1}
    core = [
        g.example_id
        for g in gold
        if g.dataset == "synthetic"
        and g.variant in {"clean", "corrupted"}
        and (g.focus_skill or cluster_focus.get(g.cluster)) in CONFIRMATORY_SKILLS
    ]
    llm_ids = [p.example_id for p in by_method.get("llm", [])]
    return {
        "full": [g.example_id for g in gold],
        "llm_common": llm_ids,
        "six_skill_llm_common": [i for i in core if i in set(llm_ids)],
        "six_skill_scope": core,
    }


def _published_metrics(
    gold: list[Gold], by_method: dict[str, list[Prediction]], *, draws: int, seed: int
) -> dict:
    panels = {}
    for name, ids in _panel_ids(gold, by_method).items():
        if not ids:
            continue
        chosen = set(ids)
        subset = [g for g in gold if g.example_id in chosen]
        methods = {
            method: [p for p in predictions if p.example_id in chosen]
            for method, predictions in by_method.items()
            if chosen <= {p.example_id for p in predictions}
        }
        fixed = CONFIRMATORY_SKILLS if name.startswith("six_skill") else None
        bootstrap, _, _ = diagnosis_bootstrap(
            subset, methods, draws=draws, seed=seed, fixed_classes=fixed
        )
        panels[name] = {
            "bootstrap": bootstrap,
            "methods": {
                method: diagnosis_metrics(subset, predictions, method, fixed_classes=fixed)
                for method, predictions in methods.items()
            },
            "fixed_classes": list(fixed) if fixed is not None else None,
        }
    return panels


def _saved_run(
    tmp_path,
    gold: list[Gold],
    by_method: dict[str, list[Prediction]],
    *,
    draws: int = DRAWS,
    seed: int = SEED,
    name: str = "saved-e2",
) -> tuple:
    path = tmp_path / name
    artifacts = Artifacts(
        path,
        "e2",
        {"split": "development", "seal_sha256": "a" * 64},
        {"mode": "authored-fixture"},
        PROTOCOL,
    )
    gold_by_id = {g.example_id: g for g in gold}
    rows = [
        {
            "example_id": prediction.example_id,
            "method": method,
            "gold": gold_by_id[prediction.example_id].model_dump(mode="json"),
            "prediction": prediction.model_dump(mode="json"),
        }
        for method, predictions in by_method.items()
        for prediction in predictions
    ]
    artifacts.rows("scored.parquet", rows)
    metrics = _published_metrics(gold, by_method, draws=draws, seed=seed)
    artifacts.finish(metrics, {"fixture": "small authored rows; no external data"})
    return path, rows


def _reauthenticate(path, filename: str) -> None:
    index_path = path / "artifact_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    file_path = path / filename
    index["files"][filename] = {"sha256": sha256(file_path), "bytes": file_path.stat().st_size}
    save_json(index_path, index)


def _routing_fixture():
    cases = [
        # The selected dictionary result is preserved even when spaCy disagrees.
        ("decisive-clean", "correct", [], "correct", [], "valid", "incorrect", ["noun_gender"], "valid"),
        ("decisive-error", "incorrect", ["noun_gender"], "incorrect", ["noun_gender"], "valid", "correct", [], "valid"),
        # A decisive but wrong dictionary label is still authoritative.
        ("decisive-wrong-label", "incorrect", ["noun_gender"], "incorrect", ["prep_case"], "valid", "incorrect", ["noun_gender"], "valid"),
        # Unknown may exactly agree with gold, but is not a decisive dictionary result.
        ("unknown-exact", "unknown", [], "unknown", [], "valid", "unknown", [], "valid"),
        ("unknown-fallback", "correct", [], "unknown", [], "valid", "incorrect", ["noun_gender"], "valid"),
        ("ambiguous-fallback", "incorrect", ["noun_gender"], "ambiguous", [], "valid", "ambiguous", [], "valid"),
        ("invalid-fallback", "correct", [], "invalid_output", [], "valid", "invalid_output", [], "invalid"),
        ("parse-error-fallback", "incorrect", ["noun_gender"], "incorrect", ["noun_gender"], "timeout", "incorrect", ["prep_case"], "timeout"),
        ("status-error-fallback", "correct", [], "correct", [], "error", "unknown", [], "unavailable"),
    ]
    gold, dictionary, spacy = [], [], []
    for (example_id, gold_outcome, gold_labels, dict_outcome, dict_labels, dict_status,
         spacy_outcome, spacy_labels, spacy_status) in cases:
        variant = "clean" if gold_outcome == "correct" else "corrupted" if gold_outcome == "incorrect" else "control"
        gold.append(_gold(example_id, outcome=gold_outcome, labels=gold_labels, variant=variant))
        dict_reason = {
            "invalid-fallback": "dictionary-reported-invalid",
            "parse-error-fallback": "dictionary-timeout",
            "status-error-fallback": "dictionary-transport-error",
        }.get(example_id)
        spacy_reason = {
            "unknown-exact": "spacy-abstained",
            "ambiguous-fallback": "spacy-ambiguous",
            "invalid-fallback": "spacy-invalid-json",
            "parse-error-fallback": "spacy-analyzer-error",
            "status-error-fallback": "spacy-unavailable",
        }.get(example_id)
        dictionary.append(
            _prediction(
                example_id,
                "dictionary",
                outcome=dict_outcome,
                labels=dict_labels,
                parse_status=dict_status,
                terminal_reason=dict_reason,
                features=["dictionary-feature:" + example_id],
                latency_ms=2.5,
            )
        )
        spacy.append(
            _prediction(
                example_id,
                "spacy",
                outcome=spacy_outcome,
                labels=spacy_labels,
                parse_status=spacy_status,
                terminal_reason=spacy_reason,
                features=["spacy-feature:" + example_id],
                latency_ms=3.5,
            )
        )
    return gold, {"dictionary": dictionary, "spacy": spacy}


def _synthetic_fixture(*, skills=CONFIRMATORY_SKILLS, include_llm=True, extras=True):
    gold: list[Gold] = []
    for skill in skills:
        cluster = f"pair-{skill}"
        gold.extend(
            [
                _gold(f"{skill}-clean", cluster=cluster, variant="clean"),
                _gold(f"{skill}-corrupted", outcome="incorrect", labels=[skill], cluster=cluster, variant="corrupted"),
            ]
        )
    if extras:
        gold.extend(
            [
                _gold("passive-clean", cluster="pair-passive", variant="clean", focus_skill="passive_aux"),
                _gold("passive-corrupted", outcome="incorrect", labels=["passive_aux"], cluster="pair-passive", variant="corrupted", focus_skill="passive_aux"),
                # Multiple corrupted labels make cluster inference ambiguous; explicit focus still takes priority.
                _gold("multi-error-a", outcome="incorrect", labels=["noun_gender"], cluster="multi", variant="corrupted"),
                _gold("multi-error-b", outcome="incorrect", labels=["prep_case"], cluster="multi", variant="corrupted"),
                _gold("explicit-focus", cluster="multi", variant="clean", focus_skill="noun_gender"),
                _gold("focused-control", variant="control", focus_skill="noun_gender"),
            ]
        )
    dictionary = [
        _prediction(g.example_id, "dictionary", outcome=g.outcome, labels=g.labels)
        for g in gold
    ]
    spacy = [
        _prediction(g.example_id, "spacy", outcome=g.outcome, labels=g.labels)
        for g in gold
    ]
    by_method = {"dictionary": dictionary, "spacy": spacy}
    if include_llm:
        omitted = f"{skills[0]}-corrupted"
        llm_ids = {g.example_id for g in gold if g.example_id != omitted}
        by_method["llm"] = [
            _prediction(g.example_id, "llm", outcome="unknown")
            for g in gold
            if g.example_id in llm_ids
        ]
    return gold, by_method


@pytest.mark.research
def test_saved_hybrid_routes_only_decisive_dictionary_outputs_and_preserves_fallbacks(tmp_path):
    gold, by_method = _routing_fixture()
    path, _ = _saved_run(tmp_path, gold, by_method)

    result = hybrid.summarize(path, draws=DRAWS, seed=SEED)

    assert result["metadata"]["classification"] == "secondary_not_part_of_confirmatory_family"
    assert result["baseline_reproduction"]["mismatches"] == 0
    assert result["baseline_reproduction"]["checks"] > 0
    assert result["routing"]["dictionary_used"] == 3
    assert result["routing"]["spacy_fallback"] == 6
    assert result["routing"]["fallback_by_reason"] == {
        "ambiguous": 1,
        "invalid_output": 1,
        "invalid_parse_status": 2,
        "unknown": 2,
    }

    rows = {row["example_id"]: row for row in result["routing"]["rows"]}
    assert rows["decisive-clean"]["selected_method"] == "dictionary"
    assert rows["decisive-error"]["selected_method"] == "dictionary"
    assert rows["decisive-wrong-label"]["selected_method"] == "dictionary"
    assert rows["unknown-exact"]["selected_method"] == "spacy"
    assert rows["unknown-exact"]["prediction"]["outcome"] == "unknown"
    assert rows["unknown-exact"]["prediction"]["features"] == ["spacy-feature:unknown-exact"]
    assert rows["invalid-fallback"]["prediction"]["outcome"] == "invalid_output"
    assert rows["invalid-fallback"]["prediction"]["parse_status"] == "invalid"
    assert rows["invalid-fallback"]["prediction"]["terminal_reason"] == "spacy-invalid-json"
    assert rows["parse-error-fallback"]["prediction"]["parse_status"] == "timeout"
    assert rows["parse-error-fallback"]["prediction"]["terminal_reason"] == "spacy-analyzer-error"
    assert rows["parse-error-fallback"]["prediction"]["features"] == ["spacy-feature:parse-error-fallback"]
    assert rows["status-error-fallback"]["prediction"]["parse_status"] == "unavailable"
    assert rows["status-error-fallback"]["prediction"]["terminal_reason"] == "spacy-unavailable"

    for example_id in ("decisive-clean", "decisive-error", "decisive-wrong-label"):
        expected = next(p for p in by_method["dictionary"] if p.example_id == example_id)
        expected = expected.model_copy(update={"method": "hybrid"}).model_dump(mode="json")
        assert rows[example_id]["prediction"] == expected
    unknown_exact = result["methods"]["hybrid"]
    assert unknown_exact["exact_accuracy"]["numerator"] == 3
    assert unknown_exact["decisive_coverage"]["numerator"] == 4
    assert unknown_exact["clean_false_positives"]["numerator"] == 1
    assert unknown_exact["clean_false_positives"]["denominator"] == 4
    assert unknown_exact["clean_false_positives"]["rate"] == 0.25
    assert set(unknown_exact["clean_false_positives"]["bootstrap_95"]) == {
        "low", "high", "undefined_draw_count", "undefined_draw_fraction", "undefined_draw_reason"
    }
    assert set(unknown_exact["bootstrap_95"]) == set(result["methods"]["dictionary"]["bootstrap_95"])


@pytest.mark.research
def test_saved_scopes_match_runner_panels_without_padding_and_support_no_llm_scope(tmp_path):
    gold, by_method = _synthetic_fixture(include_llm=True)
    path, _ = _saved_run(tmp_path, gold, by_method)

    full = hybrid.summarize(path, scope="full", draws=DRAWS, seed=SEED)
    common = hybrid.summarize(path, scope="llm_common", draws=DRAWS, seed=SEED)
    six_common = hybrid.summarize(path, scope="six_skill_llm_common", draws=DRAWS, seed=SEED)

    expected_core = set(_panel_ids(gold, by_method)["six_skill_scope"])
    llm_ids = {p.example_id for p in by_method["llm"]}
    assert full["metadata"]["attempted"] == len(gold)
    assert common["metadata"]["attempted"] == len(llm_ids)
    assert six_common["metadata"]["attempted"] == len(expected_core & llm_ids)
    assert "passive-clean" not in {r["example_id"] for r in six_common["routing"]["rows"]}
    common_ids = {r["example_id"] for r in common["routing"]["rows"]}
    assert "passive-clean" in common_ids and "focused-control" in common_ids
    assert full["methods"]["dictionary"]["attempted"] == len(gold)

    no_llm_gold, no_llm_methods = _synthetic_fixture(skills=("noun_gender",), include_llm=False, extras=False)
    no_llm_path, _ = _saved_run(tmp_path, no_llm_gold, no_llm_methods, name="offline-e2")
    six_scope = hybrid.summarize(no_llm_path, scope="six_skill_scope", draws=DRAWS, seed=SEED)
    assert six_scope["metadata"]["attempted"] == len(no_llm_gold)
    assert list(six_scope["methods"]["hybrid"]["classes"]) == list(CONFIRMATORY_SKILLS)
    assert six_scope["methods"]["hybrid"]["classes"]["prep_case"]["f1"] == 0.0


@pytest.mark.research
def test_six_skill_filter_uses_single_corrupted_label_fallback_and_explicit_focus(tmp_path):
    gold, by_method = _synthetic_fixture(include_llm=False)
    path, _ = _saved_run(tmp_path, gold, by_method)

    result = hybrid.summarize(path, scope="six_skill_scope", draws=DRAWS, seed=SEED)
    selected = {row["example_id"] for row in result["routing"]["rows"]}

    assert {f"{skill}-clean" for skill in CONFIRMATORY_SKILLS} <= selected
    assert {f"{skill}-corrupted" for skill in CONFIRMATORY_SKILLS} <= selected
    assert "explicit-focus" in selected
    assert "multi-error-a" not in selected and "multi-error-b" not in selected
    assert "passive-clean" not in selected and "passive-corrupted" not in selected
    assert "focused-control" not in selected


@pytest.mark.research
def test_merlin_llm_common_scope_keeps_all_rows_and_uses_broad_classes(tmp_path):
    gold = [
        _gold("merlin-clean", dataset="merlin", variant="clean"),
        _gold("merlin-article", outcome="incorrect", labels=["article_case"], dataset="merlin", variant="corrupted"),
        _gold("merlin-verb", outcome="incorrect", labels=["verb_form"], dataset="merlin", variant="outside_primary_variant"),
    ]
    fine_labels = {"article_case": "noun_gender", "verb_form": "partizip_ii", "auxiliary": "perfekt_aux"}
    dictionary, spacy, llm = [], [], []
    for g in gold:
        pred_outcome = g.outcome
        pred_labels = [fine_labels[label] for label in g.labels]
        dictionary.append(_prediction(g.example_id, "dictionary", outcome=pred_outcome, labels=pred_labels))
        spacy.append(_prediction(g.example_id, "spacy", outcome=pred_outcome, labels=pred_labels))
        llm.append(_prediction(g.example_id, "llm", outcome="unknown"))
    path, _ = _saved_run(tmp_path, gold, {"dictionary": dictionary, "spacy": spacy, "llm": llm})

    result = hybrid.summarize(path, scope="llm_common", draws=DRAWS, seed=SEED)

    assert result["metadata"]["dataset"] == "merlin"
    assert result["metadata"]["attempted"] == 3
    assert result["metadata"]["fixed_classes"] == list(BROAD)
    assert list(result["methods"]["hybrid"]["classes"]) == list(BROAD)
    assert result["methods"]["hybrid"]["classes"]["article_case"]["tp"] == 1
    assert result["methods"]["hybrid"]["classes"]["verb_form"]["tp"] == 1


@pytest.mark.research
def test_hybrid_contrast_interval_uses_paired_cluster_bootstrap_draws(tmp_path):
    gold, by_method = _routing_fixture()
    draws, seed = 83, 712
    path, _ = _saved_run(tmp_path, gold, by_method, draws=draws, seed=seed)

    result = hybrid.summarize(path, draws=draws, seed=seed)

    routing = {row["example_id"]: Prediction.model_validate(row["prediction"]) for row in result["routing"]["rows"]}
    selected_ids = sorted(routing)
    gold_by_id = {g.example_id: g for g in gold}
    selected_gold = [gold_by_id[i] for i in selected_ids]
    selected_hybrid = [routing[i] for i in selected_ids]
    selected_spacy = [p for p in by_method["spacy"] if p.example_id in set(selected_ids)]
    _, distributions, weights = diagnosis_bootstrap(
        selected_gold,
        {"hybrid": selected_hybrid, "spacy": selected_spacy},
        draws=draws,
        seed=seed,
    )
    assert np.all(weights.sum(axis=1) == len({g.cluster for g in selected_gold}))
    for metric, contrast in zip(("macro_f1", "exact_accuracy"), result["contrasts"], strict=True):
        assert contrast["metric"] == metric
        assert contrast["ci95"] == interval(distributions["hybrid"][metric] - distributions["spacy"][metric])
        assert contrast["difference"] == (
            result["methods"]["hybrid"][metric]
            if metric == "macro_f1"
            else result["methods"]["hybrid"][metric]["value"]
        ) - (
            result["methods"]["spacy"][metric]
            if metric == "macro_f1"
            else result["methods"]["spacy"][metric]["value"]
        )


@pytest.mark.research
def test_bootstrap_draws_and_seed_must_match_saved_metrics(tmp_path):
    gold, by_method = _routing_fixture()
    path, _ = _saved_run(tmp_path, gold, by_method)

    with pytest.raises(ValueError, match="Bootstrap settings must match published metrics"):
        hybrid.summarize(path, draws=DRAWS + 1, seed=SEED)
    with pytest.raises(ValueError, match="Bootstrap settings must match published metrics"):
        hybrid.summarize(path, draws=DRAWS, seed=SEED + 1)


@pytest.mark.research
@pytest.mark.parametrize("tamper", ["point", "interval"])
def test_authenticated_but_altered_saved_baselines_are_rejected(tmp_path, tamper):
    gold, by_method = _routing_fixture()
    path, _ = _saved_run(tmp_path, gold, by_method)
    metrics_path = path / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if tamper == "point":
        metrics["full"]["methods"]["dictionary"]["exact_accuracy"]["numerator"] += 1
    else:
        metrics["full"]["bootstrap"]["methods"]["dictionary"]["macro_f1"]["low"] += 0.001
    save_json(metrics_path, metrics)
    _reauthenticate(path, "metrics.json")

    with pytest.raises(ValueError, match="Published baseline mismatch|Published baseline bootstrap mismatch"):
        hybrid.summarize(path, draws=DRAWS, seed=SEED)


@pytest.mark.research
def test_full_scope_rejects_different_baseline_ids_and_common_scope_never_pads(tmp_path):
    gold, by_method = _synthetic_fixture(include_llm=True, extras=False)
    by_method["spacy"] = by_method["spacy"][:-1]
    path, _ = _saved_run(tmp_path, gold, by_method)

    with pytest.raises(ValueError, match="Full dictionary/spacy ID sets differ"):
        hybrid.summarize(path, scope="full", draws=DRAWS, seed=SEED)
    with pytest.raises(ValueError, match="Method 'spacy' is missing requested scope rows"):
        hybrid.summarize(path, scope="llm_common", draws=DRAWS, seed=SEED)


@pytest.mark.research
@pytest.mark.parametrize("corruption", ["duplicate", "inconsistent_gold"])
def test_authenticated_saved_rows_reject_duplicate_pairs_and_inconsistent_gold(tmp_path, corruption):
    gold, by_method = _synthetic_fixture(skills=("noun_gender",), include_llm=False, extras=False)
    path, rows = _saved_run(tmp_path, gold, by_method)
    scored_path = path / "scored.parquet"
    frame = pl.read_parquet(scored_path)
    if corruption == "duplicate":
        frame = pl.concat([frame, frame.head(1)], how="vertical")
    else:
        target_id = gold[0].example_id
        row_index = next(
            i for i, row in enumerate(frame.iter_rows(named=True))
            if row["example_id"] == target_id and row["method"] == "spacy"
        )
        saved = frame.row(row_index, named=True)
        changed = Gold.model_validate_json(saved["gold"]).model_copy(update={"cluster": "different-cluster"})
        frame = frame.with_row_index("__row").with_columns(
            pl.when(pl.col("__row") == row_index)
            .then(pl.lit(changed.model_dump_json()))
            .otherwise(pl.col("gold"))
            .alias("gold")
        ).drop("__row")
    frame.write_parquet(scored_path)
    _reauthenticate(path, "scored.parquet")

    expected = "Duplicate method/example rows" if corruption == "duplicate" else "Gold differs across methods"
    with pytest.raises(ValueError, match=expected):
        hybrid.summarize(path, draws=DRAWS, seed=SEED)


@pytest.mark.research
def test_artifact_tampering_and_missing_saved_metrics_are_rejected(tmp_path):
    gold, by_method = _synthetic_fixture(skills=("noun_gender",), include_llm=False, extras=False)
    tampered, _ = _saved_run(tmp_path, gold, by_method, name="tampered-e2")
    with (tampered / "scored.parquet").open("ab") as stream:
        stream.write(b"unverified-change")
    with pytest.raises(ValueError, match="Artifact changed"):
        hybrid.summarize(tampered, draws=DRAWS, seed=SEED)

    missing, _ = _saved_run(tmp_path, gold, by_method, name="missing-metrics-e2")
    (missing / "metrics.json").unlink()
    with pytest.raises(ValueError, match="Artifact inventory changed"):
        hybrid.summarize(missing, draws=DRAWS, seed=SEED)
