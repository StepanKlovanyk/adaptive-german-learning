"""Small independent checks of saved-output routing, scoring and action bounds."""
from __future__ import annotations

from copy import deepcopy
import inspect
from itertools import product
import json

import numpy as np
import polars as pl
import pytest

from experiments.supplementary import diagnosis_routing as routing

pytestmark = pytest.mark.research


def prediction(outcome="unknown", labels=(), parse_status="valid"):
    return {"outcome": outcome, "labels": list(labels), "parse_status": parse_status}


def gold(outcome="correct", labels=(), *, cluster="cluster-a", dataset="synthetic", variant="clean"):
    return {"outcome": outcome, "labels": list(labels), "cluster": cluster,
            "dataset": dataset, "variant": variant, "focus_skill": "noun_gender"}


def sources(dictionary=None, spacy=None, llm=None):
    result = {"dictionary": dictionary or prediction(), "spacy": spacy or prediction(),
              "task_label_copy": prediction(), "llm": llm or prediction()}
    result["frozen_directional"] = routing.directional(result)
    return result


def test_router_has_only_prediction_inputs_and_anchors_without_consulting_llm():
    assert list(inspect.signature(routing.choose).parameters) == ["name", "sources"]
    d = prediction("incorrect", ("noun_gender",))
    # There is no gold, focus, variant, dataset or LLM entry to consult.
    inputs = {"dictionary": d, "spacy": prediction()}
    for name in ("llm_hybrid", "llm_anchored_negative", "dictionary_negative_anchor"):
        assert routing.choose(name, inputs) == (d, 0)
    inputs["dictionary"] = prediction("correct")
    for name in ("llm_anchored_consensus", "dictionary_correct_anchor"):
        assert routing.choose(name, inputs) == (inputs["dictionary"], 0)
    with pytest.raises(ValueError, match="Unknown route"):
        routing.choose("other", inputs)


def test_consensus_compares_complete_native_labels_before_scoring_projection():
    d = prediction("incorrect", ("noun_gender",))
    s = prediction("incorrect", ("prep_case",))
    inputs = sources(d, s, prediction("incorrect", ("partizip_ii",)))
    assert routing.choose("pair_consensus", inputs) == (routing.ABSTAIN, 0)
    assert routing.choose("llm_anchored_consensus", inputs) == (routing.ABSTAIN, 1)
    inputs["llm"] = deepcopy(d)
    assert routing.choose("llm_anchored_consensus", inputs) == (d, 1)
    inputs["spacy"] = prediction("incorrect", ("noun_gender", "prep_case"))
    assert routing.choose("pair_consensus", inputs) == (routing.ABSTAIN, 0)


def test_negative_fallback_suppresses_acceptance_and_failure_but_keeps_negative_labels():
    for l in (prediction("correct"), prediction("invalid_output", parse_status="invalid")):
        inputs = sources(llm=l)
        assert routing.choose("llm_hybrid", inputs) == (l, 1)
        assert routing.choose("llm_anchored_negative", inputs) == (routing.ABSTAIN, 1)
    l = prediction("incorrect", ("noun_gender", "prep_case"))
    assert routing.choose("llm_anchored_negative", sources(llm=l)) == (l, 1)


def test_frozen_route_requires_explicit_saved_prediction_and_preserves_dictionary_failure():
    d = prediction("invalid_output", parse_status="invalid")
    inputs = sources(d, prediction("incorrect", ("noun_gender",)))
    assert routing.choose("conservative_hybrid", inputs)[0] == inputs["spacy"]
    assert routing.choose("frozen_directional", inputs) == (d, 0)
    del inputs["frozen_directional"]
    with pytest.raises(ValueError, match="Explicit saved"):
        routing.choose("frozen_directional", inputs)


@pytest.mark.parametrize(("g", "p", "category"), [
    (gold("incorrect", ("noun_gender",)), prediction("correct"), "false_accept"),
    (gold(), prediction("incorrect", ("noun_gender",)), "false_reject"),
    (gold("incorrect", ("noun_gender",)), prediction("incorrect", ("noun_gender", "prep_case")), "wrong_labels"),
    (gold("unknown"), prediction("correct"), "unsupported_decision"),
])
def test_complete_feedback_errors_require_exact_outcome_and_full_labels(g, p, category):
    counts = routing.score(g, p, 0)
    assert counts["error"] == counts[category] == counts["decisive"] == 1
    assert counts["correct_feedback"] == counts["exact"] == 0
    assert sum(counts[name] for name in ("false_accept", "false_reject", "wrong_labels", "unsupported_decision")) == 1


def test_exact_unknown_abstention_and_technical_match_are_not_useful_decisive_feedback():
    unknown = routing.score(gold("unknown"), prediction(), 0)
    assert unknown["exact"] == unknown["abstain"] == 1
    assert unknown["correct_feedback"] == unknown["error"] == 0
    failed = routing.score(gold(), prediction("correct", parse_status="invalid"), 0)
    assert failed["exact"] == failed["technical_failure"] == failed["abstain"] == 1
    assert failed["correct_feedback"] == failed["error"] == 0
    broad = gold("incorrect", ("article_case",), dataset="merlin")
    assert routing.useful(broad, prediction("incorrect", ("noun_gender", "prep_case"))) == 1
    assert routing.useful(broad, prediction("incorrect", ("noun_gender", "partizip_ii"))) == 0


def test_restricted_ceiling_equals_exhaustive_action_oracle_and_excludes_own_diagnosis():
    ids = ["a", "b", "c", "d"]
    gs = {"a": gold(), "b": gold("incorrect", ("noun_gender",)),
          "c": gold("incorrect", ("partizip_ii",)), "d": gold("unknown")}
    ps = {"a": sources(prediction("correct"), llm=prediction("incorrect", ("noun_gender",))),
          "b": sources(llm=prediction("incorrect", ("noun_gender",))),
          "c": sources(prediction("incorrect", ("partizip_ii",)), llm=prediction("incorrect", ("noun_gender",))),
          "d": sources()}
    # This oracle uses literal outcome/label comparisons and enumerates every
    # permitted selector rather than calling the production scoring function.
    actions = [[prediction("correct"), ps[i]["llm"], prediction()] for i in ids]

    def correctness(i, p):
        return int(p["parse_status"] == "valid" and p["outcome"] in {"correct", "incorrect"}
                   and p["outcome"] == gs[i]["outcome"] and set(p["labels"]) == set(gs[i]["labels"]))

    oracle = max(sum(correctness(i, actions[j][selected[j]]) for j, i in enumerate(ids))
                 for selected in product(range(3), repeat=len(ids)))
    result, counts = routing.restricted_action_ceiling(ids, gs, ps, ["cluster-a"], np.ones((7, 1), dtype=int))
    assert result["oracle_complete_correct"] == oracle == 2
    assert sum(result["sharp_witness_action_counts"].values()) == len(ids)
    assert result["pointwise_action_checks"] == 3 * len(ids)
    assert result["contrasts"]["llm_hybrid"]["difference_count"] == 1
    assert result["contrasts"]["llm_hybrid"]["ci95"] == [.25, .25]
    assert counts["rows"][0]["values"] == [4, 2, 3, 3, 1, 1]


def test_cluster_intervals_use_paired_variable_denominators_and_are_order_invariant():
    gs, ps = {}, {}
    for number in range(6):
        i = str(number)
        cluster = "small" if number < 2 else "large"
        negative = number % 2 == 1
        gs[i] = gold("incorrect" if negative else "correct", ("article_case",) if negative else (),
                     cluster=cluster, dataset="merlin", variant="corrupted" if negative else "clean")
        l = prediction("incorrect", ("noun_gender",)) if number == 1 else prediction("correct")
        ps[i] = sources(llm=l)
    result, _ = routing.analyze("merlin", list(gs), gs, ps, seed=31, draws=79)
    reversed_result, _ = routing.analyze("merlin", list(reversed(gs)), gs, ps, seed=31, draws=79)
    assert result == reversed_result
    # Sorted clusters are large then small; their independent numerators are
    # two and two, while their attempt denominators are four and two.
    weights = np.random.Generator(np.random.PCG64(31)).multinomial(2, [.5, .5], size=79)
    rates = (weights @ np.array([2, 2])) / (weights @ np.array([4, 2]))
    expected = np.quantile(rates, [.025, .975], method="linear")
    np.testing.assert_array_equal(result["methods"]["llm"]["ci95"]["yield"], expected)
    assert result["cluster_size_counts"] == {2: 1, 4: 1}
    assert all(c["ci98_75"] is None for c in result["primary_contrasts"])


def make_run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    scored, raw, routes = [], [], []
    for i, outcome in (("a", "correct"), ("b", "incorrect")):
        g = gold(outcome, ("noun_gender",) if outcome == "incorrect" else (),
                 variant="corrupted" if outcome == "incorrect" else "clean")
        g["example_id"] = i
        one = sources(prediction("correct") if outcome == "correct" else prediction(),
                      prediction("incorrect", ("noun_gender",)) if outcome == "incorrect" else prediction("correct"),
                      prediction(outcome, ("noun_gender",) if outcome == "incorrect" else ()))
        for method in ("dictionary", "spacy", "task_label_copy", "llm"):
            p = {**one[method], "example_id": i, "method": method, "features": []}
            shared = {"example_id": i, "method": method, "split": "test", "source_manifest_hash": "source-seal"}
            scored.append({**shared, "gold": json.dumps(g), "prediction": json.dumps(p)})
            raw.append({**shared, **p, "labels": json.dumps(p["labels"]), "features": "[]"})
        routes.append({"example_id": i, "prediction": {**one["frozen_directional"], "example_id": i}})
    pl.DataFrame(scored).write_parquet(run / "scored.parquet")
    pl.DataFrame(raw).write_parquet(run / "predictions.parquet")
    routing.write_json(run / "metrics.json", {})
    routing.write_json(run / "attempted_panel.json", {
        "ids": ["a", "b"], "code_commit": "source-commit",
        "source": {"split": "test", "seal_sha256": "source-seal"},
        "logical_slots": [{"example_id": i, "component": "diagnosis", "replicate": 0} for i in ("a", "b")],
    })
    routing.write_json(run / "artifact_index.json", {"files": {
        name: {"sha256": routing.sha256(run / name), "bytes": (run / name).stat().st_size}
        for name in ("scored.parquet", "predictions.parquet", "metrics.json", "attempted_panel.json")}})
    reference = tmp_path / "reference.json"
    routing.write_json(reference, {"metadata": {
        "dataset": "synthetic", "scope": "full", "attempted": 2, "clusters": 1,
        "source_code_commit": "source-commit", "scored_sha256": routing.sha256(run / "scored.parquet"),
        "metrics_sha256": routing.sha256(run / "metrics.json"),
        "artifact_index_sha256": routing.sha256(run / "artifact_index.json"),
    }, "routing": routes})
    return run, reference


def test_loader_authenticates_report_index_attempts_and_raw_scored_fields(tmp_path):
    run, reference = make_run(tmp_path)
    gs, ps, receipt = routing.load_saved_run(run, reference, routing.sha256(reference), "synthetic")
    assert set(gs) == {"a", "b"}
    assert receipt["scored_prediction_rows_equal"] == 8
    assert receipt["attempted_llm_ids"] == receipt["saved_directional_rows_equal"] == 2
    assert routing.panel_ids("synthetic", gs, ps)["common_six"] == ["a", "b"]
    with pytest.raises(ValueError, match="Reference SHA-256"):
        routing.load_saved_run(run, reference, "0" * 64, "synthetic")
    (run / "attempted_panel.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Artifact SHA-256.*attempted_panel"):
        routing.load_saved_run(run, reference, routing.sha256(reference), "synthetic")


@pytest.mark.parametrize("broken", ["prediction_fields", "attempted_ids", "directional"])
def test_loader_rejects_internally_inconsistent_but_rehashed_inputs(tmp_path, broken):
    run, reference = make_run(tmp_path)
    report = routing.read_json(reference)
    if broken == "prediction_fields":
        rows = pl.read_parquet(run / "predictions.parquet").to_dicts()
        rows[0]["outcome"] = "unknown"
        pl.DataFrame(rows).write_parquet(run / "predictions.parquet")
    elif broken == "attempted_ids":
        attempt = routing.read_json(run / "attempted_panel.json")
        attempt["ids"] = ["a"]
        routing.write_json(run / "attempted_panel.json", attempt)
    else:
        report["routing"][0]["prediction"]["outcome"] = "unknown"
    index = routing.read_json(run / "artifact_index.json")
    for name in index["files"]:
        index["files"][name] = {"sha256": routing.sha256(run / name), "bytes": (run / name).stat().st_size}
    routing.write_json(run / "artifact_index.json", index)
    report["metadata"]["artifact_index_sha256"] = routing.sha256(run / "artifact_index.json")
    routing.write_json(reference, report)
    with pytest.raises(ValueError, match={"prediction_fields": "Raw/scored", "attempted_ids": "Attempted LLM", "directional": "rule reconstruction"}[broken]):
        routing.load_saved_run(run, reference, routing.sha256(reference), "synthetic")


@pytest.mark.parametrize("existing", ["output", "cluster_directory"])
def test_main_preserves_existing_outputs_before_reading_any_input(tmp_path, monkeypatch, existing):
    out, clusters = tmp_path / "result.json", tmp_path / "clusters"
    if existing == "output":
        preserved = out
    else:
        clusters.mkdir()
        preserved = clusters / "common_six-cluster-counts.json"
    preserved.write_bytes(b"preserved prior result\n")

    def forbidden_read(*args, **kwargs):
        pytest.fail("Existing outputs must be rejected before reading inputs")

    monkeypatch.setattr(routing, "load_saved_run", forbidden_read)
    monkeypatch.setattr(routing, "sha256", forbidden_read)
    argv = ["--out", str(out), "--cluster-out", str(clusters)]
    for dataset in ("synthetic", "merlin"):
        argv += [f"--{dataset}-run", str(tmp_path / "missing-run"),
                 f"--{dataset}-reference", str(tmp_path / "missing-reference.json"),
                 f"--{dataset}-reference-sha256", "0" * 64]
    with pytest.raises(ValueError, match="Output already exists" if existing == "output" else "Cluster output already exists"):
        routing.main(argv)
    assert preserved.read_bytes() == b"preserved prior result\n"
    assert not (clusters.exists() if existing == "output" else out.exists())


def test_exclusive_writer_preserves_file_created_after_preflight(tmp_path):
    path = tmp_path / "result.json"
    path.write_bytes(b"concurrent result\n")
    with pytest.raises(FileExistsError):
        routing.write_json(path, {"replacement": True}, exclusive=True)
    assert path.read_bytes() == b"concurrent result\n"
