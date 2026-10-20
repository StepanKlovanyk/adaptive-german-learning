"""Exploratory routing and restricted-action bounds from saved diagnosis outputs.

No inference, fitting or application policy changes are performed. All attempts,
including abstentions and technical failures, remain in rate denominators.
The ceiling permits only empty-label confirmation, unchanged saved LLM output,
and abstention. Its gold-informed witness is not an implementable key matcher.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import polars as pl

GROUP = {
    "noun_gender": "article_case", "prep_case": "article_case",
    "perfekt_aux": "auxiliary", "passive_aux": "auxiliary",
    "partizip_ii": "verb_form", "praeteritum_strong": "verb_form",
    "praesens_form": "verb_form",
}
SKILLS = tuple(k for k in GROUP if k != "passive_aux") + ("passive_aux",)
ABSTAIN = {"outcome": "unknown", "labels": [], "parse_status": "valid"}
ACCEPT = {"outcome": "correct", "labels": [], "parse_status": "valid"}
BASE = ("dictionary", "spacy", "task_label_copy", "hybrid",
        "conservative_hybrid", "spacy_negative_only", "pair_consensus")
LLM = ("llm", "llm_hybrid", "llm_anchored_negative", "llm_anchored_consensus",
       "dictionary_correct_anchor", "dictionary_negative_anchor")
FIELDS = ("n", "exact", "decisive", "correct_feedback", "error", "false_accept",
          "false_reject", "wrong_labels", "unsupported_decision", "abstain",
          "llm_consulted", "gold_correct", "gold_incorrect", "technical_failure")
METRICS = {"yield": "correct_feedback", "error_rate": "error",
           "exact_accuracy": "exact", "coverage": "decisive",
           "llm_fraction": "llm_consulted"}
FAMILY_QUANTILES = (.00625, .99375)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value, *, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def valid(prediction):
    return prediction["parse_status"] == "valid" and prediction["outcome"] in {"correct", "incorrect"}


def signature(prediction):
    return prediction["parse_status"], prediction["outcome"], tuple(sorted(set(prediction["labels"])))


def choose(name, sources):
    """Route predictions only: gold, focus, variant and dataset are unavailable.

    Frozen directional output is an explicit saved source, authenticated by the
    loader. Consensus compares native labels before any scoring projection.
    The second return value counts potential consultations, not executed calls.
    """
    require(name in BASE + LLM + ("frozen_directional",), "Unknown route")
    if name in sources:
        return sources[name], int(name == "llm")
    d, s = sources["dictionary"], sources["spacy"]
    if name == "pair_consensus":
        return (d if valid(d) and valid(s) and signature(d) == signature(s) else ABSTAIN), 0
    if name == "spacy_negative_only":
        return (s if valid(s) and s["outcome"] == "incorrect" else ABSTAIN), 0
    if name == "llm_anchored_consensus":
        if valid(d) and d["outcome"] == "correct":
            return d, 0
        candidates = [p for p in (d, s, sources["llm"]) if valid(p) and p["outcome"] == "incorrect"]
        frequencies = Counter(tuple(sorted(set(p["labels"]))) for p in candidates)
        for p in candidates:
            labs = tuple(sorted(set(p["labels"])))
            if labs and frequencies[labs] >= 2:
                return p, 1
        return ABSTAIN, 1
    if name in {"dictionary_correct_anchor", "dictionary_negative_anchor"}:
        outcome = "correct" if name == "dictionary_correct_anchor" else "incorrect"
        return (d, 0) if valid(d) and d["outcome"] == outcome else (sources["llm"], 1)
    require(name != "frozen_directional", "Explicit saved directional prediction is required")
    if valid(d):
        return d, 0
    if name == "hybrid":
        return s, 0
    if name == "conservative_hybrid":
        return (s if valid(s) and s["outcome"] == "incorrect" else ABSTAIN), 0
    l = sources["llm"]
    if name == "llm_hybrid":
        return l, 1
    assert name == "llm_anchored_negative", name
    return (l if valid(l) and l["outcome"] == "incorrect" else ABSTAIN), 1


def directional(sources):
    """Reconstruct the saved directional rule solely to check its provenance."""
    d, s = sources["dictionary"], sources["spacy"]
    if d["parse_status"] != "valid" or d["outcome"] == "invalid_output" or valid(d):
        return d
    return ABSTAIN if valid(s) and s["outcome"] == "correct" else s


def projected_labels(gold, prediction):
    return {GROUP[x] for x in prediction["labels"]} if gold["dataset"] == "merlin" else set(prediction["labels"])


def exact(gold, prediction):
    # Source-compatible exactness may reward abstention on unknown controls.
    return prediction["outcome"] == gold["outcome"] and projected_labels(gold, prediction) == set(gold["labels"])


def useful(gold, prediction):
    return int(valid(prediction) and exact(gold, prediction))


def score(gold, prediction, use):
    decisive, eq = valid(prediction), exact(gold, prediction)
    counts = dict.fromkeys(FIELDS, 0)
    counts.update(n=1, exact=int(eq), decisive=int(decisive), correct_feedback=int(decisive and eq),
                  error=int(decisive and not eq), abstain=int(not decisive), llm_consulted=use,
                  gold_correct=int(gold["outcome"] == "correct"), gold_incorrect=int(gold["outcome"] == "incorrect"),
                  technical_failure=int(prediction["parse_status"] != "valid" or prediction["outcome"] == "invalid_output"))
    if decisive and not eq:
        if gold["outcome"] not in {"correct", "incorrect"}:
            category = "unsupported_decision"
        elif prediction["outcome"] == "correct":
            category = "false_accept"
        elif gold["outcome"] == "correct":
            category = "false_reject"
        else:
            category = "wrong_labels"
        counts[category] = 1
    assert counts["error"] == sum(counts[k] for k in ("false_accept", "false_reject", "wrong_labels", "unsupported_decision"))
    return counts


def bounds(values, quantiles=(.025, .975)):
    return np.quantile(values, quantiles, method="linear").tolist()


def validate_prediction(prediction):
    require(isinstance(prediction, dict), "Prediction must be an object")
    require(prediction["outcome"] in {"correct", "incorrect", "ambiguous", "unknown", "invalid_output"},
            "Unsupported prediction outcome")
    require(isinstance(prediction["parse_status"], str) and bool(prediction["parse_status"]), "Missing parse status")
    labels = prediction["labels"]
    require(isinstance(labels, list) and all(isinstance(x, str) and x in GROUP for x in labels),
            "Unsupported prediction labels")
    require((prediction["outcome"] == "incorrect") == bool(labels), "Inconsistent prediction labels/outcome")


def load_saved_run(run, reference, reference_sha256, dataset):
    """Authenticate a run using an independently supplied report hash.

    The pinned report binds the index, scored rows and metrics. The index binds
    predictions and attempted-panel bytes; their fields are checked below.
    It supplies explicit saved directional predictions, never new inference.
    Hash integrity does not establish the linguistic truth of the saved gold.
    """
    require(sha256(reference) == reference_sha256, "Reference SHA-256 mismatch")
    historical = read_json(reference)
    metadata = historical["metadata"]
    require(metadata["dataset"] == dataset and metadata["scope"] == "full", "Wrong reference panel")
    index = read_json(run / "artifact_index.json")
    hashes = {name: sha256(run / name) for name in
              ("scored.parquet", "metrics.json", "artifact_index.json", "predictions.parquet", "attempted_panel.json")}
    for name in ("scored.parquet", "metrics.json", "predictions.parquet", "attempted_panel.json"):
        require(hashes[name] == index["files"][name]["sha256"], f"Artifact SHA-256 mismatch: {name}")
        require((run / name).stat().st_size == index["files"][name]["bytes"], f"Artifact size mismatch: {name}")
    for name, key in (("scored.parquet", "scored_sha256"), ("metrics.json", "metrics_sha256"),
                      ("artifact_index.json", "artifact_index_sha256")):
        require(hashes[name] == metadata[key], f"Reference lineage mismatch: {name}")
    attempt = read_json(run / "attempted_panel.json")
    require(attempt["source"]["split"] == "test", "Expected a held-out saved test panel")
    require(attempt["code_commit"] == metadata["source_code_commit"], "Source code identity mismatch")
    gold, predictions = {}, defaultdict(dict)
    for row in pl.read_parquet(run / "scored.parquet").to_dicts():
        i, method = row["example_id"], row["method"]
        g, p = json.loads(row["gold"]), json.loads(row["prediction"])
        require(row["split"] == "test" and row["source_manifest_hash"] == attempt["source"]["seal_sha256"],
                "Scored split/source mismatch")
        require(g["example_id"] == p["example_id"] == i and p["method"] == method, "Scored identity mismatch")
        require(g["dataset"] == dataset and isinstance(g["cluster"], str) and bool(g["cluster"]), "Wrong dataset or cluster")
        require(g["outcome"] in {"correct", "incorrect", "ambiguous", "unknown"}, "Unsupported gold outcome")
        classes = {"article_case", "verb_form", "auxiliary"} if dataset == "merlin" else set(SKILLS)
        require(isinstance(g["labels"], list) and set(g["labels"]) <= classes, "Unsupported gold labels")
        require((g["outcome"] == "incorrect") == bool(g["labels"]), "Inconsistent gold labels/outcome")
        validate_prediction(p)
        require(i not in gold or gold[i] == g, "Inconsistent gold across methods")
        require(method not in predictions[i], "Duplicate scored prediction")
        gold[i], predictions[i][method] = g, p
    require(len(gold) == metadata["attempted"] and bool(gold), "Reference attempted denominator mismatch")
    require(len({g["cluster"] for g in gold.values()}) == metadata["clusters"], "Reference cluster denominator mismatch")
    require(all(set(p) in ({"dictionary", "spacy", "task_label_copy"},
                          {"dictionary", "spacy", "task_label_copy", "llm"}) for p in predictions.values()),
            "Unexpected or incomplete source methods")
    seen = set()
    for row in pl.read_parquet(run / "predictions.parquet").to_dicts():
        key = row["example_id"], row["method"]
        require(key not in seen, "Duplicate raw prediction")
        seen.add(key)
        require(key[0] in gold and key[1] in predictions[key[0]], "Unscored raw prediction")
        require(row["split"] == "test" and row["source_manifest_hash"] == attempt["source"]["seal_sha256"],
                "Raw prediction split/source mismatch")
        p = predictions[key[0]][key[1]]
        require(all((json.loads(row[k]) if k in {"labels", "features"} else row[k]) == v for k, v in p.items()),
                "Raw/scored prediction fields differ")
    require(seen == {(i, m) for i, sources in predictions.items() for m in sources}, "Missing raw predictions")
    attempted_ids = attempt["ids"]
    llm_ids = {i for i, sources in predictions.items() if "llm" in sources}
    require(len(attempted_ids) == len(set(attempted_ids)) and set(attempted_ids) == llm_ids,
            "Attempted LLM panel differs from saved predictions")
    slots = attempt["logical_slots"]
    require(len({(s["example_id"], s["component"], s["replicate"]) for s in slots}) == len(slots),
            "Duplicate attempted logical slots")
    require({s["example_id"] for s in slots} == llm_ids, "Logical slots differ from attempted panel")
    require({s["example_id"] for s in slots if s["replicate"] == 0} == llm_ids,
            "Missing initial attempted slots")
    frozen = {}
    for row in historical["routing"]:
        i, p = row["example_id"], row["prediction"]
        require(i not in frozen and p["example_id"] == i, "Duplicate or inconsistent saved directional row")
        validate_prediction(p)
        frozen[i] = p
    require(set(frozen) == set(gold), "Saved directional panel differs from source panel")
    require(all(signature(directional(predictions[i])) == signature(frozen[i]) for i in gold),
            "Saved directional rule reconstruction differs")
    for i in gold:
        predictions[i]["frozen_directional"] = frozen[i]
    return gold, predictions, {
        "reference_sha256": reference_sha256, "artifact_hashes": hashes,
        "source_code_commit": metadata["source_code_commit"],
        "source_manifest_sha256": attempt["source"]["seal_sha256"],
        "scored_prediction_rows_equal": len(seen), "attempted_llm_ids": len(llm_ids),
        "saved_directional_rows_equal": len(frozen),
    }


def panel_ids(dataset, gold, predictions):
    llm_ids = sorted(i for i in gold if "llm" in predictions[i])
    if dataset == "merlin":
        require(set(llm_ids) == set(gold), "MERLIN requires saved LLM coverage for every attempt")
        return {"merlin": sorted(gold)}
    focus_by_cluster = defaultdict(set)
    for g in gold.values():
        if g["variant"] == "corrupted":
            focus_by_cluster[g["cluster"]].update(g["labels"])

    def focus(g):
        if g["focus_skill"]:
            return g["focus_skill"]
        values = focus_by_cluster[g["cluster"]]
        require(len(values) <= 1, "Ambiguous paired-cluster focus")
        return next(iter(values), None)

    common = [i for i in llm_ids if gold[i]["variant"] in {"clean", "corrupted"}
              and focus(gold[i]) in SKILLS[:-1]]
    return {"common_six": common, "full_synthetic": sorted(gold), "common_with_passive": llm_ids}


def restricted_action_ceiling(ids, gold, predictions, clusters, weights):
    """Return the sharp bound for unrestricted per-item choice of three actions."""
    ix = {cluster: j for j, cluster in enumerate(clusters)}
    per_cluster = np.zeros((len(clusters), 6), dtype=np.int64)
    witness, support = Counter(), Counter()
    for i in ids:
        g, l = gold[i], predictions[i]["llm"]
        support[g["outcome"] + "_n"] += 1
        support[g["outcome"] + "_llm_exact"] += useful(g, l)
        scores = [useful(g, ACCEPT), useful(g, l), useful(g, ABSTAIN)]
        upper = max(scores)
        assert all(value <= upper for value in scores)
        witness[("confirm", "pass_through", "abstain")[scores.index(upper) if upper else 2]] += 1
        ordinary = choose("llm_hybrid", predictions[i])[0]
        negative = choose("llm_anchored_negative", predictions[i])[0]
        per_cluster[ix[g["cluster"]]] += [1, upper, useful(g, ordinary), useful(g, negative),
                                         useful(g, l), useful(g, ACCEPT)]
    total, boot = per_cluster.sum(axis=0), weights @ per_cluster
    result = {"n": int(total[0]), "oracle_complete_correct": int(total[1]),
              "llm_complete_correct": int(total[4]), "confirm_complete_correct": int(total[5]),
              "pointwise_action_checks": 3 * len(ids), "gold_support_and_llm_yield": dict(support),
              "sharp_witness_action_counts": dict(witness), "contrasts": {}}
    for name, column in (("llm_hybrid", 2), ("llm_anchored_negative", 3)):
        delta = (boot[:, column] - boot[:, 1]) / boot[:, 0]
        result["contrasts"][name] = {
            "difference_count": int(total[column] - total[1]),
            "difference": float((total[column] - total[1]) / total[0]), "ci95": bounds(delta),
            "all_item_scores_equal": all(
                useful(gold[i], choose(name, predictions[i])[0]) ==
                max(useful(gold[i], ACCEPT), useful(gold[i], predictions[i]["llm"]), useful(gold[i], ABSTAIN))
                for i in ids),
        }
    counts = {"columns": ["n", "oracle", "ordinary", "negative_only", "llm", "confirm"],
              "rows": [{"cluster": c, "values": per_cluster[j].tolist()} for j, c in enumerate(clusters)]}
    return result, counts


def analyze(panel, ids, gold, predictions, *, seed=830271, draws=5000):
    require(bool(ids) and len(ids) == len(set(ids)), "Panel must contain unique attempts")
    require(isinstance(draws, int) and draws > 0, "Draws must be positive")
    require(isinstance(seed, int) and seed >= 0, "Seed must be nonnegative")
    names = BASE + (LLM if panel != "full_synthetic" else ()) + ("frozen_directional",)
    classes = (("article_case", "verb_form", "auxiliary") if panel == "merlin" else
               SKILLS if panel in {"full_synthetic", "common_with_passive"} else SKILLS[:-1])
    clusters = sorted({gold[i]["cluster"] for i in ids})
    ix = {c: j for j, c in enumerate(clusters)}
    weights = np.random.Generator(np.random.PCG64(seed)).multinomial(
        len(clusters), np.full(len(clusters), 1 / len(clusters)), size=draws)
    distributions, methods, strata = {}, {}, {}
    for name in names:
        array = np.zeros((len(clusters), len(FIELDS)), dtype=np.int64)
        skill = np.zeros((len(clusters), len(classes), 3), dtype=np.int64)
        by_variant = defaultdict(Counter)
        for i in ids:
            g = gold[i]
            p, use = choose(name, predictions[i])
            counts = score(g, p, use)
            array[ix[g["cluster"]]] += [counts[k] for k in FIELDS]
            by_variant[g["variant"]].update(counts)
            y, yh = set(g["labels"]), projected_labels(g, p)
            for j, cl in enumerate(classes):
                skill[ix[g["cluster"]], j] += [cl in y and cl in yh, cl not in y and cl in yh, cl in y and cl not in yh]
        total, boot = array.sum(axis=0), weights @ array
        counts = dict(zip(FIELDS, total.tolist()))
        dist = {metric: boot[:, FIELDS.index(field)] / boot[:, FIELDS.index("n")]
                for metric, field in METRICS.items()}
        tp, fp, fn = skill.sum(axis=0).T
        den = 2 * tp + fp + fn
        macro = float(np.divide(2 * tp, den, out=np.zeros_like(tp, dtype=float), where=den != 0).mean())
        methods[name] = {"counts": counts, "macro_f1": macro, "ci95": {k: bounds(v) for k, v in dist.items()}}
        distributions[name], strata[name] = dist, {k: dict(v) for k, v in sorted(by_variant.items())}
    contrasts = []
    if panel != "full_synthetic":
        for b in ("llm", "conservative_hybrid"):
            for metric in ("yield", "error_rate"):
                a = "llm_anchored_negative"
                delta = distributions[a][metric] - distributions[b][metric]
                field = METRICS[metric]
                contrasts.append({"a": a, "b": b, "metric": metric,
                                  "estimate": (methods[a]["counts"][field] - methods[b]["counts"][field]) / len(ids),
                                  "ci95": bounds(delta),
                                  "ci98_75": bounds(delta, FAMILY_QUANTILES) if panel == "common_six" else None})
    result = {"n": len(ids), "clusters": len(clusters),
              "cluster_size_counts": dict(Counter(Counter(gold[i]["cluster"] for i in ids).values())),
              "gold_outcomes": dict(Counter(gold[i]["outcome"] for i in ids)),
              "methods": methods, "primary_contrasts": contrasts, "variant_counts": strata,
              "conservative_vs_frozen_route_differences": sum(
                  signature(choose("conservative_hybrid", predictions[i])[0]) !=
                  signature(choose("frozen_directional", predictions[i])[0]) for i in ids)}
    cluster_counts = None
    if panel in {"common_six", "merlin"}:
        result["restricted_action_ceiling"], cluster_counts = restricted_action_ceiling(
            ids, gold, predictions, clusters, weights)
        result["mechanism"] = {"ordinary_minus_correct_anchor": {
            "count": methods["llm_hybrid"]["counts"]["correct_feedback"] - methods["dictionary_correct_anchor"]["counts"]["correct_feedback"],
            "ci95": bounds(distributions["llm_hybrid"]["yield"] - distributions["dictionary_correct_anchor"]["yield"])}}
    if panel == "common_six":
        risk = next(c for c in contrasts if c["b"] == "conservative_hybrid" and c["metric"] == "error_rate")
        result["added_risk_check"] = {"maximum_added_error_rate": .005,
                                      "upper_ci98_75": risk["ci98_75"][1],
                                      "passes": risk["ci98_75"][1] <= .005}
    return result, cluster_counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for dataset in ("synthetic", "merlin"):
        parser.add_argument(f"--{dataset}-run", type=Path, required=True,
                            help="Directory containing indexed saved scored/prediction artifacts")
        parser.add_argument(f"--{dataset}-reference", type=Path, required=True,
                            help="Historical full-panel report with saved directional predictions and artifact hashes")
        parser.add_argument(f"--{dataset}-reference-sha256", required=True,
                            help="Independently authenticated SHA-256 of the historical report")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cluster-out", type=Path, help="Optional directory for paired ceiling cluster counts")
    parser.add_argument("--seed", type=int, default=830271)
    parser.add_argument("--draws", type=int, default=5000)
    args = parser.parse_args(argv)
    require(not args.out.exists(), "Output already exists")
    if args.cluster_out is not None:
        require(not args.cluster_out.exists(), "Cluster output already exists")
        args.cluster_out.mkdir(parents=True, exist_ok=False)
    output = {
        "classification": "exploratory_saved_output_analysis",
        "config": {"seed": args.seed, "draws": args.draws,
                   "generator": "NumPy PCG64 multinomial whole-source-cluster", "quantile": "linear",
                   "primary_family_quantiles": list(FAMILY_QUANTILES)},
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "polars": pl.__version__},
        "script_sha256": sha256(Path(__file__)), "authentication": {}, "panels": {},
        "limitations": [
            "Exposed saved outputs and archived gold; no new confirmation, independent linguistic adjudication or policy adoption.",
            "Synthetic dictionary diagnoses and gold share construction/resource ancestry.",
            "Cluster intervals condition on observed gold, sampling and saved predictions; zero errors do not establish population safety.",
            "Only four common-six contrasts receive family intervals; other intervals are descriptive.",
            "The ceiling excludes own negative diagnoses, label repair, task rules and new inference; its witness uses gold.",
            "Potential saved-output consultations measure neither actual inference savings nor a normalized exact-key comparator.",
        ],
    }
    for dataset in ("synthetic", "merlin"):
        gold, predictions, receipt = load_saved_run(
            getattr(args, dataset + "_run"), getattr(args, dataset + "_reference"),
            getattr(args, dataset + "_reference_sha256"), dataset)
        output["authentication"][dataset] = receipt
        for panel, ids in panel_ids(dataset, gold, predictions).items():
            result, cluster_counts = analyze(panel, ids, gold, predictions, seed=args.seed, draws=args.draws)
            output["panels"][panel] = result
            if args.cluster_out is not None and cluster_counts is not None:
                write_json(args.cluster_out / (panel + "-cluster-counts.json"), cluster_counts, exclusive=True)
    write_json(args.out, output, exclusive=True)
    print(json.dumps({"classification": output["classification"],
                      "panels": {name: {"n": panel["n"], "clusters": panel["clusters"]}
                                 for name, panel in output["panels"].items()}}))


if __name__ == "__main__":
    main()
