"""Post-hoc descriptive false-positive counts from verified saved evaluation rows."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from delearn.repro import sha256

from .io import verify_artifacts


_GOLD_OUTCOMES = {"correct", "incorrect", "ambiguous", "unknown"}
_PREDICTION_OUTCOMES = _GOLD_OUTCOMES | {"invalid_output"}
_SIX_SKILLS = {
    "noun_gender",
    "prep_case",
    "perfekt_aux",
    "partizip_ii",
    "praeteritum_strong",
    "praesens_form",
}
_MERLIN_LABEL_MAP = {
    "noun_gender": "article_case",
    "prep_case": "article_case",
    "partizip_ii": "verb_form",
    "praeteritum_strong": "verb_form",
    "praesens_form": "verb_form",
    "perfekt_aux": "auxiliary",
    "passive_aux": "auxiliary",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _labels(value, name: str) -> tuple[str, ...]:
    _require(isinstance(value, list) and all(isinstance(label, str) for label in value),
             f"{name} must be a list of strings")
    return tuple(sorted(set(value)))


def _json_object(value, name: str) -> dict:
    _require(isinstance(value, str), f"Saved {name} must be a JSON string")
    try:
        result = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Saved {name} is not valid JSON") from exc
    _require(isinstance(result, dict), f"Saved {name} must decode to an object")
    return result


def _saved_row(row: dict) -> dict:
    example_id, method = row.get("example_id"), row.get("method")
    _require(isinstance(example_id, str) and example_id, "Saved row has no example ID")
    _require(isinstance(method, str) and method, "Saved row has no method")

    raw_gold = _json_object(row.get("gold"), "gold")
    raw_prediction = _json_object(row.get("prediction"), "prediction")
    _require(raw_gold.get("example_id") == example_id, "Gold ID differs from saved row")
    _require(raw_prediction.get("example_id") == example_id, "Prediction ID differs from saved row")
    _require(raw_prediction.get("method") == method, "Prediction method differs from saved row")

    cluster = raw_gold.get("cluster")
    dataset = raw_gold.get("dataset")
    gold_outcome = raw_gold.get("outcome")
    focus_skill = raw_gold.get("focus_skill")
    prediction_outcome = raw_prediction.get("outcome")
    parse_status = raw_prediction.get("parse_status")
    _require(isinstance(cluster, str) and cluster, "Gold cluster must be a nonempty string")
    _require(dataset in {"synthetic", "merlin"}, "Unsupported saved gold dataset")
    _require(gold_outcome in _GOLD_OUTCOMES, "Unsupported saved gold outcome")
    _require(focus_skill is None or isinstance(focus_skill, str), "Gold focus skill must be a string or null")
    _require(prediction_outcome in _PREDICTION_OUTCOMES, "Unsupported saved prediction outcome")
    _require(isinstance(parse_status, str) and parse_status, "Prediction parse status must be a nonempty string")

    gold = {
        "example_id": example_id,
        "cluster": cluster,
        "dataset": dataset,
        "outcome": gold_outcome,
        "labels": _labels(raw_gold.get("labels"), "gold labels"),
        "focus_skill": focus_skill,
    }
    prediction = {
        "method": method,
        "outcome": prediction_outcome,
        "labels": _labels(raw_prediction.get("labels"), "prediction labels"),
        "parse_status": parse_status,
    }
    return {"example_id": example_id, "method": method, "gold": gold, "prediction": prediction}


def _gold_signature(gold: dict) -> tuple:
    return tuple(gold[name] for name in ("example_id", "cluster", "dataset", "outcome", "labels", "focus_skill"))


def _mapped_labels(labels: tuple[str, ...], dataset: str) -> set[str]:
    if dataset != "merlin":
        return set(labels)
    return {_MERLIN_LABEL_MAP.get(label, label) for label in labels}


def _bootstrap_interval(rows: list[dict], weights: np.ndarray, clusters: list[str], draws: int) -> dict:
    by_cluster = defaultdict(lambda: [0, 0])  # false positives, clean gold negatives
    for row in rows:
        counts = by_cluster[row["gold"]["cluster"]]
        if row["gold"]["outcome"] == "correct":
            counts[1] += 1
            if row["prediction"]["outcome"] == "incorrect":
                counts[0] += 1

    fp_counts = np.asarray([by_cluster[cluster][0] for cluster in clusters], dtype=np.int64)
    negative_counts = np.asarray([by_cluster[cluster][1] for cluster in clusters], dtype=np.int64)
    numerators = weights @ fp_counts
    denominators = weights @ negative_counts
    undefined = denominators == 0
    undefined_count = int(np.count_nonzero(undefined))
    if undefined_count:
        low = high = None
        reason = (
            "All resamples lacked clean gold negatives; no interval is estimable."
            if undefined_count == draws
            else "Some resamples lacked clean gold negatives; the interval is suppressed, not conditioned on defined resamples."
        )
    else:
        ratios = numerators / denominators
        low, high = (float(value) for value in np.quantile(ratios, [0.025, 0.975]))
        reason = None
    return {
        "low": low,
        "high": high,
        "undefined_draw_count": undefined_count,
        "undefined_draw_fraction": undefined_count / draws,
        "undefined_draw_reason": reason,
    }


def summarize(path: Path, scope: str = "full", draws: int = 5000, seed: int = 424242) -> dict:
    """Summarize false positives using only verified saved ``scored.parquet`` rows.

    ``full`` uses each method's actual saved IDs. The two common scopes start from
    saved LLM IDs and reject any comparison method missing a requested ID.
    """
    _require(scope in {"full", "llm_common", "six_skill_llm_common"}, "Unsupported saved-row scope")
    _require(isinstance(draws, int) and not isinstance(draws, bool) and draws > 0,
             "Bootstrap draws must be a positive integer")
    _require(isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0,
             "Bootstrap seed must be a nonnegative integer")

    path = Path(path)
    manifest = verify_artifacts(path)
    _require(isinstance(manifest, dict) and manifest.get("status") == "completed",
             "Saved evaluation artifacts are not complete")
    scored_path = path / "scored.parquet"
    _require(scored_path.is_file(), "Verified artifacts have no scored.parquet")
    required_columns = ["example_id", "method", "gold", "prediction"]
    frame = pl.read_parquet(scored_path, columns=required_columns)
    _require(frame.height > 0, "Saved scored rows are empty")

    records: dict[tuple[str, str], dict] = {}
    gold_by_id: dict[str, tuple] = {}
    by_method: dict[str, dict[str, dict]] = defaultdict(dict)
    for raw_row in frame.iter_rows(named=True):
        row = _saved_row(raw_row)
        key = (row["method"], row["example_id"])
        gold_signature = _gold_signature(row["gold"])
        previous_gold = gold_by_id.setdefault(row["example_id"], gold_signature)
        _require(previous_gold == gold_signature, "Gold differs across methods for the same example")

        _require(key not in records, "Duplicate method/example rows")
        records[key] = row
        by_method[row["method"]][row["example_id"]] = row

    datasets = {row["gold"]["dataset"] for row in records.values()}
    _require(len(datasets) == 1, "Saved scored rows mix synthetic and MERLIN gold datasets")
    methods = sorted(by_method)
    if scope == "full":
        selected_ids = {method: set(by_method[method]) for method in methods}
    else:
        llm_ids = set(by_method.get("llm", {}))
        _require(bool(llm_ids), "Common scope requires saved LLM rows")
        if scope == "six_skill_llm_common":
            llm_ids = {
                example_id for example_id in llm_ids
                if gold_by_id[example_id][2] == "merlin"
                or (gold_by_id[example_id][2] == "synthetic" and gold_by_id[example_id][5] in _SIX_SKILLS)
            }
            _require(bool(llm_ids), "Six-skill common scope selects no saved examples")
        selected_ids = {method: llm_ids for method in methods}
        for method in methods:
            missing = llm_ids - set(by_method[method])
            _require(not missing, f"Method {method!r} is missing {len(missing)} requested common rows")

    rows_by_method = {
        method: [by_method[method][example_id] for example_id in sorted(selected_ids[method])]
        for method in methods
    }
    shared_clusters = None
    shared_weights = None
    if scope != "full":
        shared_clusters = sorted({row["gold"]["cluster"] for rows in rows_by_method.values() for row in rows})
        shared_weights = np.random.default_rng(seed).multinomial(
            len(shared_clusters), np.full(len(shared_clusters), 1.0 / len(shared_clusters)), size=draws
        )

    weight_cache: dict[tuple[str, ...], np.ndarray] = {}
    method_results = {}
    for method in methods:
        rows = rows_by_method[method]
        clusters = sorted({row["gold"]["cluster"] for row in rows})
        if scope == "full":
            cluster_key = tuple(clusters)
            if cluster_key not in weight_cache:
                weight_cache[cluster_key] = np.random.default_rng(seed).multinomial(
                    len(clusters), np.full(len(clusters), 1.0 / len(clusters)), size=draws
                )
            weights = weight_cache[cluster_key]
        else:
            _require(clusters == shared_clusters, "Common methods do not share the same original clusters")
            weights = shared_weights

        negatives = 0
        false_positives = 0
        technical_invalid = 0
        label_false_positives = Counter()
        for row in rows:
            gold, prediction = row["gold"], row["prediction"]
            if gold["outcome"] == "correct":
                negatives += 1
                if prediction["outcome"] == "incorrect":
                    false_positives += 1
            if prediction["outcome"] == "invalid_output" or prediction["parse_status"] != "valid":
                technical_invalid += 1
            gold_labels = _mapped_labels(gold["labels"], gold["dataset"])
            predicted_labels = _mapped_labels(prediction["labels"], gold["dataset"])
            label_false_positives.update(predicted_labels - gold_labels)

        method_results[method] = {
            "attempted": len(rows),
            "negative_count": negatives,
            "false_positive_numerator": false_positives,
            "false_positive_rate": false_positives / negatives if negatives else None,
            "technical_invalid_output_count": technical_invalid,
            "label_false_positive_count": sum(label_false_positives.values()),
            "label_false_positives_by_class": dict(sorted(label_false_positives.items())),
            "original_cluster_count": len(clusters),
            "bootstrap_95": _bootstrap_interval(rows, weights, clusters, draws),
        }

    return {
        "metadata": {
            "classification": "posthoc_descriptive_not_registered_family",
            "scope": scope,
            "source": {
                "producing_commit": manifest.get("code_commit"),
                "split": manifest.get("split"),
                "artifact_index_sha256": sha256(path / "artifact_index.json"),
                "scored_parquet_sha256": sha256(scored_path),
            },
            "analysis_source_sha256": sha256(Path(__file__)),
            "bootstrap": "original-cluster multinomial resampling; percentile ratio interval",
            "draws": draws,
            "seed": seed,
            "undefined_interval_policy": "Suppress both bounds if any draw has no clean gold negatives; never condition on defined draws.",
            "zero_count_interpretation": "Observed zero false positives are descriptive and do not certify absence of risk.",
        },
        "methods": method_results,
    }
