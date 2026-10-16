"""One-pass archival HLR reproduction and honest runtime/representation checks."""
from __future__ import annotations

from contextlib import redirect_stderr
import difflib
import gc
import io
import math
import random
import shutil
import struct
import threading
import time
from pathlib import Path
import hashlib

import numpy as np
import polars as pl
import psutil

from delearn.reference import compat
from delearn.reference.metrics import diagnostics, serialized_diagnostics
from delearn.reference.packed import DTYPE, encode, instance, packed_batches, prepare
from delearn.reference.porting import verify_port
from delearn.repro import ROOT, Run, digest, load_json, save_json, sha256, verify_run
from delearn.verify import verify_resources

RUNTIME_LABEL = "source-port reproduction, cross-runtime parity unverified"


class Measurement:
    def __enter__(self):
        self.process = psutil.Process()
        self.start = time.perf_counter()
        self.baseline = self.process.memory_info().rss
        self.peak = self.baseline
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self._sample, daemon=True)
        self.worker.start()
        return self

    def _sample(self):
        while not self.stop.wait(.02):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __exit__(self, *exc):
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.stop.set()
        self.worker.join()
        self.wall = time.perf_counter() - self.start
        return False

    def report(self):
        info = self.process.memory_info()
        return {"wall_seconds": self.wall, "baseline_rss_bytes": self.baseline, "peak_rss_bytes": self.peak, "process_lifetime_peak_rss_bytes": getattr(info, "peak_wset", self.peak), "sampling_interval_seconds": .02}


def permutation(n: int, seed: int, path: Path) -> np.ndarray:
    order = np.arange(n, dtype="<u8")
    random.Random(seed).shuffle(order)
    np.save(path, order, allow_pickle=False)
    return order


def runtime_status() -> dict:
    # An original runtime is optional; never mislabel the modern port as that run.
    available = [name for name in ("python2", "python2.7", "pypy2") if shutil.which(name)]
    if available:
        raise RuntimeError("An original-compatible runtime is available; cross-runtime validation must be implemented before claiming the fallback")
    return {"status": "not_run", "reason": "No Python 2-compatible interpreter found; no interpreter installation required.", "label": RUNTIME_LABEL}


def parity(run: Run, rows: int, seed: int) -> dict:
    if rows <= 0 or rows > 100000:
        raise ValueError("Parity slice must contain between 1 and 100000 rows")
    verify_port()
    resources = verify_resources()
    runtime = runtime_status()
    raw = str(ROOT / run.cfg["data"]["raw"])
    read_log = io.StringIO()
    available = psutil.virtual_memory().available
    with Measurement() as memory, redirect_stderr(read_log):
        train, test = compat.read_data(raw, "hlr", max_lines=100000)
    objects = train + test
    memory_report = memory.report()
    memory_report.update({"sample_rows": len(objects), "available_ram_before_bytes": available, "projected_full_object_rss_bytes": int(memory.baseline + max(0, memory.peak - memory.baseline) * run.cfg["data"]["expected"]["rows"] / len(objects)), "choice": "memory-mapped scalar reconstruction; no full object graph and no optimizer replacement"})
    save_json(run.path / "memory_projection.json", memory_report)
    (run.path / "reader.log").write_text(read_log.getvalue(), encoding="utf-8")
    # Independent packing reads the compressed sample again using the reference
    # boundary encoder, then compares all model-consumed fields and their order.
    import csv
    import gzip
    from itertools import islice
    vocabulary = {}
    packed_rows = []
    with gzip.open(raw, "rt", encoding="utf-8", newline="") as stream:
        for row in islice(csv.DictReader(stream), len(objects)):
            packed_rows.append(encode(row, vocabulary))
    features = list(vocabulary)
    values = np.array(packed_rows, dtype=DTYPE)
    for original, packed in zip(objects, values.tolist(), strict=True):
        rebuilt = instance(packed, features)
        if (original.p, original.t, original.h, original.fv) != (rebuilt.p, rebuilt.t, rebuilt.h, rebuilt.fv):
            raise ValueError("Packed row differs from minimal source port")
    # A common explicit permutation is the authority, not cross-runtime seed names.
    n_train = int(.9 * len(objects))
    order = permutation(n_train, seed, run.path / "packed_permutation.npy")
    small_order = permutation(int(.9 * rows), seed, run.path / "slice_permutation.npy")
    direct, packed_model = compat.SpacedRepetitionModel(), compat.SpacedRepetitionModel()
    records = []
    max_error = 0.
    for step, row_index in enumerate(order.tolist()):
        a = objects[row_index]
        b = instance(values[row_index].tolist(), features)
        before_a, before_b = direct.predict(a), packed_model.predict(b)
        direct.train_update(a)
        packed_model.train_update(b)
        after_a, after_b = direct.predict(a), packed_model.predict(b)
        errors = [abs(x - y) for x, y in zip(before_a + after_a, before_b + after_b, strict=True)]
        changed_a = [direct.weights[k] for k, _ in a.fv]
        changed_b = [packed_model.weights[k] for k, _ in b.fv]
        errors.extend(abs(x - y) for x, y in zip(changed_a, changed_b, strict=True))
        if any(direct.fcounts[k] != packed_model.fcounts[k] for k, _ in a.fv):
            raise ValueError("Packed feature learning-rate counters differ")
        error = max(errors)
        max_error = max(max_error, error)
        if error > 1e-10:
            raise ValueError("Packed per-update parity tolerance missed")
        records.append({"update": step, "source_row_id": row_index, "reference_p_before": before_a[0], "packed_p_before": before_b[0], "reference_h_before": before_a[1], "packed_h_before": before_b[1], "reference_p_after": after_a[0], "packed_p_after": after_b[0], "reference_changed_weights": changed_a, "packed_changed_weights": changed_b, "max_absolute_error": error})
    pl.DataFrame(records).write_parquet(run.path / "update_trace.parquet")
    small_a, small_b = compat.SpacedRepetitionModel(), compat.SpacedRepetitionModel()
    for i in small_order.tolist():
        small_a.train_update(objects[i])
        small_b.train_update(instance(values[i].tolist(), features))
    serialized = []
    for i in range(int(.9 * rows), rows):
        a, b = small_a.predict(objects[i]), small_b.predict(instance(values[i].tolist(), features))
        if a != b or "%.4f\t%.4f" % a != "%.4f\t%.4f" % b:
            raise ValueError("Small-slice or four-decimal parity differs")
        serialized.append({"source_row_id": i, "port_p": a[0], "packed_p": b[0], "port_h": a[1], "packed_h": b[1]})
    pl.DataFrame(serialized).write_parquet(run.path / "slice_predictions.parquet")
    upstream = (ROOT / "vendor/hlr_reference/experiment.py").read_text(encoding="utf-8").splitlines(keepends=True)
    port = Path(compat.__file__).read_text(encoding="utf-8").splitlines(keepends=True)
    (run.path / "port.diff").write_text("".join(difflib.unified_diff(upstream, port, fromfile="upstream/experiment.py", tofile="compat.py")), encoding="utf-8")
    result = {"runtime": runtime, "source": resources, "port_sha256": sha256(Path(compat.__file__)), "requested_slice_rows": rows, "slice_train_rows": len(small_order), "slice_test_rows": len(serialized), "packed_rows_checked": len(objects), "packed_updates_checked": len(order), "packed_per_update_max_absolute_error": max_error, "tolerance": 1e-10, "four_decimal_slice_outputs": "identical", "permutation_algorithm": "CPython random.Random(seed).shuffle over uint64 arange; actual arrays saved", "seed": seed, "memory": memory_report, "original_cross_runtime_parity": "not_run", "packed_representation_parity": "passed"}
    save_json(run.path / "parity.json", result)
    run.log(f"Reference compatibility checks: {result}")
    return result


def train_one(run: Run, directory: Path, manifest: dict, seed: int) -> dict:
    out = run.path / f"seed-{seed}"
    out.mkdir()
    data = np.load(directory / "rows.npy", mmap_mode="r", allow_pickle=False)
    features = load_json(directory / "features.json")
    n_train = manifest["train_rows"]
    with Measurement() as measurement:
        order = permutation(n_train, seed, out / "training_permutation.npy")
        model = compat.SpacedRepetitionModel()
        updates = 0
        for start, batch in packed_batches(data, order):
            for row in batch:
                model.train_update(instance(row, features))
            updates += len(batch)
            if updates // 1_000_000 > start // 1_000_000:
                run.log(f"seed {seed}: {updates}/{n_train} scalar training updates")
        if updates != n_train or any(model.fcounts[k] != n_train for k in ("right", "wrong", "bias")):
            raise ValueError("Reference did not complete one shuffled training pass")
        fitted = dict(model.weights)
        save_json(out / "fitted_weights.json", fitted)
        save_json(out / "feature_counts.json", dict(model.fcounts))
        del order
        gc.collect()
        test = data[n_train:]
        pp, hh = np.empty(len(test), dtype="float64"), np.empty(len(test), dtype="float64")
        for start, batch in packed_batches(test):
            for offset, row in enumerate(batch):
                pp[start + offset], hh[start + offset] = model.predict(instance(row, features))
        # Calling predict can insert zero-valued unseen keys in the original dict;
        # all fitted coefficients must nevertheless remain exactly unchanged.
        if any(model.weights[k] != v for k, v in fitted.items()):
            raise ValueError("Reference coefficients changed during test scoring")
        y, h = np.array(test["p"]), np.array(test["h"])
        labels, predicted, target_h, predicted_h = y.tolist(), pp.tolist(), h.tolist(), hh.tolist()
        source_metrics = {"mae": compat.mae(labels, predicted), "mae_h": compat.mae(target_h, predicted_h), "reference_cor_raw_p": compat.spearmanr(labels, predicted), "reference_cor_raw_h": compat.spearmanr(target_h, predicted_h)}
        independent = diagnostics(y, pp, h, hh)
        for key in ("mae", "reference_cor_raw_p", "reference_cor_raw_h"):
            if abs(source_metrics[key] - independent[key]) > 1e-10:
                raise ValueError("Independent reference metric recomputation differs")
        metadata = pl.read_parquet(directory / "test_metadata/*.parquet").sort("trace_id")
        if metadata.height != len(test) or metadata["trace_id"].to_list() != list(range(n_train, len(data))):
            raise ValueError("Reference test output selector/order differs from full positional tail")
        feature_hash = [hashlib.sha256(struct.pack("<ddI", r["right"], r["wrong"], int(r["lexeme"]))).hexdigest() for r in test]
        predictions = metadata.with_columns(
            pl.lit(run.run_id).alias("run_id"), pl.lit("reference_test").alias("split"), pl.lit("reference_hlr").alias("model_id"),
            pl.lit(sha256(ROOT / "fixtures/manifests/duolingo.json")).alias("source_manifest_sha256"),
            pl.Series("y", y), pl.Series("p", pp), pl.Series("target_half_life", h), pl.Series("half_life", hh),
            pl.Series("delta_days", np.array(test["t"])), pl.Series("feature_hash", feature_hash),
            pl.Series("oov", [features[int(i)] not in fitted for i in test["lexeme"]]),
            pl.lit(1 / len(test)).alias("weight"), pl.lit(None, dtype=pl.String).alias("lemma_id"), pl.lit(None, dtype=pl.Float64).alias("history_age_days"),
            pl.col("lexeme_string").str.starts_with("<*sf>/").alias("missing_surface"),
        )
        predictions.write_parquet(out / "predictions.parquet")
        # The original serialization is retained separately from full-precision data.
        with (out / "reference.preds").open("w", encoding="utf-8", newline="\n") as stream:
            stream.write("p\tpp\th\thh\tlang\tuser_id\ttimestamp\n")
            for i, meta in enumerate(metadata.iter_rows(named=True)):
                stream.write("%.4f\t%.4f\t%.4f\t%.4f\t%s->%s\t%s\t%d\n" % (y[i], pp[i], h[i], hh[i], meta["ui_language"], meta["learning_language"], meta["user_id"], meta["timestamp"]))
        model.dump_weights(str(out / "reference.weights"))
        save_json(out / "weights.json", dict(model.weights))
        legacy = pl.read_csv(out / "reference.preds", separator="\t")
        serialized = serialized_diagnostics(*[legacy[c].to_numpy() for c in ("p", "pp", "h", "hh")])
        paper = {"mae": .128, "auc": .538, "spearman_h": .201, "source": "https://aclanthology.org/P16-1174/", "table": "2, HLR with lexemes"}
        total_slp = compat.legacy_sum((a - b) ** 2 for a, b in zip(labels, predicted, strict=True))
        total_slh = compat.legacy_sum((a - b) ** 2 for a, b in zip(target_h, predicted_h, strict=True))
        total_l2 = compat.legacy_sum(v ** 2 for v in model.weights.values())
        source_loss = {"total_slp": total_slp, "total_slh": total_slh, "total_l2": total_l2, "total_loss": total_slp + .01 * total_slh + .1 * total_l2}
        metric = {**independent, **source_metrics, **serialized, "independent_metrics": independent, "source_loss": source_loss, "published": paper, "mae_difference_from_published": source_metrics["mae"] - .128, "mae_investigation_range": [.12, .14], "mae_in_investigation_range": .12 <= source_metrics["mae"] <= .14, "published_values_are_not_bitwise_targets": True, "train_rows": n_train, "test_rows": len(test), "training_updates": updates, "training_passes": 1, "seed": seed, "fitted_weights_sha256": sha256(out / "fitted_weights.json"), "training_permutation_sha256": sha256(out / "training_permutation.npy")}
    metric["resources"] = measurement.report()
    save_json(out / "metrics.json", metric)
    run.log(f"seed {seed}: {metric}")
    return metric


def full_reference(run: Run, seeds: list[int], parity_run: str) -> None:
    if seeds != [1729, 2718, 31415]:
        raise ValueError("Full reference requires all registered seeds in their registered order")
    verify_port()
    resources = verify_resources()
    runtime = runtime_status()
    if not parity_run or not all(c.isalnum() or c in "_.-" for c in parity_run) or parity_run.startswith("."):
        raise ValueError("Invalid parity run selector")
    prior = ROOT / "runs" / parity_run
    parity_manifest = verify_run(prior)
    checked = load_json(prior / "parity.json")
    if parity_manifest.experiment != "e1-reference-parity" or checked["packed_rows_checked"] < 100000 or checked["packed_per_update_max_absolute_error"] > 1e-10 or checked["port_sha256"] != sha256(Path(compat.__file__)):
        raise ValueError("Required representation and source-port checks are absent")
    findings = load_json(ROOT / "experiments/e1/findings.json")
    if findings["model_claims_status"] != "unblocked":
        raise ValueError("Source audit decision does not permit proceeding")
    with Measurement() as total_measurement:
        directory, packed = prepare(run)
        save_json(run.path / "packed_manifest.json", packed)
        save_json(run.path / "feature_vocabulary.json", load_json(directory / "features.json"))
        results = {str(seed): train_one(run, directory, packed, seed) for seed in seeds}
    summary = {"full": True, "runtime": runtime, "source": resources, "port_sha256": sha256(Path(compat.__file__)), "parity_run": parity_run, "parity_report_sha256": sha256(prior / "parity.json"), "raw_rows": packed["rows"], "train_rows": packed["train_rows"], "test_rows": packed["test_rows"], "excluded_rows": 0, "feature_order": packed["feature_order"], "defaults": {"method": "hlr", "omit_bias": False, "omit_lexemes": False, "omit_h_term": False, "lrate": .001, "hlwt": .01, "l2wt": .1, "sigma": 1.}, "results": results, "resources": total_measurement.report(), "german_model_fitting": "not_run", "reference_input": "Unchanged complete source, original order; positional split; one saved shuffle per seed."}
    save_json(run.path / "metrics.json", summary)
    if not all(m["mae_in_investigation_range"] for m in results.values()):
        raise ValueError("Reference MAE outside the registered investigation range; investigate, never tune")
