"""Original-order, memory-mapped reference inputs; no cleaning or grouping."""
from __future__ import annotations

import csv
import gzip
import math
from pathlib import Path

import numpy as np
import polars as pl

from delearn.data.duolingo import COLUMNS
from delearn.reference import compat
from delearn.repro import ROOT, Run, digest, load_json, save_json, sha256

DTYPE = np.dtype([("p", "<f8"), ("t", "<f8"), ("h", "<f8"), ("right", "<f8"), ("wrong", "<f8"), ("lexeme", "<u4")])


def encode(row: dict, vocabulary: dict[str, int]) -> tuple:
    p = compat.pclip(float(row["p_recall"]))
    t = float(row["delta"]) / (60 * 60 * 24)
    h = compat.hclip(-t / math.log(p, 2))
    right = int(row["history_correct"])
    wrong = int(row["history_seen"]) - right
    key = f"{row['learning_language']}:{row['lexeme_string']}"
    if key not in vocabulary:
        vocabulary[key] = len(vocabulary)
    return p, t, h, math.sqrt(1 + right), math.sqrt(1 + wrong), vocabulary[key]


def instance(row: tuple, features: list[str]):
    p, t, h, right, wrong, lexeme = row
    # Unused Instance fields are deliberately absent. The reference predictor and
    # update read exactly p, t, h and fv; metadata is saved separately, unchanged.
    return compat.Instance(p, t, [("right", right), ("wrong", wrong), ("bias", 1.), (features[lexeme], 1.)], h, None, None, None, None, None, None, None)


def packed_batches(data: np.ndarray, permutation: np.ndarray | None = None, batch_size: int = 65536):
    n = len(data) if permutation is None else len(permutation)
    for start in range(0, n, batch_size):
        values = data[start:start + batch_size] if permutation is None else data[permutation[start:start + batch_size]]
        # Convert to Python floats: never change scalar arithmetic to NumPy scalar
        # arithmetic, vectorized updates, parallel reductions or a new optimizer.
        yield start, values.tolist()


def verify_packed(directory: Path) -> dict:
    manifest = load_json(directory / "manifest.json")
    for name, expected in manifest["files"].items():
        if sha256(directory / name) != expected:
            raise ValueError("Packed reference input changed")
    return manifest


def prepare(run: Run) -> tuple[Path, dict]:
    recipe = load_json(ROOT / "fixtures/manifests/duolingo.json")
    key = digest({"data": recipe["sha256"], "packing": sha256(Path(__file__)), "port": sha256(Path(compat.__file__))})[:20]
    directory = ROOT / "data/interim" / ("reference-" + key)
    if (directory / "manifest.json").exists():
        manifest = verify_packed(directory)
        if manifest["dataset_sha256"] != recipe["sha256"]:
            raise ValueError("Packed source data differs")
        return directory, manifest
    directory.mkdir(parents=True, exist_ok=False)
    total = run.cfg["data"]["expected"]["rows"]
    split = int(0.9 * total)
    data = np.lib.format.open_memmap(directory / "rows.npy", mode="w+", dtype=DTYPE, shape=(total,))
    vocabulary = {}
    metadata = []
    part = 0
    meta_dir = directory / "test_metadata"
    meta_dir.mkdir()
    with gzip.open(ROOT / recipe["path"], "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames) != COLUMNS:
            raise ValueError("Reference input schema differs")
        count = 0
        for index, row in enumerate(reader):
            if index >= total:
                raise ValueError("Reference input has extra rows")
            data[index] = encode(row, vocabulary)
            count += 1
            if index >= split:
                metadata.append({"trace_id": index, "user_id": row["user_id"], "timestamp": int(row["timestamp"]), "lexeme_id": row["lexeme_id"], "lexeme_string": row["lexeme_string"], "learning_language": row["learning_language"], "ui_language": row["ui_language"], "y_raw": float(row["p_recall"]), "history_seen": int(row["history_seen"]), "history_correct": int(row["history_correct"]), "session_seen": int(row["session_seen"]), "session_correct": int(row["session_correct"])})
                if len(metadata) == 65536:
                    pl.DataFrame(metadata).write_parquet(meta_dir / f"part-{part:03d}.parquet")
                    metadata.clear()
                    part += 1
            if count % 1_000_000 == 0:
                run.log(f"Packed {count} original rows; no exclusions")
    if count != total:
        raise ValueError("Reference input is incomplete")
    if metadata:
        pl.DataFrame(metadata).write_parquet(meta_dir / f"part-{part:03d}.parquet")
    data.flush()
    del data
    save_json(directory / "features.json", list(vocabulary))
    manifest = {"version": "reference-packed-v1", "dataset_sha256": recipe["sha256"], "rows": total, "train_rows": split, "test_rows": total - split, "features": len(vocabulary) + 3, "dtype": DTYPE.descr, "feature_order": ["right", "wrong", "bias", "language:lexeme_string"], "source_order": "unchanged", "excluded_rows": 0, "files": {p.relative_to(directory).as_posix(): sha256(p) for p in sorted(directory.rglob("*")) if p.is_file()}}
    save_json(directory / "manifest.json", manifest)
    return directory, manifest
