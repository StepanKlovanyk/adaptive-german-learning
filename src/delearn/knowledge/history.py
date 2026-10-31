"""Deterministic personal history features: predict a timestamp batch, then update."""
from __future__ import annotations

from array import array
from dataclasses import dataclass
from itertools import groupby
import json
import math

import numpy as np
import polars as pl
from scipy import sparse

from delearn.data.duolingo import numeric_reasons, parse_lexeme


@dataclass(frozen=True)
class LinguisticIdentity:
    lemma_id: str | None
    lexeme_key: str | None
    tags: tuple[str, ...]
    missing_surface: bool
    unknown_lemma: bool
    missing_pos: bool


def identity(language: str, raw: str | None, tag_map: dict[str, str]) -> LinguisticIdentity:
    p = parse_lexeme(raw, tag_map)
    if p.status != "parsed" or p.lemma is None:
        return LinguisticIdentity(None, None, (), bool(raw is not None and raw.startswith(("<*sf>/", "/"))), True, False)
    # A missing POS blocks a lemma identity, not the independently known raw
    # lexeme or documented tag values. Never infer POS from a surface or subtype.
    lemma_id = None if p.pos is None else json.dumps([language, p.pos, p.lemma], ensure_ascii=False, separators=(",", ":"))
    lexeme = None if p.surface is None else language + ":" + raw
    return LinguisticIdentity(lemma_id, lexeme, tuple(sorted(set(p.known_morph_tags))), p.surface is None, p.pos is None, p.pos is None)


def fit_vocabulary(training: pl.DataFrame, tag_map: dict[str, str]) -> dict:
    if training.height == 0:
        raise ValueError("Training vocabulary cannot be empty")
    lexemes, lemmas, tags = set(), set(), set()
    for row in training.select("learning_language", "lexeme_string").unique().iter_rows(named=True):
        p = identity(row["learning_language"], row["lexeme_string"], tag_map)
        if p.lexeme_key is not None:
            lexemes.add(p.lexeme_key)
        if p.lemma_id is not None:
            lemmas.add(p.lemma_id)
        tags.update(p.tags)
    names = ["bias", "unit_success", "unit_failure", "lemma_success", "lemma_failure"]
    names += ["morph_history_" + sign + "|" + tag for tag in sorted(tags) for sign in ("success", "failure")]
    names += ["lexeme|" + lexeme for lexeme in sorted(lexemes)]
    names += ["lemma_indicator|" + lemma for lemma in sorted(lemmas)]
    names += ["morph_indicator|" + tag for tag in sorted(tags)]
    return {"version": "personal-history-v1", "names": names, "lexemes": sorted(lexemes), "lemmas": sorted(lemmas), "tags": sorted(tags), "vocabulary_fit": "training users only", "no_surface": "no lexeme or morphology coordinates; known lemma retained", "unsupported_grammar": "base coordinates only", "missing_pos": "retain raw lexeme and documented morphology; no lemma coordinates"}


def family_indices(vocabulary: dict, model: str) -> np.ndarray:
    model = model.removesuffix("_squared")
    if model not in {"hlr_counts", "hlr_lex", "hlr_lemma_history", "hlr_morph_history", "hlr_history", "hlr_global_indicators"}:
        raise ValueError("Unregistered feature family")
    prefixes = []
    if model != "hlr_counts":
        prefixes.append("lexeme|")
    if model in {"hlr_lemma_history", "hlr_history"}:
        prefixes += ["lemma_success", "lemma_failure"]
    if model in {"hlr_morph_history", "hlr_history"}:
        prefixes.append("morph_history_")
    if model == "hlr_global_indicators":
        prefixes += ["lemma_indicator|", "morph_indicator|"]
    return np.array([i for i, name in enumerate(vocabulary["names"]) if i < 3 or any(name.startswith(p) for p in prefixes)], dtype=np.int32)


def sign_bounds(names: list[str]) -> np.ndarray:
    """Coefficient bounds that make success history never shorten and failure history never lengthen the half-life."""
    bounds = np.tile([-20., 20.], (len(names), 1))
    for i, name in enumerate(names):
        head = name.split("|")[0]
        if head in {"unit_success", "lemma_success", "morph_history_success"}:
            bounds[i, 0] = 0.
        elif head in {"unit_failure", "lemma_failure", "morph_history_failure"}:
            bounds[i, 1] = 0.
        elif head.startswith(("unit_", "lemma_", "morph_history")) and head != "lemma_indicator":
            raise ValueError("Unknown history feature has no sign rule: " + name)
    return bounds


def check_signs(names: list[str], coefficients: np.ndarray) -> None:
    bounds = sign_bounds(names)
    if np.any(coefficients < bounds[:, 0]) or np.any(coefficients > bounds[:, 1]):
        raise ValueError("Monotone coefficients violate their sign bounds")


def build_history(frame: pl.DataFrame, vocabulary: dict, tag_map: dict[str, str]) -> tuple[sparse.csr_matrix, pl.DataFrame]:
    if frame["source_row_id"].n_unique() != frame.height or frame["user_id"].null_count():
        raise ValueError("Source rows must be unique with known users")
    ordered = frame.sort("user_id", "timestamp", "source_row_id")
    columns = {name: i for i, name in enumerate(vocabulary["names"])}
    if len(columns) != len(vocabulary["names"]) or vocabulary["names"][:3] != ["bias", "unit_success", "unit_failure"]:
        raise ValueError("Invalid fixed feature schema")
    values, indices, offsets = array("d"), array("i"), array("q", [0])
    prior_success, prior_failure, ages = array("q"), array("q"), array("d")
    lemma_ids, missing_surface, unknown_lemma, missing_pos, oov = [], [], [], [], []
    cache = {}
    for _, user_rows in groupby(ordered.iter_rows(named=True), key=lambda r: r["user_id"]):
        lemma_counts, morph_counts = {}, {}
        first_timestamp = None
        for timestamp, time_rows in groupby(user_rows, key=lambda r: r["timestamp"]):
            group = list(time_rows)
            if first_timestamp is None:
                first_timestamp = timestamp
            identities = []
            for row in group:
                if not row["user_id"] or row["learning_language"] != "de" or numeric_reasons(row):
                    raise ValueError("Invalid German history input boundary")
                key = (row["learning_language"], row["lexeme_string"])
                if key not in cache:
                    cache[key] = identity(*key, tag_map)
                p = cache[key]
                identities.append(p)
                features = {0: 1., 1: math.sqrt(1 + row["history_correct"]), 2: math.sqrt(1 + row["history_seen"] - row["history_correct"])}
                ls, lf = lemma_counts.get(p.lemma_id, (0, 0)) if p.lemma_id is not None else (0, 0)
                if p.lemma_id is not None:
                    features[columns["lemma_success"]] = math.sqrt(1 + ls)
                    features[columns["lemma_failure"]] = math.sqrt(1 + lf)
                    indicator = "lemma_indicator|" + p.lemma_id
                    if indicator in columns:
                        features[columns[indicator]] = 1.
                if p.lexeme_key is not None and "lexeme|" + p.lexeme_key in columns:
                    features[columns["lexeme|" + p.lexeme_key]] = 1.
                for tag in p.tags:
                    success_key, failure_key = "morph_history_success|" + tag, "morph_history_failure|" + tag
                    if success_key in columns:
                        ms, mf = morph_counts.get(tag, (0, 0))
                        features[columns[success_key]] = math.sqrt(1 + ms)
                        features[columns[failure_key]] = math.sqrt(1 + mf)
                        features[columns["morph_indicator|" + tag]] = 1.
                for index, value in sorted(features.items()):
                    indices.append(index)
                    values.append(value)
                offsets.append(len(values))
                prior_success.append(ls)
                prior_failure.append(lf)
                ages.append((timestamp - first_timestamp) / 86400)
                lemma_ids.append(p.lemma_id)
                missing_surface.append(p.missing_surface)
                unknown_lemma.append(p.unknown_lemma)
                missing_pos.append(p.missing_pos)
                oov.append(p.lexeme_key is not None and "lexeme|" + p.lexeme_key not in columns)
            # Nothing from this group is visible until all its rows are materialized.
            for row, p in zip(group, identities, strict=True):
                a, b = row["session_correct"], row["session_seen"] - row["session_correct"]
                if p.lemma_id is not None:
                    x, y = lemma_counts.get(p.lemma_id, (0, 0))
                    lemma_counts[p.lemma_id] = x + a, y + b
                for tag in p.tags:
                    x, y = morph_counts.get(tag, (0, 0))
                    morph_counts[tag] = x + a, y + b
    x = sparse.csr_matrix((np.frombuffer(values, dtype=np.float64), np.frombuffer(indices, dtype=np.int32), np.frombuffer(offsets, dtype=np.int64)), shape=(ordered.height, len(columns)))
    metadata = ordered.with_columns(
        pl.Series("lemma_id", lemma_ids, dtype=pl.String), pl.Series("lemma_prior_success", prior_success, dtype=pl.Int64), pl.Series("lemma_prior_failure", prior_failure, dtype=pl.Int64),
        pl.Series("history_age_days", ages, dtype=pl.Float64), pl.Series("missing_surface", missing_surface), pl.Series("unknown_lemma", unknown_lemma), pl.Series("missing_pos", missing_pos), pl.Series("oov", oov),
        (pl.col("delta") / 86400).alias("delta_days"), (pl.col("session_correct") / pl.col("session_seen")).alias("y"),
    )
    if x.shape[0] != ordered.height or not x.has_sorted_indices:
        raise ValueError("Feature row count or column order changed")
    return x, metadata
