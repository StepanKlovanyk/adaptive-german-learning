"""Strict source schema and anchored lexeme parser. No outcomes are features here."""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import polars as pl

COLUMNS = ("p_recall", "timestamp", "delta", "user_id", "learning_language", "ui_language", "lexeme_id", "lexeme_string", "history_seen", "history_correct", "session_seen", "session_correct")
INTEGER_COLUMNS = ("timestamp", "delta", "history_seen", "history_correct", "session_seen", "session_correct")
SCHEMA = {name: pl.Float64 if name == "p_recall" else pl.Int64 if name in INTEGER_COLUMNS else pl.String for name in COLUMNS}
# <*sf> is the documented generic/no-surface marker, not a literal word.
LEXEME = re.compile(r"(?P<surface><\*sf>|[^/<>]*)/(?P<lemma>[^/<>]+)(?P<tags>(?:<[^<>/]+>)+)\Z")


def source_tag_map(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        tag, category, _ = line.split(None, 2)
        # These are explicitly undetermined in the source documentation.
        if tag not in {"GD", "ND"}:
            result[tag] = f"{category.lower()}:{tag}"
    return result


@dataclass(frozen=True)
class Lexeme:
    raw: str | None
    surface: str | None
    lemma: str | None
    pos: str | None
    known_morph_tags: tuple[str, ...]
    wildcard_tags: tuple[str, ...]
    unmapped_tags: tuple[str, ...]
    status: str

    def record(self) -> dict:
        return asdict(self)


def parse_lexeme(raw: str | None, tag_map: dict[str, str]) -> Lexeme:
    if raw is None:
        return Lexeme(raw, None, None, None, (), (), (), "unknown_lemma")
    match = LEXEME.fullmatch(raw)
    if match is None or not match["lemma"].strip():
        return Lexeme(raw, None, None, None, (), (), (), "unknown_lemma")
    tags = re.findall(r"<([^<>]+)>", match["tags"])
    surface = None if match["surface"] in {"", "<*sf>"} else match["surface"]
    wildcard = tuple(sorted({t for t in tags if t.startswith("*")} | ({"*sf"} if match["surface"] == "<*sf>" else set())))
    known = tuple(sorted({tag_map[t] for t in tags if not t.startswith("*") and t in tag_map}))
    unmapped = tuple(sorted({t for t in tags if not t.startswith("*") and t not in tag_map}))
    pos = next((tag_map[t].split(":", 1)[1] for t in tags if tag_map.get(t, "").startswith("pos:")), None)
    return Lexeme(raw, surface, match["lemma"], pos, known if surface is not None else (), wildcard, unmapped, "parsed")


def numeric_reasons(row: dict) -> list[str]:
    reasons = []
    p = row["p_recall"]
    if p is None or not math.isfinite(p) or not 0 <= p <= 1:
        reasons.append("invalid_probability")
    if any(row[k] is None for k in INTEGER_COLUMNS):
        reasons.append("missing_numeric")
        return reasons
    if row["timestamp"] < 0 or row["delta"] < 0:
        reasons.append("invalid_time")
    if not 0 <= row["history_correct"] <= row["history_seen"]:
        reasons.append("invalid_history_counts")
    if not 0 <= row["session_correct"] <= row["session_seen"] or row["session_seen"] <= 0:
        reasons.append("invalid_session_counts")
    return reasons


def numeric_valid() -> pl.Expr:
    return pl.all_horizontal(
        pl.col("p_recall").is_not_null(), pl.col("p_recall").is_finite(), pl.col("p_recall").is_between(0, 1),
        *(pl.col(k).is_not_null() for k in INTEGER_COLUMNS),
        pl.col("timestamp") >= 0, pl.col("delta") >= 0,
        pl.col("history_correct") >= 0, pl.col("history_correct") <= pl.col("history_seen"),
        pl.col("session_correct") >= 0, pl.col("session_correct") <= pl.col("session_seen"), pl.col("session_seen") > 0,
    ).fill_null(False)
